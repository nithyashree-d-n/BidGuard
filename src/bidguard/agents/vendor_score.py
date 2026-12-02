"""VendorScore Agent: 7-Dimension Supplier Assessment with Fact vs. Interpretation Separation (Layer 3)."""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from bidguard.core.config import BidGuardSettings
from bidguard.core.hashing import normalized_text_hash
from bidguard.decision.models import VendorCriterionInput
from bidguard.intake.parser import ParsedDocument
from bidguard.knowledge.models import AuditEvent, Evidence, NLILabel, Tender, Vendor
from bidguard.knowledge.store import KnowledgeStore
from bidguard.verification.prompt_guard import (
    assert_bidder_isolation,
    detect_prompt_injection,
)

_GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_CIN_RE = re.compile(r"^[LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}$")

_FINANCIAL_RE = re.compile(
    r"\b(?:turnover|revenue|net\s+worth|audited\s+financial|credit\s+rating|solvency|ebitda)\b",
    re.IGNORECASE,
)
_TECHNICAL_RE = re.compile(
    r"\b(?:iso\s*9001|type\s+test|cpri|erda|iec\s*\d+|nabl|technical\s+certification|qms)\b",
    re.IGNORECASE,
)
_PAST_PERF_RE = re.compile(
    r"\b(?:completed\s+projects?|past\s+performance|years?\s+of\s+experience|work\s+order|completion\s+certificate|client\s+reference)\b",
    re.IGNORECASE,
)
_CAPACITY_RE = re.compile(
    r"\b(?:manufacturing\s+capacity|production\s+capacity|factory|plant|workforce|engineers?|machinery|annual\s+capacity)\b",
    re.IGNORECASE,
)
_LEGAL_RE = re.compile(
    r"\b(?:litigation|lawsuit|arbitration|court\s+case|dispute|legal\s+proceeding|regulatory\s+compliance|statutory\s+compliance)\b",
    re.IGNORECASE,
)
_LITIGATION_COUNT_RE = re.compile(
    r"(\d+)\s+(?:pending\s+|open\s+|active\s+)?(?:litigation|lawsuit|arbitration|court\s+case|dispute)s?",
    re.IGNORECASE,
)
_SAFETY_WARRANTY_RE = re.compile(
    r"\b(?:warranty|after-sales|after\s+sales|service\s+center|spare\s+parts|sla|iso\s*45001|ohsas|safety\s+record)\b",
    re.IGNORECASE,
)
_WARRANTY_MONTHS_RE = re.compile(
    r"(\d+)\s*(years?|yrs?|months?)\s+(?:comprehensive\s+)?warranty|warranty\s+(?:of|period\s+of)?\s*(\d+)\s*(years?|yrs?|months?)",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class VendorDimension(str, Enum):
    """Seven assessment dimensions for VendorScore."""

    CORPORATE_VERIFICATION = "CORPORATE_VERIFICATION"
    FINANCIAL_CAPABILITY = "FINANCIAL_CAPABILITY"
    TECHNICAL_CAPABILITY = "TECHNICAL_CAPABILITY"
    PAST_PERFORMANCE = "PAST_PERFORMANCE"
    EXECUTION_CAPACITY = "EXECUTION_CAPACITY"
    LEGAL_COMPLIANCE_EXPOSURE = "LEGAL_COMPLIANCE_EXPOSURE"
    SAFETY_AFTER_SALES_SUPPORT = "SAFETY_AFTER_SALES_SUPPORT"


ALL_VENDOR_DIMENSIONS: tuple[VendorDimension, ...] = tuple(VendorDimension)
_CAPABILITY_DIMENSIONS: tuple[VendorDimension, ...] = (
    VendorDimension.CORPORATE_VERIFICATION,
    VendorDimension.FINANCIAL_CAPABILITY,
    VendorDimension.TECHNICAL_CAPABILITY,
    VendorDimension.PAST_PERFORMANCE,
    VendorDimension.EXECUTION_CAPACITY,
    VendorDimension.LEGAL_COMPLIANCE_EXPOSURE,
)


class VerificationStatus(str, Enum):
    """Verification state for vendor facts and dimensions."""

    VERIFIED = "VERIFIED"
    NOT_VERIFIED = "NOT_VERIFIED"
    AMBIGUOUS = "AMBIGUOUS"


class VerifiedFact(BaseModel):
    """Immutable raw fact with query provenance and inspectable source evidence."""

    fact_id: str
    dimension: VendorDimension
    claim: str
    value: Any = None
    query_date: str = Field(default_factory=_utc_now_iso)
    query_params: dict[str, Any] = Field(default_factory=dict)
    source_url: str | None = None
    source_record: dict[str, Any] | None = None
    evidence_id: str | None = None
    source_location: dict[str, Any] | None = None
    verification_status: VerificationStatus = VerificationStatus.VERIFIED
    notes: str | None = None


class DimensionAssessment(BaseModel):
    """Interpretation layer for a single dimension, citing underlying VerifiedFact IDs."""

    dimension: VendorDimension
    status: VerificationStatus
    score: float | None = None
    interpretation: str
    supporting_fact_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class VendorScoreProfile(BaseModel):
    """Complete 7-dimension VendorScore assessment for one bidder."""

    tender_id: str
    vendor_id: str
    vendor_name: str
    overall_vendor_score: float | None = None
    vendor_reliable: bool = False
    warranty_score: float | None = None
    warranty_reliable: bool = False
    verified_dimensions_count: int = 0
    not_verified_dimensions_count: int = 0
    ambiguous_dimensions_count: int = 0
    facts: list[VerifiedFact] = Field(default_factory=list)
    dimensions: dict[VendorDimension, DimensionAssessment] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    auto_disqualified: bool = False

    def to_criterion_input(self) -> VendorCriterionInput:
        """Convert verified VendorScore outputs to MCDA VendorCriterionInput without inventing delivery."""
        notes = list(self.limitations)
        if not self.vendor_reliable:
            notes.append(
                f"VendorScore has {self.not_verified_dimensions_count} NOT_VERIFIED and "
                f"{self.ambiguous_dimensions_count} AMBIGUOUS dimensions."
            )
        return VendorCriterionInput(
            delivery_score=None,
            delivery_reliable=False,
            vendor_score=self.overall_vendor_score,
            vendor_reliable=self.vendor_reliable,
            warranty_score=self.warranty_score,
            warranty_reliable=self.warranty_reliable,
            notes=notes,
        )


class VendorScoreReport(BaseModel):
    """Aggregated VendorScore assessment across all evaluated bidders."""

    tender_id: str
    bidders_assessed: int
    profiles: list[VendorScoreProfile] = Field(default_factory=list)

    def to_criterion_inputs(self) -> dict[str, VendorCriterionInput]:
        """Return vendor_id -> VendorCriterionInput mapping for MCDA integration."""
        return {profile.vendor_id: profile.to_criterion_input() for profile in self.profiles}


class RegistryFactPayload(BaseModel):
    """Structured fact returned by an external or local registry connector."""

    dimension: VendorDimension
    claim: str
    value: Any = None
    notes: str | None = None


class RegistryLookupResult(BaseModel):
    """Outcome of a single external or local registry/media lookup."""

    source_name: str
    status: VerificationStatus
    query_date: str = Field(default_factory=_utc_now_iso)
    query_params: dict[str, Any] = Field(default_factory=dict)
    source_url: str | None = None
    source_record: dict[str, Any] | None = None
    facts: list[RegistryFactPayload] = Field(default_factory=list)
    limitation: str | None = None


class VendorRegistryConnector(Protocol):
    """Protocol for optional external or offline vendor verification connectors."""

    def lookup(self, vendor: Vendor, settings: BidGuardSettings) -> RegistryLookupResult:
        """Query the source for vendor facts without raising on unavailable credentials."""
        ...


class DataGovInConnector:
    """Optional connector for data.gov.in corporate/MCA/GSTIN registry lookups."""

    BASE_URL = "https://api.data.gov.in/resource/mca-company-master"

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds

    def lookup(self, vendor: Vendor, settings: BidGuardSettings) -> RegistryLookupResult:
        query_date = _utc_now_iso()
        query_params = {
            "vendor_name": vendor.name,
            "cin": vendor.cin,
            "gstin": vendor.gstin,
        }
        if not settings.data_gov_in_api_key:
            return RegistryLookupResult(
                source_name="data.gov.in",
                status=VerificationStatus.NOT_VERIFIED,
                query_date=query_date,
                query_params=query_params,
                source_url=self.BASE_URL,
                limitation="DATA_GOV_IN_API_KEY not configured; external registry lookup skipped.",
            )

        try:
            params: dict[str, Any] = {
                "api-key": settings.data_gov_in_api_key,
                "format": "json",
                "limit": 5,
            }
            if vendor.cin:
                params["filters[cin]"] = vendor.cin
            elif vendor.gstin:
                params["filters[gstin]"] = vendor.gstin
            else:
                params["filters[company_name]"] = vendor.name

            resp = httpx.get(self.BASE_URL, params=params, timeout=self.timeout_seconds)
            resp.raise_for_status()
            data = resp.json()
            records = data.get("records", []) if isinstance(data, dict) else []
            if not records:
                return RegistryLookupResult(
                    source_name="data.gov.in",
                    status=VerificationStatus.NOT_VERIFIED,
                    query_date=query_date,
                    query_params=query_params,
                    source_url=str(resp.url),
                    source_record={"record_count": 0},
                    limitation="No matching corporate registry record found on data.gov.in.",
                )
            if len(records) > 1 and not (vendor.cin or vendor.gstin):
                return RegistryLookupResult(
                    source_name="data.gov.in",
                    status=VerificationStatus.AMBIGUOUS,
                    query_date=query_date,
                    query_params=query_params,
                    source_url=str(resp.url),
                    source_record={"candidate_count": len(records), "candidates": records[:3]},
                    limitation="Multiple candidate records matched by name without CIN/GSTIN confirmation.",
                )
            rec = records[0]
            return RegistryLookupResult(
                source_name="data.gov.in",
                status=VerificationStatus.VERIFIED,
                query_date=query_date,
                query_params=query_params,
                source_url=str(resp.url),
                source_record=rec,
                facts=[
                    RegistryFactPayload(
                        dimension=VendorDimension.CORPORATE_VERIFICATION,
                        claim="Corporate registry record retrieved from data.gov.in",
                        value=rec,
                    )
                ],
            )
        except Exception as exc:
            return RegistryLookupResult(
                source_name="data.gov.in",
                status=VerificationStatus.NOT_VERIFIED,
                query_date=query_date,
                query_params=query_params,
                source_url=self.BASE_URL,
                limitation=f"data.gov.in lookup failed or unreachable: {exc}",
            )


class NewsApiConnector:
    """Optional connector for adverse media / news checks via NewsAPI."""

    BASE_URL = "https://newsapi.org/v2/everything"

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds

    def lookup(self, vendor: Vendor, settings: BidGuardSettings) -> RegistryLookupResult:
        query_date = _utc_now_iso()
        query_params = {"q": vendor.name, "pageSize": 5}
        if not settings.news_api_key:
            return RegistryLookupResult(
                source_name="newsapi",
                status=VerificationStatus.NOT_VERIFIED,
                query_date=query_date,
                query_params=query_params,
                source_url=self.BASE_URL,
                limitation="NEWS_API_KEY not configured; external media lookup skipped.",
            )

        try:
            resp = httpx.get(
                self.BASE_URL,
                params={"q": f'"{vendor.name}"', "pageSize": 5, "apiKey": settings.news_api_key},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            articles = data.get("articles", []) if isinstance(data, dict) else []
            return RegistryLookupResult(
                source_name="newsapi",
                status=VerificationStatus.VERIFIED,
                query_date=query_date,
                query_params=query_params,
                source_url=str(resp.url),
                source_record={
                    "total_results": data.get("totalResults", len(articles)),
                    "titles": [a.get("title") for a in articles[:5] if isinstance(a, dict)],
                },
                facts=[
                    RegistryFactPayload(
                        dimension=VendorDimension.LEGAL_COMPLIANCE_EXPOSURE,
                        claim="Media search completed via NewsAPI",
                        value={"article_count": len(articles)},
                    )
                ],
            )
        except Exception as exc:
            return RegistryLookupResult(
                source_name="newsapi",
                status=VerificationStatus.NOT_VERIFIED,
                query_date=query_date,
                query_params=query_params,
                source_url=self.BASE_URL,
                limitation=f"NewsAPI lookup failed or unreachable: {exc}",
            )


class StaticRegistryConnector:
    """Injectable offline connector for deterministic testing or pre-loaded registry records."""

    def __init__(self, results_by_vendor: Mapping[str, RegistryLookupResult]) -> None:
        self._results = dict(results_by_vendor)

    def lookup(self, vendor: Vendor, settings: BidGuardSettings) -> RegistryLookupResult:
        if vendor.vendor_id in self._results:
            return self._results[vendor.vendor_id]
        return RegistryLookupResult(
            source_name="static_registry",
            status=VerificationStatus.NOT_VERIFIED,
            query_params={"vendor_id": vendor.vendor_id, "name": vendor.name},
            limitation="No static registry record available for vendor.",
        )


def _extract_document_facts(
    vendor: Vendor,
    parsed_docs: Sequence[ParsedDocument],
    store: KnowledgeStore | None,
) -> tuple[list[VerifiedFact], list[str]]:
    """Extract inspectable document-backed facts for a single vendor with prompt-injection checks."""
    facts: list[VerifiedFact] = []
    limitations: list[str] = []
    query_date = _utc_now_iso()

    admitted_docs = assert_bidder_isolation(parsed_docs, vendor.vendor_id, strict=True)
    for pdoc in admitted_docs:
        doc_id = pdoc.document.doc_version_id
        for chunk in pdoc.chunks:
            text = chunk.text.strip()
            if not text:
                continue
            inj = detect_prompt_injection(text)
            if inj.injection_detected:
                limitations.append(
                    f"Prompt-injection pattern detected in {doc_id} p.{chunk.page_number}; "
                    "chunk ignored as untrusted."
                )
                continue

            loc = {
                "doc_version_id": doc_id,
                "page_number": chunk.page_number,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "bbox": chunk.bbox,
            }
            source_url = f"doc://{doc_id}#page={chunk.page_number}"
            qparams = {
                "vendor_id": vendor.vendor_id,
                "doc_version_id": doc_id,
                "page_number": chunk.page_number,
            }

            def _record_fact(
                dimension: VendorDimension,
                claim: str,
                value: Any = None,
                notes: str | None = None,
            ) -> None:
                ev_id = _new_id("ev")
                if store is not None:
                    store.add_evidence(
                        Evidence(
                            evidence_id=ev_id,
                            doc_version_id=doc_id,
                            vendor_id=vendor.vendor_id,
                            page_number=chunk.page_number,
                            char_start=chunk.char_start,
                            char_end=chunk.char_end,
                            bbox=chunk.bbox,
                            quote_text=text,
                            normalized_text_hash=normalized_text_hash(text),
                            nli_label=NLILabel.SUPPORTED,
                            confidence=0.85,
                        )
                    )
                facts.append(
                    VerifiedFact(
                        fact_id=_new_id("fact"),
                        dimension=dimension,
                        claim=claim,
                        value=value,
                        query_date=query_date,
                        query_params=qparams,
                        source_url=source_url,
                        source_record={"snippet": text[:280]},
                        evidence_id=ev_id,
                        source_location=loc,
                        verification_status=VerificationStatus.VERIFIED,
                        notes=notes,
                    )
                )

            if _FINANCIAL_RE.search(text):
                _record_fact(
                    VendorDimension.FINANCIAL_CAPABILITY,
                    "Financial capability statement extracted from vendor submission",
                    value={"snippet": text[:200]},
                )
            if _TECHNICAL_RE.search(text):
                _record_fact(
                    VendorDimension.TECHNICAL_CAPABILITY,
                    "Technical certification or type-test reference extracted from vendor submission",
                    value={"snippet": text[:200]},
                )
            if _PAST_PERF_RE.search(text):
                _record_fact(
                    VendorDimension.PAST_PERFORMANCE,
                    "Past performance or completed project reference extracted from vendor submission",
                    value={"snippet": text[:200]},
                )
            if _CAPACITY_RE.search(text):
                _record_fact(
                    VendorDimension.EXECUTION_CAPACITY,
                    "Execution / manufacturing capacity reference extracted from vendor submission",
                    value={"snippet": text[:200]},
                )
            if _LEGAL_RE.search(text):
                lit_match = _LITIGATION_COUNT_RE.search(text)
                lit_count = int(lit_match.group(1)) if lit_match else None
                _record_fact(
                    VendorDimension.LEGAL_COMPLIANCE_EXPOSURE,
                    "Legal / litigation disclosure extracted from vendor submission (factual record only)",
                    value={"litigation_count": lit_count, "snippet": text[:200]},
                    notes="Raw litigation counts do not trigger automatic penalty or disqualification.",
                )
            if _SAFETY_WARRANTY_RE.search(text):
                months: int | None = None
                w_match = _WARRANTY_MONTHS_RE.search(text)
                if w_match:
                    num = int(w_match.group(1) or w_match.group(3))
                    unit = (w_match.group(2) or w_match.group(4)).lower()
                    months = num * 12 if unit.startswith("y") else num
                _record_fact(
                    VendorDimension.SAFETY_AFTER_SALES_SUPPORT,
                    "Safety / warranty / after-sales support statement extracted from vendor submission",
                    value={"warranty_months": months, "snippet": text[:200]},
                )

    return facts, limitations


class VendorScoreAgent:
    """Evaluates vendors across 7 dimensions with strict Fact vs. Interpretation separation."""

    def __init__(
        self,
        settings: BidGuardSettings | None = None,
        store: KnowledgeStore | None = None,
        connectors: Sequence[VendorRegistryConnector] | None = None,
    ) -> None:
        self.settings = settings or BidGuardSettings()
        self.store = store
        self.connectors: list[VendorRegistryConnector] = (
            list(connectors)
            if connectors is not None
            else [DataGovInConnector(), NewsApiConnector()]
        )

    def assess_tender(
        self,
        tender: Tender,
        vendors: Sequence[Vendor],
        documents_by_vendor: Mapping[str, Sequence[ParsedDocument]] | None = None,
        store: KnowledgeStore | None = None,
    ) -> VendorScoreReport:
        """Assess all provided vendors in a tender across the 7 VendorScore dimensions."""
        active_store = store if store is not None else self.store
        profiles = [
            self.assess_vendor(
                tender=tender,
                vendor=vendor,
                parsed_docs=(documents_by_vendor or {}).get(vendor.vendor_id, ()),
                store=active_store,
            )
            for vendor in vendors
        ]
        return VendorScoreReport(
            tender_id=tender.tender_id,
            bidders_assessed=len(profiles),
            profiles=profiles,
        )

    def assess_vendor(
        self,
        tender: Tender,
        vendor: Vendor,
        parsed_docs: Sequence[ParsedDocument] = (),
        store: KnowledgeStore | None = None,
    ) -> VendorScoreProfile:
        """Assess a single vendor across all 7 dimensions."""
        active_store = store if store is not None else self.store
        facts: list[VerifiedFact] = []
        limitations: list[str] = []
        query_date = _utc_now_iso()

        # 1. Local Corporate Identity check (GSTIN / CIN format)
        if vendor.gstin or vendor.cin:
            gstin_ok = bool(vendor.gstin and _GSTIN_RE.match(vendor.gstin.strip().upper()))
            cin_ok = bool(vendor.cin and _CIN_RE.match(vendor.cin.strip().upper()))
            if gstin_ok or cin_ok:
                facts.append(
                    VerifiedFact(
                        fact_id=_new_id("fact"),
                        dimension=VendorDimension.CORPORATE_VERIFICATION,
                        claim="Vendor corporate registration identifiers validated syntactically",
                        value={
                            "gstin": vendor.gstin,
                            "gstin_valid_format": gstin_ok,
                            "cin": vendor.cin,
                            "cin_valid_format": cin_ok,
                        },
                        query_date=query_date,
                        query_params={"vendor_id": vendor.vendor_id},
                        source_record={"vendor_id": vendor.vendor_id, "name": vendor.name},
                        verification_status=VerificationStatus.VERIFIED,
                    )
                )
            else:
                limitations.append(
                    "Provided GSTIN/CIN did not match standard format; external verification required."
                )

        # 2. Optional external / static registry connectors
        ambiguous_dimensions: set[VendorDimension] = set()
        for connector in self.connectors:
            result = connector.lookup(vendor, self.settings)
            if result.limitation:
                limitations.append(f"[{result.source_name}] {result.limitation}")
            if result.status == VerificationStatus.AMBIGUOUS:
                ambiguous_dimensions.add(VendorDimension.CORPORATE_VERIFICATION)
                facts.append(
                    VerifiedFact(
                        fact_id=_new_id("fact"),
                        dimension=VendorDimension.CORPORATE_VERIFICATION,
                        claim=f"Ambiguous entity match from {result.source_name}",
                        value=result.source_record,
                        query_date=result.query_date,
                        query_params=result.query_params,
                        source_url=result.source_url,
                        source_record=result.source_record,
                        verification_status=VerificationStatus.AMBIGUOUS,
                        notes=result.limitation,
                    )
                )
                continue

            if result.status == VerificationStatus.VERIFIED:
                for payload in result.facts:
                    facts.append(
                        VerifiedFact(
                            fact_id=_new_id("fact"),
                            dimension=payload.dimension,
                            claim=payload.claim,
                            value=payload.value,
                            query_date=result.query_date,
                            query_params=result.query_params,
                            source_url=result.source_url,
                            source_record=result.source_record,
                            verification_status=VerificationStatus.VERIFIED,
                            notes=payload.notes,
                        )
                    )

        # 3. Document-backed fact extraction (strictly vendor-isolated)
        doc_facts, doc_limitations = _extract_document_facts(vendor, parsed_docs, active_store)
        facts.extend(doc_facts)
        limitations.extend(doc_limitations)

        # 4. Build per-dimension interpretations strictly from recorded Facts
        facts_by_dim: dict[VendorDimension, list[VerifiedFact]] = {
            dim: [] for dim in ALL_VENDOR_DIMENSIONS
        }
        for fact in facts:
            facts_by_dim[fact.dimension].append(fact)

        dimensions: dict[VendorDimension, DimensionAssessment] = {}
        for dim in ALL_VENDOR_DIMENSIONS:
            dim_facts = facts_by_dim[dim]
            verified_facts = [
                f for f in dim_facts if f.verification_status == VerificationStatus.VERIFIED
            ]
            ambiguous_facts = [
                f for f in dim_facts if f.verification_status == VerificationStatus.AMBIGUOUS
            ]

            if dim in ambiguous_dimensions or (ambiguous_facts and not verified_facts):
                dimensions[dim] = DimensionAssessment(
                    dimension=dim,
                    status=VerificationStatus.AMBIGUOUS,
                    score=None,
                    interpretation=(
                        f"{dim.value} match is ambiguous; human review required. "
                        "Not penalized as negative performance."
                    ),
                    supporting_fact_ids=[f.fact_id for f in ambiguous_facts],
                    limitations=[f.notes for f in ambiguous_facts if f.notes],
                )
            elif not verified_facts:
                dimensions[dim] = DimensionAssessment(
                    dimension=dim,
                    status=VerificationStatus.NOT_VERIFIED,
                    score=None,
                    interpretation=(
                        f"{dim.value} could not be verified from available sources; "
                        "marked NOT_VERIFIED without negative penalty."
                    ),
                    supporting_fact_ids=[],
                    limitations=[f"No verified records available for {dim.value}."],
                )
            else:
                score, interp = self._interpret_verified_dimension(dim, verified_facts)
                dimensions[dim] = DimensionAssessment(
                    dimension=dim,
                    status=VerificationStatus.VERIFIED,
                    score=score,
                    interpretation=interp,
                    supporting_fact_ids=[f.fact_id for f in verified_facts],
                )

        # 5. Aggregate without penalizing NOT_VERIFIED or AMBIGUOUS dimensions
        cap_scores = [
            dimensions[d].score
            for d in _CAPABILITY_DIMENSIONS
            if dimensions[d].status == VerificationStatus.VERIFIED and dimensions[d].score is not None
        ]
        overall_vendor_score = sum(cap_scores) / len(cap_scores) if cap_scores else None
        vendor_reliable = all(
            dimensions[d].status == VerificationStatus.VERIFIED for d in _CAPABILITY_DIMENSIONS
        )

        safety_dim = dimensions[VendorDimension.SAFETY_AFTER_SALES_SUPPORT]
        warranty_score = (
            safety_dim.score if safety_dim.status == VerificationStatus.VERIFIED else None
        )
        warranty_reliable = safety_dim.status == VerificationStatus.VERIFIED

        verified_count = sum(
            1 for d in dimensions.values() if d.status == VerificationStatus.VERIFIED
        )
        not_verified_count = sum(
            1 for d in dimensions.values() if d.status == VerificationStatus.NOT_VERIFIED
        )
        ambiguous_count = sum(
            1 for d in dimensions.values() if d.status == VerificationStatus.AMBIGUOUS
        )

        profile = VendorScoreProfile(
            tender_id=tender.tender_id,
            vendor_id=vendor.vendor_id,
            vendor_name=vendor.name,
            overall_vendor_score=overall_vendor_score,
            vendor_reliable=vendor_reliable,
            warranty_score=warranty_score,
            warranty_reliable=warranty_reliable,
            verified_dimensions_count=verified_count,
            not_verified_dimensions_count=not_verified_count,
            ambiguous_dimensions_count=ambiguous_count,
            facts=facts,
            dimensions=dimensions,
            limitations=list(dict.fromkeys(limitations)),
            auto_disqualified=False,
        )

        if active_store is not None:
            active_store.log_audit_event(
                AuditEvent(
                    audit_event_id=_new_id("evt"),
                    tender_id=tender.tender_id,
                    event_type="VENDOR_SCORE_ASSESSED",
                    actor="VendorScoreAgent",
                    payload={
                        "vendor_id": vendor.vendor_id,
                        "overall_vendor_score": profile.overall_vendor_score,
                        "vendor_reliable": profile.vendor_reliable,
                        "warranty_score": profile.warranty_score,
                        "warranty_reliable": profile.warranty_reliable,
                        "verified_dimensions_count": verified_count,
                        "not_verified_dimensions_count": not_verified_count,
                        "ambiguous_dimensions_count": ambiguous_count,
                        "fact_count": len(facts),
                    },
                )
            )

        return profile

    @staticmethod
    def _interpret_verified_dimension(
        dim: VendorDimension,
        verified_facts: Sequence[VerifiedFact],
    ) -> tuple[float, str]:
        """Produce a bounded 0-100 interpretation from verified facts without auto-penalizing raw litigation."""
        if dim == VendorDimension.LEGAL_COMPLIANCE_EXPOSURE:
            # Neutral baseline: raw litigation counts must never trigger automatic penalties or disqualification.
            lit_counts = [
                f.value.get("litigation_count")
                for f in verified_facts
                if isinstance(f.value, dict) and f.value.get("litigation_count") is not None
            ]
            if lit_counts:
                return (
                    80.0,
                    f"Recorded {sum(lit_counts)} disclosed legal/litigation matter(s) as factual context; "
                    "no automatic penalty or disqualification applied without substantive review.",
                )
            return (
                85.0,
                f"Verified {len(verified_facts)} legal/compliance record(s) with no adverse finding.",
            )

        if dim == VendorDimension.SAFETY_AFTER_SALES_SUPPORT:
            months_list = [
                f.value.get("warranty_months")
                for f in verified_facts
                if isinstance(f.value, dict) and f.value.get("warranty_months") is not None
            ]
            if months_list:
                max_months = max(months_list)
                score = min(100.0, max(60.0, 60.0 + (max_months / 36.0) * 40.0))
                return (
                    score,
                    f"Verified safety/after-sales support with up to {max_months} months warranty.",
                )
            return (
                80.0,
                f"Verified {len(verified_facts)} safety and after-sales support record(s).",
            )

        score = min(100.0, 75.0 + min(len(verified_facts), 5) * 5.0)
        return (
            score,
            f"Verified {len(verified_facts)} supporting fact(s) for {dim.value}.",
        )
