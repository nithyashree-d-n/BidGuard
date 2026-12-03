"""SpecGuard Agent & 5-Tier Materiality Requirement Decision Matrix (Layer 3)."""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from bidguard.core.hashing import normalized_text_hash
from bidguard.intake.parser import ParsedDocument
from bidguard.intake.table_binder import BoundTableCell, row_citation
from bidguard.knowledge.models import (
    Evidence,
    GateDecision,
    GateVerdict,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeState,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore
from bidguard.verification.nli import NLIClassifier
from bidguard.verification.prompt_guard import detect_prompt_injection
from bidguard.verification.retriever import HybridRetriever, RetrievedPassage
from bidguard.verification.scoping import ScopedRetriever, code_pattern, contains_code
from bidguard.verification.verifier import EvidenceVerifier

_NUMERIC_WITH_UNIT_RE = re.compile(
    r"([-+]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(kV|MVA|kVA|MW|kW|VA|Hz|kA|A|V|W|ms|s|min|hours?|days?|weeks?|months?|years?|"
    r"kg|MT|tonnes?|tons?|km|mm|cm|m|%|°C|C|Ω|ohms?|nos\.?|pcs|units?|IP\d{2})?",
    re.IGNORECASE,
)


_DESIGNATION_RE = re.compile(
    r"\b(?:IEC|IEEE|ISO|IS|BS|EN|ANSI|DIN|CBIP)(?:\s*/\s*[A-Z]+)?[\s:\-]*\d[\d\-.:]*"
    r"|\bIP[\s\-]?[\dX]{2}\b|\b(?:Edition|Ed\.?)\s*\d+",
)


def _missing_designations(req: Requirement, texts: Sequence[str]) -> list[str]:
    """Named designations in the requirement title (e.g. IP4X, 61850) absent from the evidence."""
    joined = re.sub(code_pattern(req.code), " ", " ".join(texts), flags=re.IGNORECASE)
    found = set(re.findall(r"[a-z0-9]+", joined.lower()))
    wanted = re.findall(r"[a-z0-9]+", req.title.lower())
    return [t for t in wanted if len(t) >= 4 and any(c.isdigit() for c in t) and t not in found]


class RequirementEvaluation(BaseModel):
    """Single requirement evaluation row in the Requirement Decision Matrix."""

    requirement_id: str
    code: str
    title: str
    category_tier: MaterialityTier
    is_hard_gate: bool
    vendor_id: str
    nli_label: NLILabel
    scope_state: ScopeState
    verdict: GateVerdict
    rule_triggered: str
    confidence: float = 0.0
    evidence_ids: list[str] = Field(default_factory=list)
    source_locations: list[dict[str, Any]] = Field(default_factory=list)
    escalated: bool = False
    requires_human_signoff: bool = False
    alternate_spec: str | None = None
    quoted_numeric_value: float | None = None
    quoted_numeric_unit: str | None = None
    unreliable_reasons: list[str] = Field(default_factory=list)


class VendorSpecMatrix(BaseModel):
    """Technical Requirement Decision Matrix for a single bidder (no ranking/MCDA)."""

    tender_id: str
    vendor_id: str
    vendor_name: str
    overall_verdict: GateVerdict
    requires_human_signoff: bool = False
    evaluations: list[RequirementEvaluation] = Field(default_factory=list)
    gate_decisions: list[GateDecision] = Field(default_factory=list)
    unreliable_requirements: list[str] = Field(default_factory=list)


class SpecGuardResult(BaseModel):
    """Complete Requirement Decision Matrix across every bidder in a tender."""

    tender_id: str
    bidders_evaluated: int
    requirements_evaluated: int
    vendor_matrices: list[VendorSpecMatrix] = Field(default_factory=list)


def _build_source_location(ev: Evidence) -> dict[str, Any]:
    return {
        "doc_version_id": ev.doc_version_id,
        "page_number": ev.page_number,
        "char_start": ev.char_start,
        "char_end": ev.char_end,
        "bbox": ev.bbox,
    }


def _normalize_unit(unit: str | None) -> str | None:
    if not unit:
        return None
    cleaned = unit.strip().rstrip(".").lower()
    return cleaned or None


def _extract_numeric_and_unit(
    text: str,
    *,
    preferred_unit: str | None = None,
    code_to_strip: str | None = None,
) -> tuple[float | None, str | None]:
    """Extract a numeric value and its unit from text without assuming unit conversions."""
    cleaned = text
    if code_to_strip:
        cleaned = re.sub(
            rf"(?<![A-Za-z0-9]){re.escape(code_to_strip)}(?![A-Za-z0-9])",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )

    # Standards and designations (IEC 61850, IP4X, Edition 2) are names, not measurements.
    cleaned = _DESIGNATION_RE.sub(" ", cleaned)
    matches = list(_NUMERIC_WITH_UNIT_RE.finditer(cleaned))
    if not matches:
        return None, None

    if preferred_unit:
        pref_norm = _normalize_unit(preferred_unit)
        for m in matches:
            u = _normalize_unit(m.group(2))
            if u is not None and u == pref_norm:
                return float(m.group(1).replace(",", "")), m.group(2).strip()

    # Prefer matches that actually have a unit over bare numbers
    for m in matches:
        if m.group(2):
            return float(m.group(1).replace(",", "")), m.group(2).strip()

    first = matches[0]
    return float(first.group(1).replace(",", "")), None


def _cite_row(
    documents: Sequence[ParsedDocument], doc_id: str, page_number: int, row_text: str
) -> tuple[int, int, str]:
    """Locate a bound table row in its source page: (char_start, char_end, quote)."""
    for doc in documents:
        if doc.document.doc_version_id != doc_id:
            continue
        page_text = next((p.text_content for p in doc.pages if p.page_number == page_number), "")
        for table in doc.tables:
            rows: dict[int, list[BoundTableCell]] = {}
            for cell in table.cells:
                if table.page_number == page_number:
                    rows.setdefault(cell.row_index, []).append(cell)
            for row in rows.values():
                cells = sorted(row, key=lambda c: c.col_index)
                text = " | ".join(f"{c.column_header}: {c.cell_value}" for c in cells if c.cell_value)
                if text == row_text:
                    return row_citation(page_text, [c.cell_value for c in cells], row_text)
    return 0, 0, row_text


def _find_table_numeric_match(
    req: Requirement,
    documents: Sequence[ParsedDocument],
    all_codes: Sequence[str] = (),
) -> tuple[str, int, str, float | None, str | None] | None:
    """Search non-superseded BoundTables for a row matching a PERFORMANCE Requirement."""
    other_codes = [c for c in all_codes if c.strip().lower() != req.code.strip().lower()]
    title_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", f"{req.title} {req.description}".lower())
        if len(tok) >= 3
    }

    # Pass 1: exact item code anywhere. Pass 2: similar wording, never another item's row.
    for by_code in (True, False):
        for parsed_doc in documents:
            if parsed_doc.document.is_superseded:
                continue
            doc_id = parsed_doc.document.doc_version_id
            for table in parsed_doc.tables:
                rows_by_idx: dict[int, list[BoundTableCell]] = {}
                for cell in table.cells:
                    rows_by_idx.setdefault(cell.row_index, []).append(cell)

                for row_idx in sorted(rows_by_idx):
                    cells = sorted(rows_by_idx[row_idx], key=lambda c: c.col_index)
                    row_text = " | ".join(
                        f"{c.column_header}: {c.cell_value}" for c in cells if c.cell_value
                    )
                    row_lower = row_text.lower()
                    row_tokens = set(re.findall(r"[a-z0-9]+", row_lower))

                    title_hits = len(title_tokens & row_tokens)
                    if by_code:
                        if not contains_code(row_text, req.code):
                            continue
                    elif title_hits < min(2, max(1, len(title_tokens))) or any(
                        contains_code(row_text, c) for c in other_codes
                    ):
                        continue

                    row_unit_cell = next(
                        (
                            c.cell_value.strip()
                            for c in cells
                            if "unit" in c.column_header.lower() and c.cell_value.strip()
                        ),
                        None,
                    )
                    for cell in cells:
                        val, unit = _extract_numeric_and_unit(
                            cell.cell_value,
                            preferred_unit=req.numeric_unit,
                            code_to_strip=req.code,
                        )
                        if val is not None:
                            resolved_unit = unit or cell.unit or row_unit_cell
                            return doc_id, table.page_number, row_text, val, resolved_unit
                    return doc_id, table.page_number, row_text, None, None
    return None


class SpecGuard:
    """Evaluates every bidder technically against the 5-tier Requirement register."""

    def __init__(
        self,
        classifier: NLIClassifier | None = None,
        verifier: EvidenceVerifier | None = None,
    ) -> None:
        self.classifier = classifier or NLIClassifier()
        self.verifier = verifier or EvidenceVerifier(classifier=self.classifier)

    def evaluate_tender(
        self,
        tender: Tender,
        vendors: Sequence[Vendor],
        requirements: Sequence[Requirement],
        documents_by_vendor: Mapping[str, Sequence[ParsedDocument]],
        *,
        other_codes: Sequence[str] = (),
        store: KnowledgeStore | None = None,
        top_k: int = 5,
    ) -> SpecGuardResult:
        """Evaluate every bidder against every requirement (no skipping by price)."""
        matrices = [
            self.evaluate_vendor(
                tender=tender,
                vendor=vendor,
                requirements=requirements,
                documents=documents_by_vendor.get(vendor.vendor_id, ()),
                other_codes=other_codes,
                store=store,
                top_k=top_k,
            )
            for vendor in vendors
        ]
        return SpecGuardResult(
            tender_id=tender.tender_id,
            bidders_evaluated=len(matrices),
            requirements_evaluated=len(requirements),
            vendor_matrices=matrices,
        )

    def evaluate_vendor(
        self,
        tender: Tender,
        vendor: Vendor,
        requirements: Sequence[Requirement],
        documents: Sequence[ParsedDocument],
        *,
        other_codes: Sequence[str] = (),
        store: KnowledgeStore | None = None,
        top_k: int = 5,
    ) -> VendorSpecMatrix:
        """Produce a Requirement Decision Matrix for a single bidder."""
        retriever = HybridRetriever(
            documents=documents,
            vendor_id=vendor.vendor_id,
            exclude_superseded=True,
        )
        all_codes = [r.code for r in requirements if r.code] + list(other_codes)

        evaluations: list[RequirementEvaluation] = []
        gate_decisions: list[GateDecision] = []
        unreliable_requirements: list[str] = []

        for req in requirements:
            ev_row, gate_dec = self._evaluate_requirement(
                tender=tender,
                vendor=vendor,
                req=req,
                all_codes=all_codes,
                documents=documents,
                retriever=retriever,
                store=store,
                top_k=top_k,
            )
            evaluations.append(ev_row)
            gate_decisions.append(gate_dec)
            if ev_row.unreliable_reasons:
                unreliable_requirements.append(req.code or req.requirement_id)

        if any(e.verdict == GateVerdict.FAIL_GATES for e in evaluations):
            overall = GateVerdict.FAIL_GATES
        elif any(e.verdict == GateVerdict.CONDITIONAL for e in evaluations):
            overall = GateVerdict.CONDITIONAL
        else:
            overall = GateVerdict.PASS_GATES

        requires_signoff = any(e.requires_human_signoff for e in evaluations)

        return VendorSpecMatrix(
            tender_id=tender.tender_id,
            vendor_id=vendor.vendor_id,
            vendor_name=vendor.name,
            overall_verdict=overall,
            requires_human_signoff=requires_signoff,
            evaluations=evaluations,
            gate_decisions=gate_decisions,
            unreliable_requirements=unreliable_requirements,
        )

    def _evaluate_requirement(
        self,
        *,
        tender: Tender,
        vendor: Vendor,
        req: Requirement,
        all_codes: Sequence[str],
        documents: Sequence[ParsedDocument],
        retriever: HybridRetriever,
        store: KnowledgeStore | None,
        top_k: int,
    ) -> tuple[RequirementEvaluation, GateDecision]:
        scoped_retriever = ScopedRetriever(retriever, req.code, all_codes)
        ver_result = self.verifier.verify_requirement(
            req,
            vendor.vendor_id,
            scoped_retriever,  # type: ignore[arg-type]
            store=store,
            top_k=top_k,
        )

        evidences = list(ver_result.evidence_items)
        nli_label = ver_result.nli_label
        scope_state = ver_result.scope_state
        escalated = ver_result.escalated
        unreliable_reasons: list[str] = []
        alternate_spec: str | None = None
        quoted_val: float | None = None
        quoted_unit: str | None = None

        if any("visual review" in r.lower() or "ocr" in r.lower() for r in ver_result.escalation_reasons):
            unreliable_reasons.append(
                "Retrieved evidence has OCR quality defects or requires visual review."
            )

        if ver_result.conflict_detected or scope_state == ScopeState.CONFLICTING:
            unreliable_reasons.append(
                "Conflicting statements detected across bid sections."
            )

        # Extract alternate_spec if present
        if evidences and scope_state == ScopeState.ALTERNATE:
            assess = self.classifier.classify(
                req,
                RetrievedPassage(
                    chunk_id="spec_alt_check",
                    doc_version_id=evidences[0].doc_version_id,
                    vendor_id=vendor.vendor_id,
                    page_number=evidences[0].page_number,
                    char_start=evidences[0].char_start,
                    char_end=evidences[0].char_end,
                    bbox=evidences[0].bbox,
                    text=evidences[0].quote_text,
                    bm25_score=1.0,
                    semantic_score=1.0,
                    hybrid_score=1.0,
                ),
            )
            alternate_spec = assess.alternate_spec

        # If no active evidence was retrieved, check if all docs were superseded or missing
        if not evidences:
            if any(d.document.is_superseded for d in documents):
                unreliable_reasons.append(
                    "Only superseded documents exist for this bidder; no active evidence."
                )
            else:
                unreliable_reasons.append(
                    f"No supporting or contradicting evidence found for {req.code} (NOT_ADDRESSED)."
                )
        elif nli_label == NLILabel.NOT_ESTABLISHED and scope_state not in (
            ScopeState.ALTERNATE,
            ScopeState.CONFLICTING,
        ):
            unreliable_reasons.append(
                f"Evidence did not establish compliance ({scope_state.value})."
            )

        # For PERFORMANCE requirements, extract numeric value + unit from tables or text
        if req.category_tier == MaterialityTier.PERFORMANCE:
            table_match = _find_table_numeric_match(req, documents, all_codes)
            if table_match is not None:
                doc_id, page_no, row_text, t_val, t_unit = table_match
                quoted_val, quoted_unit = t_val, t_unit
                if not evidences and not detect_prompt_injection(row_text).injection_detected:
                    row_start, row_end, row_quote = _cite_row(documents, doc_id, page_no, row_text)
                    tbl_ev = Evidence(
                        evidence_id=f"ev_{uuid.uuid4().hex[:12]}",
                        doc_version_id=doc_id,
                        vendor_id=vendor.vendor_id,
                        page_number=page_no,
                        char_start=row_start,
                        char_end=row_end,
                        bbox=None,
                        quote_text=row_quote,
                        normalized_text_hash=normalized_text_hash(row_quote),
                        nli_label=NLILabel.SUPPORTED if t_val is not None else NLILabel.NOT_ESTABLISHED,
                        confidence=0.85 if t_val is not None else 0.30,
                    )
                    if store is not None:
                        store.add_evidence(tbl_ev)
                    evidences.append(tbl_ev)
                    if t_val is not None:
                        nli_label = NLILabel.SUPPORTED
                        scope_state = ScopeState.INCLUDED
                        unreliable_reasons = [
                            r for r in unreliable_reasons if "NOT_ADDRESSED" not in r
                        ]

            if quoted_val is None and evidences:
                # Prefer text labelled with this requirement; unrelated text is not a measurement.
                labelled = [ev for ev in evidences if contains_code(ev.quote_text, req.code)]
                for ev in labelled or evidences:
                    v, u = _extract_numeric_and_unit(
                        ev.quote_text,
                        preferred_unit=req.numeric_unit,
                        code_to_strip=req.code,
                    )
                    if v is not None:
                        quoted_val, quoted_unit = v, u
                        break

        verdict, rule_triggered, req_signoff, perf_escalated, perf_unreliable = (
            self._apply_materiality_rules(
                req=req,
                nli_label=nli_label,
                scope_state=scope_state,
                quoted_val=quoted_val,
                quoted_unit=quoted_unit,
                qualitative_supported=(
                    nli_label == NLILabel.SUPPORTED
                    and scope_state == ScopeState.INCLUDED
                    and not _missing_designations(
                        req,
                        [ev.quote_text for ev in evidences if ev.nli_label == NLILabel.SUPPORTED],
                    )
                ),
                has_quality_or_superseded_block=any(
                    "OCR" in r or "visual review" in r or "superseded" in r
                    for r in unreliable_reasons
                ),
            )
        )

        unreliable_reasons.extend(perf_unreliable)
        dedup_unreliable = list(dict.fromkeys(unreliable_reasons))
        escalated = escalated or perf_escalated or req_signoff

        evidence_ids = [ev.evidence_id for ev in evidences]
        source_locations = [_build_source_location(ev) for ev in evidences]
        primary_ev_id = evidence_ids[0] if evidence_ids else None

        gate_decision = GateDecision(
            gate_id=f"gate_{uuid.uuid4().hex[:12]}",
            tender_id=tender.tender_id,
            vendor_id=vendor.vendor_id,
            requirement_id=req.requirement_id,
            verdict=verdict,
            rule_triggered=rule_triggered,
            evidence_id=primary_ev_id,
        )
        if store is not None:
            store.add_gate_decision(gate_decision)

        evaluation = RequirementEvaluation(
            requirement_id=req.requirement_id,
            code=req.code,
            title=req.title,
            category_tier=req.category_tier,
            is_hard_gate=req.is_hard_gate,
            vendor_id=vendor.vendor_id,
            nli_label=nli_label,
            scope_state=scope_state,
            verdict=verdict,
            rule_triggered=rule_triggered,
            confidence=ver_result.confidence,
            evidence_ids=evidence_ids,
            source_locations=source_locations,
            escalated=escalated,
            requires_human_signoff=req_signoff,
            alternate_spec=alternate_spec,
            quoted_numeric_value=quoted_val,
            quoted_numeric_unit=quoted_unit,
            unreliable_reasons=dedup_unreliable,
        )
        return evaluation, gate_decision

    def _apply_materiality_rules(
        self,
        *,
        req: Requirement,
        nli_label: NLILabel,
        scope_state: ScopeState,
        quoted_val: float | None,
        quoted_unit: str | None,
        has_quality_or_superseded_block: bool,
        qualitative_supported: bool = False,
    ) -> tuple[GateVerdict, str, bool, bool, list[str]]:
        """Apply 5-tier materiality rules. Returns (verdict, rule, signoff, escalated, unreliable)."""
        tier = req.category_tier
        unreliable: list[str] = []

        # 1. CRITICAL_SAFETY_STATUTORY: mandatory human sign-off always; gaps/failures -> FAIL_GATES
        if tier == MaterialityTier.CRITICAL_SAFETY_STATUTORY:
            if has_quality_or_superseded_block:
                return (
                    GateVerdict.FAIL_GATES,
                    "CRITICAL_SAFETY_STATUTORY_UNREADABLE_OR_SUPERSEDED",
                    True,
                    True,
                    [],
                )
            if scope_state == ScopeState.ALTERNATE:
                verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
                return (
                    verdict,
                    "CRITICAL_SAFETY_STATUTORY_ALTERNATE_REQUIRES_SIGNOFF",
                    True,
                    True,
                    ["Alternate offered on critical safety/statutory requirement."],
                )
            if nli_label == NLILabel.SUPPORTED and scope_state == ScopeState.INCLUDED:
                return (
                    GateVerdict.PASS_GATES,
                    "CRITICAL_SAFETY_STATUTORY_SUPPORTED_SIGNOFF_REQUIRED",
                    True,
                    True,
                    [],
                )
            return (
                GateVerdict.FAIL_GATES,
                f"CRITICAL_SAFETY_STATUTORY_NON_COMPLIANT_{scope_state.value}",
                True,
                True,
                [],
            )

        # 2. Explicit ALTERNATE offer on non-critical tiers: never auto-pass
        if scope_state == ScopeState.ALTERNATE:
            verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
            return (
                verdict,
                f"{tier.value}_ALTERNATE_TECHNICAL_REVIEW_REQUIRED",
                True,
                True,
                ["Alternate specification requires explicit technical review."],
            )

        # 3. Unreadable / superseded / conflicting / NOT_ESTABLISHED honesty guard
        if has_quality_or_superseded_block:
            verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
            return (
                verdict,
                f"{tier.value}_UNREADABLE_OR_SUPERSEDED_EVIDENCE",
                False,
                True,
                [],
            )

        if scope_state == ScopeState.CONFLICTING:
            verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
            return (
                verdict,
                f"{tier.value}_CONFLICTING_EVIDENCE",
                True,
                True,
                [],
            )

        # 4. Explicit contradiction / exclusion / owner transfer
        if nli_label == NLILabel.CONTRADICTED or scope_state in (
            ScopeState.EXCLUDED,
            ScopeState.OWNER_RESPONSIBILITY,
        ):
            if tier in (MaterialityTier.STRUCTURAL_ESSENTIAL, MaterialityTier.PERFORMANCE):
                return (
                    GateVerdict.FAIL_GATES,
                    f"{tier.value}_EXCLUDED_OR_CONTRADICTED_{scope_state.value}",
                    False,
                    True,
                    [],
                )
            verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
            return (
                verdict,
                f"{tier.value}_DEVIATION_{scope_state.value}",
                False,
                req.is_hard_gate,
                [],
            )

        # 5. PERFORMANCE tier numeric + exact unit + tolerance checks
        if tier == MaterialityTier.PERFORMANCE:
            if nli_label == NLILabel.NOT_ESTABLISHED or scope_state == ScopeState.NOT_ADDRESSED:
                verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
                return (
                    verdict,
                    f"PERFORMANCE_NOT_ESTABLISHED_{scope_state.value}",
                    False,
                    True,
                    [],
                )

            is_qualitative = (
                req.numeric_unit is None
                and req.numeric_target is None
                and req.min_val is None
                and req.max_val is None
            )
            if is_qualitative and quoted_val is None and qualitative_supported:
                return (GateVerdict.PASS_GATES, "PERFORMANCE_QUALITATIVE_SUPPORTED", False, False, [])

            if quoted_val is None:
                verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
                unreliable.append(
                    f"No numeric value extracted for PERFORMANCE requirement {req.code}."
                )
                return (
                    verdict,
                    "PERFORMANCE_MISSING_NUMERIC_VALUE",
                    False,
                    True,
                    unreliable,
                )

            if req.numeric_unit:
                req_u = _normalize_unit(req.numeric_unit)
                q_u = _normalize_unit(quoted_unit)
                if q_u is None:
                    verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
                    unreliable.append(
                        f"Missing unit on quoted value {quoted_val}; required unit is '{req.numeric_unit}'."
                    )
                    return (
                        verdict,
                        "PERFORMANCE_MISSING_UNIT",
                        False,
                        True,
                        unreliable,
                    )
                if q_u != req_u:
                    verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
                    unreliable.append(
                        f"Unit mismatch: quoted '{quoted_unit}' vs required '{req.numeric_unit}' "
                        "(unit equivalence is never assumed)."
                    )
                    return (
                        verdict,
                        f"PERFORMANCE_UNIT_MISMATCH_{quoted_unit}_VS_{req.numeric_unit}",
                        False,
                        True,
                        unreliable,
                    )

            has_bounds = req.min_val is not None or req.max_val is not None
            if not has_bounds and req.numeric_target is None:
                verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
                unreliable.append(
                    f"No numeric_target or min_val/max_val configured on {req.code} "
                    "(tolerances are never invented)."
                )
                return (
                    verdict,
                    "PERFORMANCE_UNCONFIGURED_TARGET_OR_TOLERANCE",
                    False,
                    True,
                    unreliable,
                )

            if has_bounds:
                if req.min_val is not None and quoted_val < req.min_val:
                    return (
                        GateVerdict.FAIL_GATES,
                        f"PERFORMANCE_BELOW_MIN: {quoted_val} < {req.min_val} {req.numeric_unit or ''}".strip(),
                        False,
                        True,
                        [],
                    )
                if req.max_val is not None and quoted_val > req.max_val:
                    return (
                        GateVerdict.FAIL_GATES,
                        f"PERFORMANCE_ABOVE_MAX: {quoted_val} > {req.max_val} {req.numeric_unit or ''}".strip(),
                        False,
                        True,
                        [],
                    )
                if scope_state == ScopeState.CONDITIONAL:
                    return (
                        GateVerdict.CONDITIONAL,
                        f"PERFORMANCE_CONDITIONAL_WITHIN_RANGE: {quoted_val}",
                        False,
                        True,
                        [],
                    )
                return (
                    GateVerdict.PASS_GATES,
                    f"PERFORMANCE_WITHIN_TOLERANCE: {quoted_val} {quoted_unit or ''}".strip(),
                    False,
                    False,
                    [],
                )

            # Exact target comparison (no invented tolerance)
            if quoted_val == req.numeric_target:
                if scope_state == ScopeState.CONDITIONAL:
                    return (
                        GateVerdict.CONDITIONAL,
                        f"PERFORMANCE_CONDITIONAL_TARGET_MATCH: {quoted_val}",
                        False,
                        True,
                        [],
                    )
                return (
                    GateVerdict.PASS_GATES,
                    f"PERFORMANCE_EXACT_TARGET_MATCH: {quoted_val} {quoted_unit or ''}".strip(),
                    False,
                    False,
                    [],
                )
            return (
                GateVerdict.FAIL_GATES,
                f"PERFORMANCE_TARGET_MISMATCH: {quoted_val} != {req.numeric_target} {req.numeric_unit or ''}".strip(),
                False,
                True,
                [],
            )

        # 6. Remaining tiers: STRUCTURAL_ESSENTIAL, DOCUMENTATION, COSMETIC_PREFERENCE
        if nli_label == NLILabel.SUPPORTED and scope_state == ScopeState.INCLUDED:
            return (
                GateVerdict.PASS_GATES,
                f"{tier.value}_SUPPORTED",
                False,
                False,
                [],
            )

        verdict = GateVerdict.FAIL_GATES if req.is_hard_gate else GateVerdict.CONDITIONAL
        return (
            verdict,
            f"{tier.value}_{scope_state.value}",
            False,
            scope_state == ScopeState.CONDITIONAL or req.is_hard_gate,
            [],
        )
