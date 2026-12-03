"""End-to-end BidGuard orchestration pipeline (Intake -> Agents -> Gates -> MCDA -> Audit)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from bidguard.agents import (
    BidLeveler,
    BidLevelingReport,
    DeliveryRecord,
    DeliveryScoringRule,
    LeadTimeOracle,
    LeadTimeReport,
    SpecGuard,
    SpecGuardResult,
    VendorRegistryConnector,
    VendorScoreAgent,
    VendorScoreReport,
    VerificationStatus,
)
from bidguard.core.config import BidGuardSettings
from bidguard.decision import (
    DecisionAuditBundle,
    GateEvaluationSummary,
    GateEvaluator,
    HumanOverrideRecord,
    MCDARankingResult,
    MCDAScorer,
    SensitivityAnalysisResult,
    SensitivityAnalyzer,
    build_audit_metadata,
    record_decision_bundle,
)
from bidguard.intake.parser import DocumentIntakeParser, ParsedDocument
from bidguard.knowledge.models import (
    AuditEvent,
    DocumentRecord,
    Evidence,
    NLILabel,
    Requirement,
    ScopeItem,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore


def _new_audit_event_id() -> str:
    return f"evt-{uuid.uuid4().hex[:16]}"


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


class Citation(BaseModel):
    """Source-grounded evidence citation with revision and quality metadata."""

    evidence_id: str
    doc_version_id: str
    vendor_id: str | None = None
    filename: str = ""
    page_number: int
    char_start: int
    char_end: int
    quote_text: str
    nli_label: NLILabel = NLILabel.NOT_ESTABLISHED
    revision_label: str | None = None
    is_superseded: bool = False
    quality_flags: list[str] = Field(default_factory=list)


class PackageDocumentInput(BaseModel):
    """Input descriptor for a tender or bidder document in a procurement package."""

    path: str | Path
    doc_role: str = "tender_spec"
    vendor_id: str | None = None


class IngestTenderResult(BaseModel):
    """Structured output from ingesting a tender package and its metadata."""

    tender: Tender
    vendors: list[Vendor] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)
    scope_items: list[ScopeItem] = Field(default_factory=list)
    parsed_documents: list[ParsedDocument] = Field(default_factory=list)
    superseded_doc_ids: list[str] = Field(default_factory=list)
    quality_warnings: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    audit_event_ids: list[str] = Field(default_factory=list)


class EvaluateTenderResult(BaseModel):
    """Complete end-to-end evaluation output for a procurement tender."""

    tender_id: str
    tender_title: str
    bid_leveling: BidLevelingReport
    spec_guard: SpecGuardResult
    vendor_scores: VendorScoreReport
    lead_times: LeadTimeReport
    gate_summary: GateEvaluationSummary
    mcda_ranking: MCDARankingResult
    sensitivity_analysis: SensitivityAnalysisResult
    audit_bundle: DecisionAuditBundle
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _normalize_file_entry(
    entry: PackageDocumentInput | Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    if isinstance(entry, PackageDocumentInput):
        return {
            "path": entry.path,
            "doc_role": entry.doc_role,
            "vendor_id": entry.vendor_id,
        }
    if isinstance(entry, Mapping):
        return {
            "path": entry["path"],
            "doc_role": entry.get("doc_role", "tender_spec"),
            "vendor_id": entry.get("vendor_id"),
        }
    return {
        "path": entry,
        "doc_role": "tender_spec",
        "vendor_id": None,
    }


def _persist_tender_entities_idempotent(
    store: KnowledgeStore,
    tender: Tender,
    vendors: Sequence[Vendor] = (),
    requirements: Sequence[Requirement] = (),
    scope_items: Sequence[ScopeItem] = (),
    update_existing: bool = True,
) -> None:
    """Persist tender entities. Existing rows are updated only when update_existing is True."""
    store.init_schema()
    if update_existing or store.get_tender(tender.tender_id) is None:
        store.create_tender(tender, update=update_existing)

    existing_vendors = {v.vendor_id for v in store.list_vendors(tender.tender_id)}
    for vendor in vendors:
        if update_existing or vendor.vendor_id not in existing_vendors:
            store.add_vendor(vendor, update=update_existing)

    existing_reqs = {r.requirement_id for r in store.list_requirements(tender.tender_id)}
    for req in requirements:
        if update_existing or req.requirement_id not in existing_reqs:
            store.add_requirement(req, update=update_existing)

    existing_items = {i.scope_item_id for i in store.list_scope_items(tender.tender_id)}
    for item in scope_items:
        if update_existing or item.scope_item_id not in existing_items:
            store.add_scope_item(item, update=update_existing)


def _persist_parsed_documents_idempotent(
    store: KnowledgeStore,
    parsed_documents: Sequence[ParsedDocument],
) -> None:
    """Persist parsed documents and pages idempotently, preserving supersession flags."""
    for parsed in parsed_documents:
        doc = parsed.document
        existing = store.get_document(doc.doc_version_id)
        if existing is None:
            store.add_document(doc)
            for page in parsed.pages:
                store.add_doc_page(page)
        elif doc.is_superseded and not existing.is_superseded:
            store.mark_document_superseded(doc.doc_version_id, True)


def _build_quality_warnings(parsed_documents: Sequence[ParsedDocument]) -> list[str]:
    warnings: list[str] = []
    for parsed in parsed_documents:
        filename = parsed.document.filename
        for report in parsed.quality_reports:
            if report.flags:
                warnings.append(
                    f"{filename} (p.{report.page_number}): {', '.join(report.flags)}"
                )
            elif report.visual_review_required:
                warnings.append(
                    f"{filename} (p.{report.page_number}): VISUAL_REVIEW_REQUIRED"
                )
    return _dedupe_preserve_order(warnings)


def _build_corporate_checks(
    vendor_scores: VendorScoreReport,
) -> dict[str, dict[str, Any]]:
    """Extract verified corporate gate flags without inventing data for NOT_VERIFIED."""
    checks_by_vendor: dict[str, dict[str, Any]] = {}
    for profile in vendor_scores.profiles:
        checks: dict[str, Any] = {}
        for fact in profile.facts:
            if fact.verification_status != VerificationStatus.VERIFIED:
                continue
            if isinstance(fact.value, Mapping):
                if fact.value.get("blacklisted") is True:
                    checks["blacklisted"] = True
                if fact.value.get("tax_clearance") is False:
                    checks["tax_clearance"] = False
                if fact.value.get("registration_valid") is False:
                    checks["registration_valid"] = False
        checks_by_vendor[profile.vendor_id] = checks
    return checks_by_vendor


def _isolate_vendor_documents(
    vendors: Sequence[Vendor],
    documents_by_vendor: Mapping[str, Sequence[ParsedDocument]] | None,
) -> dict[str, list[ParsedDocument]]:
    """Enforce strict bidder isolation so each vendor only receives its own documents."""
    source_map = documents_by_vendor or {}
    isolated: dict[str, list[ParsedDocument]] = {}
    for vendor in vendors:
        vendor_docs = [
            doc
            for doc in source_map.get(vendor.vendor_id, ())
            if doc.document.vendor_id == vendor.vendor_id
        ]
        isolated[vendor.vendor_id] = vendor_docs
    return isolated


def _build_citations(
    evidence_items: Sequence[Evidence],
    parsed_documents: Sequence[ParsedDocument],
    store: KnowledgeStore | None = None,
) -> list[Citation]:
    """Assemble deduplicated Citation models enriched with filename, revision, and quality flags."""
    doc_by_id: dict[str, ParsedDocument] = {
        doc.document.doc_version_id: doc for doc in parsed_documents
    }
    store_doc_cache: dict[str, DocumentRecord | None] = {}
    store_pages_cache: dict[str, dict[int, list[str]]] = {}

    citations: list[Citation] = []
    seen_evidence_ids: set[str] = set()

    for ev in evidence_items:
        if ev.evidence_id in seen_evidence_ids:
            continue
        seen_evidence_ids.add(ev.evidence_id)

        parsed = doc_by_id.get(ev.doc_version_id)
        if parsed is not None:
            doc_rec: DocumentRecord | None = parsed.document
            page_flags = next(
                (p.quality_flags for p in parsed.pages if p.page_number == ev.page_number),
                [],
            )
        else:
            if ev.doc_version_id not in store_doc_cache:
                store_doc_cache[ev.doc_version_id] = (
                    store.get_document(ev.doc_version_id) if store is not None else None
                )
            doc_rec = store_doc_cache[ev.doc_version_id]
            if ev.doc_version_id not in store_pages_cache:
                pages = store.list_doc_pages(ev.doc_version_id) if store is not None else []
                store_pages_cache[ev.doc_version_id] = {
                    p.page_number: list(p.quality_flags) for p in pages
                }
            page_flags = store_pages_cache[ev.doc_version_id].get(ev.page_number, [])

        citations.append(
            Citation(
                evidence_id=ev.evidence_id,
                doc_version_id=ev.doc_version_id,
                vendor_id=ev.vendor_id,
                filename=doc_rec.filename if doc_rec is not None else "",
                page_number=ev.page_number,
                char_start=ev.char_start,
                char_end=ev.char_end,
                quote_text=ev.quote_text,
                nli_label=ev.nli_label,
                revision_label=doc_rec.revision_label if doc_rec is not None else None,
                is_superseded=doc_rec.is_superseded if doc_rec is not None else False,
                quality_flags=list(page_flags),
            )
        )

    return citations


class BidGuardPipeline:
    """Orchestrates intake, Layer 3 agents, mandatory gates, MCDA ranking, sensitivity, and audit."""

    def __init__(
        self,
        settings: BidGuardSettings | None = None,
        store: KnowledgeStore | None = None,
    ) -> None:
        self.settings = settings or BidGuardSettings()
        self.store = store
        self.parser = DocumentIntakeParser()
        self.bid_leveler = BidLeveler()
        self.spec_guard = SpecGuard()
        self.gate_evaluator = GateEvaluator(store=self.store)
        self.mcda_scorer = MCDAScorer(weights=self.settings.mcda_weights)
        self.sensitivity_analyzer = SensitivityAnalyzer(scorer=self.mcda_scorer)

    def ingest_tender_package(
        self,
        tender: Tender,
        files: Sequence[PackageDocumentInput | Mapping[str, Any] | str | Path],
        vendors: Sequence[Vendor] = (),
        requirements: Sequence[Requirement] = (),
        scope_items: Sequence[ScopeItem] = (),
        store: KnowledgeStore | None = None,
        persist: bool = True,
    ) -> IngestTenderResult:
        """Parse a tender document package, detect revisions/quality issues, and persist idempotently."""
        active_store = store if store is not None else self.store
        normalized_files = [_normalize_file_entry(entry) for entry in files]

        parsed_documents = self.parser.ingest_package(
            tender_id=tender.tender_id,
            files=normalized_files,
            store=None,
        )

        superseded_doc_ids = [
            doc.document.doc_version_id
            for doc in parsed_documents
            if doc.document.is_superseded
        ]
        quality_warnings = _build_quality_warnings(parsed_documents)
        audit_event_ids: list[str] = []

        if persist and active_store is not None:
            _persist_tender_entities_idempotent(
                store=active_store,
                tender=tender,
                vendors=vendors,
                requirements=requirements,
                scope_items=scope_items,
            )
            _persist_parsed_documents_idempotent(
                store=active_store,
                parsed_documents=parsed_documents,
            )
            event = AuditEvent(
                audit_event_id=_new_audit_event_id(),
                tender_id=tender.tender_id,
                event_type="TENDER_PACKAGE_INGESTED",
                actor="bidguard-pipeline",
                payload={
                    "tender_id": tender.tender_id,
                    "document_count": len(parsed_documents),
                    "vendor_count": len(vendors),
                    "requirement_count": len(requirements),
                    "scope_item_count": len(scope_items),
                    "superseded_doc_ids": superseded_doc_ids,
                    "quality_warning_count": len(quality_warnings),
                },
            )
            active_store.log_audit_event(event)
            audit_event_ids.append(event.audit_event_id)

        evidence_items: list[Evidence] = []
        if active_store is not None:
            for doc in parsed_documents:
                evidence_items.extend(
                    active_store.list_evidence(doc_version_id=doc.document.doc_version_id)
                )
        citations = _build_citations(evidence_items, parsed_documents, store=active_store)

        return IngestTenderResult(
            tender=tender,
            vendors=list(vendors),
            requirements=list(requirements),
            scope_items=list(scope_items),
            parsed_documents=parsed_documents,
            superseded_doc_ids=superseded_doc_ids,
            quality_warnings=quality_warnings,
            citations=citations,
            audit_event_ids=audit_event_ids,
        )

    def evaluate_tender_package(
        self,
        tender: Tender,
        vendors: Sequence[Vendor],
        requirements: Sequence[Requirement],
        scope_items: Sequence[ScopeItem],
        documents_by_vendor: Mapping[str, Sequence[ParsedDocument]] | None = None,
        tender_documents: Sequence[ParsedDocument] = (),
        equipment_category: str = "switchgear",
        historical_records: Sequence[DeliveryRecord] | None = None,
        delivery_scoring_rule: DeliveryScoringRule | None = None,
        mcda_weights: Mapping[str, float] | None = None,
        alternative_weightings: Mapping[str, Mapping[str, float]] | None = None,
        cost_shift_pct: float = 0.10,
        human_overrides: Sequence[HumanOverrideRecord] | None = None,
        vendor_connectors: Sequence[VendorRegistryConnector] | None = None,
        store: KnowledgeStore | None = None,
        top_k: int = 5,
    ) -> EvaluateTenderResult:
        """Run full Layer 3-6 evaluation: agents -> mandatory gates -> MCDA -> sensitivity -> audit."""
        active_store = store if store is not None else self.store
        isolated_docs = _isolate_vendor_documents(vendors, documents_by_vendor)

        all_parsed_docs_by_id: dict[str, ParsedDocument] = {}
        for doc in tender_documents:
            all_parsed_docs_by_id[doc.document.doc_version_id] = doc
        for vendor_docs in isolated_docs.values():
            for doc in vendor_docs:
                all_parsed_docs_by_id[doc.document.doc_version_id] = doc
        all_parsed_docs = list(all_parsed_docs_by_id.values())

        if active_store is not None:
            _persist_tender_entities_idempotent(
                store=active_store,
                tender=tender,
                vendors=vendors,
                requirements=requirements,
                scope_items=scope_items,
            )
            _persist_parsed_documents_idempotent(
                store=active_store,
                parsed_documents=all_parsed_docs,
            )

        # Layer 3 Agents
        bid_leveling = self.bid_leveler.level_tender(
            tender=tender,
            vendors=vendors,
            scope_items=scope_items,
            documents_by_vendor=isolated_docs,
            other_codes=[r.code for r in requirements if r.code],
            store=active_store,
            top_k=top_k,
        )
        spec_guard = self.spec_guard.evaluate_tender(
            tender=tender,
            vendors=vendors,
            requirements=requirements,
            documents_by_vendor=isolated_docs,
            other_codes=[s.code for s in scope_items if s.code],
            store=active_store,
            top_k=top_k,
        )
        vendor_agent = VendorScoreAgent(
            settings=self.settings,
            store=active_store,
            connectors=vendor_connectors,
        )
        vendor_scores = vendor_agent.assess_tender(
            tender=tender,
            vendors=vendors,
            documents_by_vendor=isolated_docs,
            store=active_store,
        )
        lead_time_oracle = LeadTimeOracle(scoring_rule=delivery_scoring_rule)
        lead_times = lead_time_oracle.predict_for_tender(
            tender=tender,
            vendors=vendors,
            equipment_category=equipment_category,
            historical_records=historical_records,
            scoring_rule=delivery_scoring_rule,
        )

        # Layer 5 Mandatory Gates BEFORE MCDA Ranking
        corporate_checks = _build_corporate_checks(vendor_scores)
        gate_summary = self.gate_evaluator.evaluate(
            tender=tender,
            vendors=vendors,
            spec_matrices=spec_guard.vendor_matrices,
            corporate_checks=corporate_checks,
            human_overrides=human_overrides,
            store=active_store,
        )

        # Combine VendorScore and LeadTimeOracle criterion inputs
        criterion_inputs = vendor_scores.to_criterion_inputs()
        criterion_inputs = lead_times.to_criterion_inputs(existing_inputs=criterion_inputs)

        applied_weights = (
            dict(mcda_weights) if mcda_weights is not None else dict(self.settings.mcda_weights)
        )
        mcda_ranking = self.mcda_scorer.rank_bidders(
            tender_id=tender.tender_id,
            gate_summary=gate_summary,
            leveled_bids=bid_leveling.results,
            spec_matrices=spec_guard.vendor_matrices,
            criterion_inputs=criterion_inputs,
            weights=applied_weights,
        )
        sensitivity_analysis = self.sensitivity_analyzer.analyze(
            tender_id=tender.tender_id,
            gate_summary=gate_summary,
            leveled_bids=bid_leveling.results,
            spec_matrices=spec_guard.vendor_matrices,
            criterion_inputs=criterion_inputs,
            baseline_weights=applied_weights,
            alternative_weightings=alternative_weightings,
            cost_shift_pct=cost_shift_pct,
        )

        # Collect source-grounded citations
        evidence_items: list[Evidence] = []
        for bid_res in bid_leveling.results:
            evidence_items.extend(bid_res.evidence_items)
        if active_store is not None:
            for vendor in vendors:
                evidence_items.extend(
                    active_store.list_evidence(
                        vendor_id=vendor.vendor_id, tender_id=tender.tender_id
                    )
                )
        citations = _build_citations(evidence_items, all_parsed_docs, store=active_store)

        # Layer 6 Audit Bundle
        doc_records_by_id: dict[str, DocumentRecord] = {
            doc.document.doc_version_id: doc.document for doc in all_parsed_docs
        }
        if active_store is not None:
            for stored_doc in active_store.list_documents(tender.tender_id):
                doc_records_by_id.setdefault(stored_doc.doc_version_id, stored_doc)

        audit_metadata = build_audit_metadata(
            tender_id=tender.tender_id,
            documents=list(doc_records_by_id.values()),
            parser_names=[doc.parser_version for doc in all_parsed_docs],
            model_names=["BidLeveler", "SpecGuard", "VendorScoreAgent", "LeadTimeOracle"],
            retrieved_evidence_ids=[c.evidence_id for c in citations],
            cost_assumptions={
                "currency": tender.currency,
                "equipment_category": equipment_category,
                "cost_shift_pct": cost_shift_pct,
                "mcda_weights": dict(mcda_ranking.applied_weights),
                "delivery_scoring_rule_configured": delivery_scoring_rule is not None,
            },
        )
        audit_bundle = record_decision_bundle(
            tender_id=tender.tender_id,
            gate_summary=gate_summary,
            mcda_ranking=mcda_ranking,
            sensitivity_analysis=sensitivity_analysis,
            metadata=audit_metadata,
            tender_title=tender.title,
            human_overrides=human_overrides,
            store=active_store,
            actor="bidguard-pipeline",
        )

        # Aggregate limitations & reliability warnings without hiding uncertainty
        limitations: list[str] = []
        for bid_res in bid_leveling.results:
            for flag in bid_res.review_flags:
                limitations.append(f"[{bid_res.vendor_name}] {flag}")
        for matrix in spec_guard.vendor_matrices:
            if matrix.unreliable_requirements:
                limitations.append(
                    f"[{matrix.vendor_name}] Unreliable technical requirements: "
                    f"{', '.join(matrix.unreliable_requirements)}"
                )
        for profile in vendor_scores.profiles:
            for lim in profile.limitations:
                limitations.append(f"[{profile.vendor_name}] {lim}")
        for forecast in lead_times.forecasts:
            for lim in forecast.limitations:
                prefix = forecast.vendor_name or forecast.vendor_id or "Delivery"
                limitations.append(f"[{prefix}] {lim}")
        limitations.extend(mcda_ranking.reliability_warnings)

        return EvaluateTenderResult(
            tender_id=tender.tender_id,
            tender_title=tender.title,
            bid_leveling=bid_leveling,
            spec_guard=spec_guard,
            vendor_scores=vendor_scores,
            lead_times=lead_times,
            gate_summary=gate_summary,
            mcda_ranking=mcda_ranking,
            sensitivity_analysis=sensitivity_analysis,
            audit_bundle=audit_bundle,
            citations=citations,
            limitations=_dedupe_preserve_order(limitations),
        )


def ingest_tender_package(
    tender: Tender,
    files: Sequence[PackageDocumentInput | Mapping[str, Any] | str | Path],
    vendors: Sequence[Vendor] = (),
    requirements: Sequence[Requirement] = (),
    scope_items: Sequence[ScopeItem] = (),
    store: KnowledgeStore | None = None,
    persist: bool = True,
    settings: BidGuardSettings | None = None,
) -> IngestTenderResult:
    """Module-level convenience wrapper for BidGuardPipeline.ingest_tender_package."""
    return BidGuardPipeline(settings=settings, store=store).ingest_tender_package(
        tender=tender,
        files=files,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        store=store,
        persist=persist,
    )


def evaluate_tender_package(
    tender: Tender,
    vendors: Sequence[Vendor],
    requirements: Sequence[Requirement],
    scope_items: Sequence[ScopeItem],
    documents_by_vendor: Mapping[str, Sequence[ParsedDocument]] | None = None,
    tender_documents: Sequence[ParsedDocument] = (),
    equipment_category: str = "switchgear",
    historical_records: Sequence[DeliveryRecord] | None = None,
    delivery_scoring_rule: DeliveryScoringRule | None = None,
    mcda_weights: Mapping[str, float] | None = None,
    alternative_weightings: Mapping[str, Mapping[str, float]] | None = None,
    cost_shift_pct: float = 0.10,
    human_overrides: Sequence[HumanOverrideRecord] | None = None,
    vendor_connectors: Sequence[VendorRegistryConnector] | None = None,
    store: KnowledgeStore | None = None,
    top_k: int = 5,
    settings: BidGuardSettings | None = None,
) -> EvaluateTenderResult:
    """Module-level convenience wrapper for BidGuardPipeline.evaluate_tender_package."""
    return BidGuardPipeline(settings=settings, store=store).evaluate_tender_package(
        tender=tender,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        documents_by_vendor=documents_by_vendor,
        tender_documents=tender_documents,
        equipment_category=equipment_category,
        historical_records=historical_records,
        delivery_scoring_rule=delivery_scoring_rule,
        mcda_weights=mcda_weights,
        alternative_weightings=alternative_weightings,
        cost_shift_pct=cost_shift_pct,
        human_overrides=human_overrides,
        vendor_connectors=vendor_connectors,
        store=store,
        top_k=top_k,
    )


__all__ = [
    "BidGuardPipeline",
    "Citation",
    "EvaluateTenderResult",
    "IngestTenderResult",
    "PackageDocumentInput",
    "evaluate_tender_package",
    "ingest_tender_package",
]
