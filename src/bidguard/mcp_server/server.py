"""BidGuard MCP Server exposing procurement evaluation tools via FastMCP or JSON-RPC 2.0 fallback."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bidguard.agents.bid_leveler import BidLeveler, BidLevelingReport, LeveledBidResult
from bidguard.agents.lead_time_oracle import (
    DeliveryRecord,
    DeliveryScoringRule,
    LeadTimeForecast,
    LeadTimeOracle,
    LeadTimeReport,
    load_delivery_records_from_csv,
)
from bidguard.agents.spec_guard import SpecGuard, SpecGuardResult, VendorSpecMatrix
from bidguard.agents.vendor_score import VendorScoreAgent, VendorScoreProfile, VendorScoreReport
from bidguard.core.config import BidGuardSettings
from bidguard.decision.models import HumanOverrideRecord
from bidguard.intake.parser import (
    DocumentIntakeParser,
    ParsedChunk,
    ParsedDocument,
    _split_text_chunks,
)
from bidguard.intake.quality_gate import assess_page_quality
from bidguard.intake.revision import RevisionInfo
from bidguard.intake.table_binder import BoundTable, extract_text_tables, locate_row
from bidguard.knowledge.models import (
    DocumentRecord,
    Requirement,
    ScopeItem,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore

try:  # pragma: no cover - optional dependency
    from fastmcp import FastMCP  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback active when fastmcp is absent
    FastMCP = None  # type: ignore[assignment,misc]

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

TOOL_NAMES: tuple[str, ...] = (
    "ingest_tender_package",
    "level_bids",
    "check_compliance",
    "score_vendor",
    "predict_lead_time",
    "evaluate_tender_package",
)

MCP_PROTOCOL_VERSION = "2025-03-26"
SERVER_NAME = "bidguard-mcp"
SERVER_VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# Serialization & coercion helpers
# ---------------------------------------------------------------------------


def _to_jsonable(value: Any) -> Any:
    """Recursively convert Pydantic models, Paths, dates, and enums into JSON-safe types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "model_dump"):
        return _to_jsonable(value.model_dump(mode="json"))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    return str(value)


def _dedupe_strings(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _dedupe_citations(citations: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for cit in citations:
        key = json.dumps(cit, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append(cit)
    return out


def _open_store(db_path: str | Path | None) -> KnowledgeStore | None:
    if not db_path:
        return None
    store = KnowledgeStore(Path(db_path))
    store.init_schema()
    return store


def _coerce_tender(
    tender: Tender | Mapping[str, Any] | str | None,
    store: KnowledgeStore | None = None,
) -> Tender:
    if isinstance(tender, Tender):
        return tender
    if isinstance(tender, Mapping):
        return Tender.model_validate(dict(tender))
    if isinstance(tender, str) and store is not None:
        loaded = store.get_tender(tender)
        if loaded is not None:
            return loaded
        raise ValueError(f"Tender '{tender}' not found in KnowledgeStore.")
    if tender is None and store is not None:
        tenders = store.list_tenders()
        if len(tenders) == 1:
            return tenders[0]
        if len(tenders) > 1:
            raise ValueError("Multiple tenders found in KnowledgeStore; specify tender or tender_id.")
    raise ValueError("A valid 'tender' object (or tender_id with db_path) is required.")


def _coerce_vendors(
    vendors: Sequence[Vendor | Mapping[str, Any]] | None,
    tender_id: str,
    store: KnowledgeStore | None = None,
) -> list[Vendor]:
    if vendors is not None:
        result: list[Vendor] = []
        for item in vendors:
            if isinstance(item, Vendor):
                result.append(item)
            else:
                data = dict(item)
                data.setdefault("tender_id", tender_id)
                result.append(Vendor.model_validate(data))
        return result
    if store is not None:
        return store.list_vendors(tender_id)
    return []


def _coerce_vendor(
    vendor: Vendor | Mapping[str, Any] | str | None,
    tender_id: str,
    store: KnowledgeStore | None = None,
) -> Vendor:
    if isinstance(vendor, Vendor):
        return vendor
    if isinstance(vendor, Mapping):
        data = dict(vendor)
        data.setdefault("tender_id", tender_id)
        return Vendor.model_validate(data)
    if isinstance(vendor, str) and store is not None:
        loaded = store.get_vendor(vendor, tender_id)
        if loaded is not None:
            return loaded
        raise ValueError(f"Vendor '{vendor}' not found in KnowledgeStore.")
    raise ValueError("A valid 'vendor' object (or vendor_id with db_path) is required.")


def _coerce_scope_items(
    scope_items: Sequence[ScopeItem | Mapping[str, Any]] | None,
    tender_id: str,
    store: KnowledgeStore | None = None,
) -> list[ScopeItem]:
    if scope_items is not None:
        result: list[ScopeItem] = []
        for item in scope_items:
            if isinstance(item, ScopeItem):
                result.append(item)
            else:
                data = dict(item)
                data.setdefault("tender_id", tender_id)
                result.append(ScopeItem.model_validate(data))
        return result
    if store is not None:
        return store.list_scope_items(tender_id)
    return []


def _coerce_requirements(
    requirements: Sequence[Requirement | Mapping[str, Any]] | None,
    tender_id: str,
    store: KnowledgeStore | None = None,
) -> list[Requirement]:
    if requirements is not None:
        result: list[Requirement] = []
        for item in requirements:
            if isinstance(item, Requirement):
                result.append(item)
            else:
                data = dict(item)
                data.setdefault("tender_id", tender_id)
                result.append(Requirement.model_validate(data))
        return result
    if store is not None:
        return store.list_requirements(tender_id)
    return []


def _reconstruct_parsed_document_from_store(
    store: KnowledgeStore,
    doc_record: DocumentRecord,
) -> ParsedDocument:
    """Reconstruct a ParsedDocument from persisted KnowledgeStore pages."""
    pages = store.list_doc_pages(doc_record.doc_version_id)
    quality_reports = [
        assess_page_quality(page.page_number, page.text_content) for page in pages
    ]
    tables: list[BoundTable] = []
    chunks: list[ParsedChunk] = []

    for page in pages:
        page_tables = extract_text_tables(page.text_content, page_number=page.page_number)
        tables.extend(page_tables)
        for c_idx, (c_start, c_end, c_text) in enumerate(_split_text_chunks(page.text_content)):
            chunks.append(
                ParsedChunk(
                    chunk_id=f"{doc_record.doc_version_id}-p{page.page_number}-c{c_idx}",
                    doc_version_id=doc_record.doc_version_id,
                    page_number=page.page_number,
                    char_start=c_start,
                    char_end=c_end,
                    text=c_text,
                    chunk_type="text",
                    is_superseded=doc_record.is_superseded,
                )
            )
        for t_idx, table in enumerate(page_tables):
            t_start, t_end = locate_row(page.text_content, table.headers)
            table_text = page.text_content[t_start:t_end]
            if table_text:
                chunks.append(
                    ParsedChunk(
                        chunk_id=f"{doc_record.doc_version_id}-p{page.page_number}-t{t_idx}",
                        doc_version_id=doc_record.doc_version_id,
                        page_number=page.page_number,
                        char_start=t_start,
                        char_end=t_end,
                        text=table_text,
                        chunk_type="table",
                        is_superseded=doc_record.is_superseded,
                        table_data=table,
                    )
                )

    return ParsedDocument(
        document=doc_record,
        revision=RevisionInfo(
            revision_label=doc_record.revision_label,
            issue_date=doc_record.issue_date,
        ),
        pages=pages,
        quality_reports=quality_reports,
        tables=tables,
        chunks=chunks,
        parser_version=doc_record.parser_version,
        ocr_engine=doc_record.ocr_engine,
    )


def _parse_file_entries(
    entries: Sequence[str | Path | Mapping[str, Any]],
    *,
    parser: DocumentIntakeParser,
    tender_id: str,
    default_role: str = "vendor_bid",
    default_vendor_id: str | None = None,
) -> list[ParsedDocument]:
    """Parse files together so older revisions are marked superseded."""
    files = [
        {"path": entry, "doc_role": default_role, "vendor_id": default_vendor_id}
        if isinstance(entry, (str, Path))
        else {
            "path": entry["path"],
            "doc_role": str(entry.get("doc_role", default_role)),
            "vendor_id": entry.get("vendor_id") or default_vendor_id,
        }
        for entry in entries
    ]
    return parser.ingest_package(tender_id=tender_id, files=files)


def _persist_inputs(
    store: KnowledgeStore | None,
    tender: Tender,
    vendors: Sequence[Vendor],
    docs_by_vendor: Mapping[str, Sequence[ParsedDocument]],
    requirements: Sequence[Requirement] = (),
    scope_items: Sequence[ScopeItem] = (),
) -> None:
    """Save what a tool's results will refer to; never overwrites already saved details."""
    if store is None:
        return
    from bidguard.pipeline import (
        _persist_parsed_documents_idempotent,
        _persist_tender_entities_idempotent,
    )

    _persist_tender_entities_idempotent(
        store, tender, vendors, requirements, scope_items, update_existing=False
    )
    _persist_parsed_documents_idempotent(
        store, [d for v in vendors for d in docs_by_vendor.get(v.vendor_id, ())]
    )


def _resolve_documents_by_vendor(
    *,
    tender_id: str,
    vendors: Sequence[Vendor],
    files_by_vendor: Mapping[str, Sequence[str | Path | Mapping[str, Any]]] | None = None,
    files: Sequence[str | Path | Mapping[str, Any]] | None = None,
    store: KnowledgeStore | None = None,
) -> tuple[dict[str, list[ParsedDocument]], list[str]]:
    """Build vendor_id -> list[ParsedDocument] from files_by_vendor, files, or KnowledgeStore."""
    parser = DocumentIntakeParser()
    docs_by_vendor: dict[str, list[ParsedDocument]] = {v.vendor_id: [] for v in vendors}
    limitations: list[str] = []

    if files_by_vendor:
        for vid, entries in files_by_vendor.items():
            docs_by_vendor.setdefault(vid, []).extend(
                _parse_file_entries(
                    entries, parser=parser, tender_id=tender_id, default_vendor_id=vid
                )
            )
        return docs_by_vendor, limitations

    if files:
        only_vendor = vendors[0].vendor_id if len(vendors) == 1 else None
        for parsed in _parse_file_entries(
            files,
            parser=parser,
            tender_id=tender_id,
            default_role="vendor_bid" if only_vendor else "tender_spec",
            default_vendor_id=only_vendor,
        ):
            if parsed.document.vendor_id:
                docs_by_vendor.setdefault(parsed.document.vendor_id, []).append(parsed)
        return docs_by_vendor, limitations

    if store is not None:
        for vendor in vendors:
            records = store.list_documents(
                tender_id=tender_id,
                vendor_id=vendor.vendor_id,
                include_superseded=False,
            )
            docs_by_vendor[vendor.vendor_id] = [
                _reconstruct_parsed_document_from_store(store, rec) for rec in records
            ]
        return docs_by_vendor, limitations

    limitations.append("No vendor documents or db_path provided; evaluation relied on empty document sets.")
    return docs_by_vendor, limitations


def _extract_leveling_citations_and_limitations(
    report_or_result: BidLevelingReport | LeveledBidResult,
) -> tuple[list[dict[str, Any]], list[str]]:
    results = (
        report_or_result.results
        if isinstance(report_or_result, BidLevelingReport)
        else [report_or_result]
    )
    citations: list[dict[str, Any]] = []
    limitations: list[str] = []

    for res in results:
        limitations.extend(res.review_flags)
        ev_by_id = {ev.evidence_id: ev for ev in res.evidence_items}
        for mapping in res.scope_mappings:
            ev = ev_by_id.get(mapping.evidence_id) if mapping.evidence_id else None
            if ev is not None or mapping.source_location:
                loc = mapping.source_location or {}
                citations.append(
                    {
                        "vendor_id": res.vendor_id,
                        "scope_item_id": mapping.scope_item_id,
                        "scope_code": mapping.code,
                        "evidence_id": mapping.evidence_id,
                        "doc_version_id": ev.doc_version_id if ev else loc.get("doc_version_id"),
                        "page_number": ev.page_number if ev else loc.get("page_number"),
                        "char_start": ev.char_start if ev else loc.get("char_start"),
                        "char_end": ev.char_end if ev else loc.get("char_end"),
                        "quote_text": ev.quote_text if ev else loc.get("quote_text"),
                        "nli_label": ev.nli_label.value if ev else None,
                    }
                )
    return _dedupe_citations(citations), _dedupe_strings(limitations)


def _extract_spec_citations_and_limitations(
    result_or_matrix: SpecGuardResult | VendorSpecMatrix,
) -> tuple[list[dict[str, Any]], list[str]]:
    matrices = (
        result_or_matrix.vendor_matrices
        if isinstance(result_or_matrix, SpecGuardResult)
        else [result_or_matrix]
    )
    citations: list[dict[str, Any]] = []
    limitations: list[str] = []

    for matrix in matrices:
        if matrix.requires_human_signoff:
            limitations.append(
                f"Vendor {matrix.vendor_id} ({matrix.vendor_name}) requires human sign-off."
            )
        for req_code in matrix.unreliable_requirements:
            limitations.append(
                f"Vendor {matrix.vendor_id} requirement {req_code} flagged as unreliable."
            )
        for ev in matrix.evaluations:
            limitations.extend(ev.unreliable_reasons)
            for idx, loc in enumerate(ev.source_locations):
                ev_id = ev.evidence_ids[idx] if idx < len(ev.evidence_ids) else None
                citations.append(
                    {
                        "vendor_id": matrix.vendor_id,
                        "requirement_id": ev.requirement_id,
                        "requirement_code": ev.code,
                        "evidence_id": ev_id,
                        "doc_version_id": loc.get("doc_version_id"),
                        "page_number": loc.get("page_number"),
                        "char_start": loc.get("char_start"),
                        "char_end": loc.get("char_end"),
                        "quote_text": loc.get("quote_text"),
                        "nli_label": ev.nli_label.value,
                    }
                )
    return _dedupe_citations(citations), _dedupe_strings(limitations)


def _extract_vendor_score_citations_and_limitations(
    report_or_profile: VendorScoreReport | VendorScoreProfile,
) -> tuple[list[dict[str, Any]], list[str]]:
    profiles = (
        report_or_profile.profiles
        if isinstance(report_or_profile, VendorScoreReport)
        else [report_or_profile]
    )
    citations: list[dict[str, Any]] = []
    limitations: list[str] = []

    for profile in profiles:
        limitations.extend(profile.limitations)
        for fact in profile.facts:
            citations.append(
                {
                    "vendor_id": profile.vendor_id,
                    "fact_id": fact.fact_id,
                    "dimension": fact.dimension.value,
                    "verification_status": fact.verification_status.value,
                    "claim": fact.claim,
                    "query_date": fact.query_date,
                    "source_url": fact.source_url,
                    "source_record": _to_jsonable(fact.source_record),
                }
            )
        for dim_assessment in profile.dimensions.values():
            limitations.extend(dim_assessment.limitations)

    return _dedupe_citations(citations), _dedupe_strings(limitations)


def _extract_lead_time_citations_and_limitations(
    report_or_forecast: LeadTimeReport | LeadTimeForecast,
) -> tuple[list[dict[str, Any]], list[str]]:
    forecasts = (
        report_or_forecast.forecasts
        if isinstance(report_or_forecast, LeadTimeReport)
        else [report_or_forecast]
    )
    citations: list[dict[str, Any]] = []
    limitations: list[str] = []

    for forecast in forecasts:
        citations.append(
            {
                "vendor_id": forecast.vendor_id,
                "equipment_category": forecast.equipment_category,
                "prediction_label": forecast.prediction_label.value,
                "source_citation": forecast.source_citation,
                "source_url": forecast.source_url,
            }
        )
        limitations.extend(forecast.limitations)

    return _dedupe_citations(citations), _dedupe_strings(limitations)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def _tool_ingest_tender_package(arguments: Mapping[str, Any]) -> dict[str, Any]:
    from bidguard.pipeline import ingest_tender_package as pipeline_ingest

    store = _open_store(arguments.get("db_path"))
    tender_arg = arguments.get("tender")
    if tender_arg is None:
        raise ValueError("'tender' is required for ingest_tender_package.")

    tender = _coerce_tender(tender_arg, store=store)
    files = list(arguments.get("files") or ())
    vendors = _coerce_vendors(arguments.get("vendors"), tender.tender_id, store=None)
    requirements = _coerce_requirements(
        arguments.get("requirements"), tender.tender_id, store=None
    )
    scope_items = _coerce_scope_items(
        arguments.get("scope_items"), tender.tender_id, store=None
    )

    result = pipeline_ingest(
        tender=tender,
        files=files,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        store=store,
        persist=store is not None,
    )

    documents_summary = [
        {
            "doc_version_id": doc.document.doc_version_id,
            "tender_id": doc.document.tender_id,
            "vendor_id": doc.document.vendor_id,
            "doc_role": doc.document.doc_role,
            "filename": doc.document.filename,
            "sha256": doc.document.sha256,
            "revision_label": doc.document.revision_label,
            "issue_date": doc.document.issue_date,
            "is_superseded": doc.document.is_superseded,
            "page_count": len(doc.pages),
            "table_count": len(doc.tables),
            "chunk_count": len(doc.chunks),
        }
        for doc in result.parsed_documents
    ]

    limitations: list[str] = []
    if result.quality_warnings:
        limitations.extend(result.quality_warnings)
    if store is None:
        limitations.append("No db_path provided; ingestion ran in-memory without SQLite persistence.")

    return {
        "status": "ok",
        "tender": _to_jsonable(result.tender),
        "vendors": _to_jsonable(result.vendors),
        "requirements": _to_jsonable(result.requirements),
        "scope_items": _to_jsonable(result.scope_items),
        "documents": documents_summary,
        "superseded_doc_ids": list(result.superseded_doc_ids),
        "quality_warnings": list(result.quality_warnings),
        "citations": _to_jsonable(result.citations),
        "audit_event_ids": list(result.audit_event_ids),
        "limitations": _dedupe_strings(limitations),
    }


def _tool_level_bids(arguments: Mapping[str, Any]) -> dict[str, Any]:
    store = _open_store(arguments.get("db_path"))
    tender = _coerce_tender(arguments.get("tender"), store=store)
    scope_items = _coerce_scope_items(arguments.get("scope_items"), tender.tender_id, store=store)
    # Codes of the other register keep e.g. REQ-FAT rows out of SC-FAT, as in the pipeline.
    other_codes = [
        x.code
        for x in _coerce_requirements(arguments.get("requirements"), tender.tender_id, store=store)
        if x.code
    ]
    top_k = int(arguments.get("top_k", 5))

    single_vendor_arg = arguments.get("vendor")
    vendors_arg = arguments.get("vendors")
    leveler = BidLeveler()

    if single_vendor_arg is not None and vendors_arg is None:
        vendor = _coerce_vendor(single_vendor_arg, tender.tender_id, store=store)
        docs_by_vendor, doc_limitations = _resolve_documents_by_vendor(
            tender_id=tender.tender_id,
            vendors=[vendor],
            files_by_vendor=arguments.get("files_by_vendor"),
            files=arguments.get("files"),
            store=store,
        )
        _persist_inputs(store, tender, [vendor], docs_by_vendor, scope_items=scope_items)
        result = leveler.level_vendor(
            tender=tender,
            vendor=vendor,
            scope_items=scope_items,
            documents=docs_by_vendor.get(vendor.vendor_id, ()),
            other_codes=other_codes,
            store=store,
            top_k=top_k,
        )
        citations, limitations = _extract_leveling_citations_and_limitations(result)
        payload = _to_jsonable(result)
        payload["citations"] = citations
        payload["limitations"] = _dedupe_strings([*doc_limitations, *limitations])
        return payload

    vendors = _coerce_vendors(vendors_arg, tender.tender_id, store=store)
    docs_by_vendor, doc_limitations = _resolve_documents_by_vendor(
        tender_id=tender.tender_id,
        vendors=vendors,
        files_by_vendor=arguments.get("files_by_vendor"),
        files=arguments.get("files"),
        store=store,
    )
    _persist_inputs(store, tender, vendors, docs_by_vendor, scope_items=scope_items)
    report = leveler.level_tender(
        tender=tender,
        vendors=vendors,
        scope_items=scope_items,
        documents_by_vendor=docs_by_vendor,
        other_codes=other_codes,
        store=store,
        top_k=top_k,
    )
    citations, limitations = _extract_leveling_citations_and_limitations(report)
    payload = _to_jsonable(report)
    payload["citations"] = citations
    payload["limitations"] = _dedupe_strings([*doc_limitations, *limitations])
    return payload


def _tool_check_compliance(arguments: Mapping[str, Any]) -> dict[str, Any]:
    store = _open_store(arguments.get("db_path"))
    tender = _coerce_tender(arguments.get("tender"), store=store)
    requirements = _coerce_requirements(
        arguments.get("requirements"), tender.tender_id, store=store
    )
    # Codes of the other register keep e.g. REQ-FAT rows out of SC-FAT, as in the pipeline.
    other_codes = [
        x.code
        for x in _coerce_scope_items(arguments.get("scope_items"), tender.tender_id, store=store)
        if x.code
    ]
    top_k = int(arguments.get("top_k", 5))

    single_vendor_arg = arguments.get("vendor")
    vendors_arg = arguments.get("vendors")
    guard = SpecGuard()

    if single_vendor_arg is not None and vendors_arg is None:
        vendor = _coerce_vendor(single_vendor_arg, tender.tender_id, store=store)
        docs_by_vendor, doc_limitations = _resolve_documents_by_vendor(
            tender_id=tender.tender_id,
            vendors=[vendor],
            files_by_vendor=arguments.get("files_by_vendor"),
            files=arguments.get("files"),
            store=store,
        )
        _persist_inputs(store, tender, [vendor], docs_by_vendor, requirements=requirements)
        matrix = guard.evaluate_vendor(
            tender=tender,
            vendor=vendor,
            requirements=requirements,
            documents=docs_by_vendor.get(vendor.vendor_id, ()),
            other_codes=other_codes,
            store=store,
            top_k=top_k,
        )
        citations, limitations = _extract_spec_citations_and_limitations(matrix)
        payload = _to_jsonable(matrix)
        payload["citations"] = citations
        payload["limitations"] = _dedupe_strings([*doc_limitations, *limitations])
        return payload

    vendors = _coerce_vendors(vendors_arg, tender.tender_id, store=store)
    docs_by_vendor, doc_limitations = _resolve_documents_by_vendor(
        tender_id=tender.tender_id,
        vendors=vendors,
        files_by_vendor=arguments.get("files_by_vendor"),
        files=arguments.get("files"),
        store=store,
    )
    _persist_inputs(store, tender, vendors, docs_by_vendor, requirements=requirements)
    result = guard.evaluate_tender(
        tender=tender,
        vendors=vendors,
        requirements=requirements,
        documents_by_vendor=docs_by_vendor,
        other_codes=other_codes,
        store=store,
        top_k=top_k,
    )
    citations, limitations = _extract_spec_citations_and_limitations(result)
    payload = _to_jsonable(result)
    payload["citations"] = citations
    payload["limitations"] = _dedupe_strings([*doc_limitations, *limitations])
    return payload


def _tool_score_vendor(arguments: Mapping[str, Any]) -> dict[str, Any]:
    store = _open_store(arguments.get("db_path"))
    tender = _coerce_tender(arguments.get("tender"), store=store)
    agent = VendorScoreAgent(settings=BidGuardSettings(), store=store)

    single_vendor_arg = arguments.get("vendor")
    vendors_arg = arguments.get("vendors")

    if single_vendor_arg is not None and vendors_arg is None:
        vendor = _coerce_vendor(single_vendor_arg, tender.tender_id, store=store)
        docs_by_vendor, doc_limitations = _resolve_documents_by_vendor(
            tender_id=tender.tender_id,
            vendors=[vendor],
            files_by_vendor=arguments.get("files_by_vendor"),
            files=arguments.get("files"),
            store=store,
        )
        _persist_inputs(store, tender, [vendor], docs_by_vendor)
        profile = agent.assess_vendor(
            tender=tender,
            vendor=vendor,
            parsed_docs=docs_by_vendor.get(vendor.vendor_id, ()),
            store=store,
        )
        citations, limitations = _extract_vendor_score_citations_and_limitations(profile)
        payload = _to_jsonable(profile)
        payload["citations"] = citations
        payload["limitations"] = _dedupe_strings([*doc_limitations, *limitations])
        return payload

    vendors = _coerce_vendors(vendors_arg, tender.tender_id, store=store)
    docs_by_vendor, doc_limitations = _resolve_documents_by_vendor(
        tender_id=tender.tender_id,
        vendors=vendors,
        files_by_vendor=arguments.get("files_by_vendor"),
        files=arguments.get("files"),
        store=store,
    )
    _persist_inputs(store, tender, vendors, docs_by_vendor)
    report = agent.assess_tender(
        tender=tender,
        vendors=vendors,
        documents_by_vendor=docs_by_vendor,
        store=store,
    )
    citations, limitations = _extract_vendor_score_citations_and_limitations(report)
    payload = _to_jsonable(report)
    payload["citations"] = citations
    payload["limitations"] = _dedupe_strings([*doc_limitations, *limitations])
    return payload


def _parse_optional_date_arg(raw: Any) -> date | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, date):
        return raw
    return date.fromisoformat(str(raw).strip())


def _resolve_historical_records(
    arguments: Mapping[str, Any],
) -> tuple[list[DeliveryRecord] | None, list[str]]:
    limitations: list[str] = []
    csv_path = arguments.get("historical_csv_path")
    raw_records = arguments.get("historical_records")

    if csv_path:
        loaded, warnings = load_delivery_records_from_csv(csv_path)
        limitations.extend(warnings)
        return loaded, limitations

    if raw_records is not None:
        records = [
            rec if isinstance(rec, DeliveryRecord) else DeliveryRecord.model_validate(dict(rec))
            for rec in raw_records
        ]
        return records, limitations

    return None, limitations


def _coerce_scoring_rule(raw: Any) -> DeliveryScoringRule | None:
    if raw is None:
        return None
    if isinstance(raw, DeliveryScoringRule):
        return raw
    return DeliveryScoringRule.model_validate(dict(raw))


def _coerce_overrides(raw: Any) -> list[HumanOverrideRecord] | None:
    """Accept one override or a list of overrides, as JSON objects or models."""
    if not raw:
        return None
    items = [raw] if isinstance(raw, (Mapping, HumanOverrideRecord)) else list(raw)
    return [
        o if isinstance(o, HumanOverrideRecord) else HumanOverrideRecord.model_validate(dict(o))
        for o in items
    ]


def _tool_predict_lead_time(arguments: Mapping[str, Any]) -> dict[str, Any]:
    equipment_category = arguments.get("equipment_category")
    if not equipment_category:
        raise ValueError("'equipment_category' is required for predict_lead_time.")

    store = _open_store(arguments.get("db_path"))
    historical_records, csv_limitations = _resolve_historical_records(arguments)
    scoring_rule = _coerce_scoring_rule(arguments.get("scoring_rule"))
    reference_po_date = _parse_optional_date_arg(arguments.get("reference_po_date"))
    promised_date = _parse_optional_date_arg(arguments.get("promised_date"))
    target_delivery_date = arguments.get("target_delivery_date")
    quantity = float(arguments.get("quantity", 1.0))
    origin = arguments.get("origin")
    destination = arguments.get("destination")
    partial_shipment_flag = bool(arguments.get("partial_shipment_flag", False))

    oracle = LeadTimeOracle(scoring_rule=scoring_rule)

    tender_arg = arguments.get("tender")
    vendors_arg = arguments.get("vendors")

    if tender_arg is not None and vendors_arg is not None:
        tender = _coerce_tender(tender_arg, store=store)
        vendors = _coerce_vendors(vendors_arg, tender.tender_id, store=store)
        report = oracle.predict_for_tender(
            tender=tender,
            vendors=vendors,
            equipment_category=str(equipment_category),
            historical_records=historical_records,
            reference_po_date=reference_po_date,
            quantity=quantity,
            origin=origin,
            destination=destination,
            partial_shipment_flag=partial_shipment_flag,
            scoring_rule=scoring_rule,
        )
        citations, limitations = _extract_lead_time_citations_and_limitations(report)
        payload = _to_jsonable(report)
        payload["citations"] = citations
        payload["limitations"] = _dedupe_strings([*csv_limitations, *limitations])
        return payload

    tender_id: str | None = None
    if tender_arg is not None:
        tender = _coerce_tender(tender_arg, store=store)
        tender_id = tender.tender_id
        if target_delivery_date is None:
            target_delivery_date = tender.target_delivery_date

    forecast = oracle.predict(
        equipment_category=str(equipment_category),
        historical_records=historical_records,
        tender_id=tender_id,
        vendor_id=arguments.get("vendor_id"),
        vendor_name=arguments.get("vendor_name"),
        reference_po_date=reference_po_date,
        target_delivery_date=target_delivery_date,
        quantity=quantity,
        origin=origin,
        destination=destination,
        partial_shipment_flag=partial_shipment_flag,
        promised_date=promised_date,
        scoring_rule=scoring_rule,
    )
    citations, limitations = _extract_lead_time_citations_and_limitations(forecast)
    payload = _to_jsonable(forecast)
    payload["citations"] = citations
    payload["limitations"] = _dedupe_strings([*csv_limitations, *limitations])
    return payload


def _tool_evaluate_tender_package(arguments: Mapping[str, Any]) -> dict[str, Any]:
    from bidguard.pipeline import evaluate_tender_package as pipeline_evaluate

    store = _open_store(arguments.get("db_path"))
    tender = _coerce_tender(arguments.get("tender"), store=store)
    vendors = _coerce_vendors(arguments.get("vendors"), tender.tender_id, store=store)
    requirements = _coerce_requirements(
        arguments.get("requirements"), tender.tender_id, store=store
    )
    scope_items = _coerce_scope_items(
        arguments.get("scope_items"), tender.tender_id, store=store
    )

    docs_by_vendor, doc_limitations = _resolve_documents_by_vendor(
        tender_id=tender.tender_id,
        vendors=vendors,
        files_by_vendor=arguments.get("files_by_vendor"),
        files=arguments.get("files"),
        store=store,
    )

    parser = DocumentIntakeParser()
    tender_docs = _parse_file_entries(
        arguments.get("tender_documents") or (),
        parser=parser,
        tender_id=tender.tender_id,
        default_role="tender_spec",
    )

    historical_records, csv_limitations = _resolve_historical_records(arguments)
    scoring_rule = _coerce_scoring_rule(arguments.get("delivery_scoring_rule"))

    result = pipeline_evaluate(
        tender=tender,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        documents_by_vendor=docs_by_vendor,
        tender_documents=tender_docs,
        equipment_category=str(arguments.get("equipment_category", "switchgear")),
        historical_records=historical_records,
        delivery_scoring_rule=scoring_rule,
        mcda_weights=arguments.get("mcda_weights"),
        alternative_weightings=arguments.get("alternative_weightings"),
        cost_shift_pct=float(arguments.get("cost_shift_pct", 0.10)),
        human_overrides=_coerce_overrides(arguments.get("human_overrides")),
        store=store,
        top_k=int(arguments.get("top_k", 5)),
    )

    payload = _to_jsonable(result)
    payload["citations"] = _dedupe_citations(payload.get("citations") or [])
    payload["limitations"] = _dedupe_strings(
        [*doc_limitations, *csv_limitations, *(payload.get("limitations") or [])]
    )
    return payload


# ---------------------------------------------------------------------------
# Tool registry & dispatch
# ---------------------------------------------------------------------------

_TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "ingest_tender_package": {
        "name": "ingest_tender_package",
        "description": (
            "Ingest tender and vendor package files with SHA-256 versioning, revision "
            "supersession detection, quality gating, and optional KnowledgeStore persistence."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tender": {"type": ["object", "string"]},
                "files": {"type": "array", "items": {"type": ["object", "string"]}},
                "vendors": {"type": "array", "items": {"type": "object"}},
                "requirements": {"type": "array", "items": {"type": "object"}},
                "scope_items": {"type": "array", "items": {"type": "object"}},
                "db_path": {"type": ["string", "null"]},
            },
            "required": ["tender", "files"],
        },
        "handler": _tool_ingest_tender_package,
    },
    "level_bids": {
        "name": "level_bids",
        "description": (
            "Run BidLeveler across vendor bids to normalize currencies, taxes/freight, "
            "and 9-state commercial scope gaps with exact evidence citations."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tender": {"type": ["object", "string"]},
                "vendor": {"type": ["object", "string"]},
                "vendors": {"type": "array", "items": {"type": "object"}},
                "scope_items": {"type": "array", "items": {"type": "object"}},
                "files_by_vendor": {"type": "object"},
                "files": {"type": "array", "items": {"type": ["object", "string"]}},
                "requirements": {"type": "array", "items": {"type": "object"}},
                "db_path": {"type": ["string", "null"]},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["tender"],
        },
        "handler": _tool_level_bids,
    },
    "check_compliance": {
        "name": "check_compliance",
        "description": (
            "Run SpecGuard against 5-tier technical requirements to produce a grounded "
            "Requirement Decision Matrix and gate verdicts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tender": {"type": ["object", "string"]},
                "vendor": {"type": ["object", "string"]},
                "vendors": {"type": "array", "items": {"type": "object"}},
                "requirements": {"type": "array", "items": {"type": "object"}},
                "files_by_vendor": {"type": "object"},
                "files": {"type": "array", "items": {"type": ["object", "string"]}},
                "scope_items": {"type": "array", "items": {"type": "object"}},
                "db_path": {"type": ["string", "null"]},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["tender"],
        },
        "handler": _tool_check_compliance,
    },
    "score_vendor": {
        "name": "score_vendor",
        "description": (
            "Run VendorScoreAgent across 7 vendor risk dimensions, preserving "
            "NOT_VERIFIED / AMBIGUOUS / VERIFIED statuses and limitations without fabricating data."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tender": {"type": ["object", "string"]},
                "vendor": {"type": ["object", "string"]},
                "vendors": {"type": "array", "items": {"type": "object"}},
                "files_by_vendor": {"type": "object"},
                "files": {"type": "array", "items": {"type": ["object", "string"]}},
                "db_path": {"type": ["string", "null"]},
            },
            "required": ["tender"],
        },
        "handler": _tool_score_vendor,
    },
    "predict_lead_time": {
        "name": "predict_lead_time",
        "description": (
            "Run LeadTimeOracle for P10/P50/P90 delivery lead-time forecasts, preserving "
            "INDUSTRY_PRIOR_ESTIMATE vs CALIBRATED_HISTORICAL_MODEL provenance and keeping "
            "delivery_score=None unless scoring_rule is explicitly configured."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "equipment_category": {"type": "string"},
                "tender": {"type": ["object", "string", "null"]},
                "vendors": {"type": "array", "items": {"type": "object"}},
                "historical_csv_path": {"type": ["string", "null"]},
                "historical_records": {"type": "array", "items": {"type": "object"}},
                "quantity": {"type": "number", "default": 1.0},
                "origin": {"type": ["string", "null"]},
                "destination": {"type": ["string", "null"]},
                "partial_shipment_flag": {"type": "boolean", "default": False},
                "scoring_rule": {"type": ["object", "null"]},
                "reference_po_date": {"type": ["string", "null"]},
                "target_delivery_date": {"type": ["string", "null"]},
                "promised_date": {"type": ["string", "null"]},
                "vendor_id": {"type": ["string", "null"]},
                "vendor_name": {"type": ["string", "null"]},
                "db_path": {"type": ["string", "null"]},
            },
            "required": ["equipment_category"],
        },
        "handler": _tool_predict_lead_time,
    },
    "evaluate_tender_package": {
        "name": "evaluate_tender_package",
        "description": (
            "Run the complete end-to-end BidGuard evaluation pipeline: BidLeveler, "
            "SpecGuard, VendorScoreAgent, LeadTimeOracle, mandatory GateEvaluator, "
            "MCDAScorer, SensitivityAnalyzer, and DecisionAuditBundle."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tender": {"type": ["object", "string"]},
                "vendors": {"type": "array", "items": {"type": "object"}},
                "requirements": {"type": "array", "items": {"type": "object"}},
                "scope_items": {"type": "array", "items": {"type": "object"}},
                "files": {"type": "array", "items": {"type": ["object", "string"]}},
                "files_by_vendor": {"type": "object"},
                "tender_documents": {"type": "array", "items": {"type": ["object", "string"]}},
                "equipment_category": {"type": "string", "default": "switchgear"},
                "historical_csv_path": {"type": ["string", "null"]},
                "historical_records": {"type": "array", "items": {"type": "object"}},
                "delivery_scoring_rule": {"type": ["object", "null"]},
                "mcda_weights": {"type": ["object", "null"]},
                "alternative_weightings": {"type": ["object", "null"]},
                "cost_shift_pct": {"type": "number", "default": 0.10},
                "human_overrides": {
                    "type": ["array", "object", "null"],
                    "items": {"type": "object"},
                },
                "db_path": {"type": ["string", "null"]},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["tender"],
        },
        "handler": _tool_evaluate_tender_package,
    },
}


def get_tool_registry() -> dict[str, dict[str, Any]]:
    """Return a copy of the registered BidGuard MCP tools."""
    return {
        name: {
            "name": spec["name"],
            "description": spec["description"],
            "inputSchema": spec["inputSchema"],
            "handler": spec["handler"],
        }
        for name, spec in _TOOL_DEFINITIONS.items()
    }


def call_tool(name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Invoke one of the registered BidGuard MCP tools synchronously."""
    if name not in _TOOL_DEFINITIONS:
        raise KeyError(f"Unknown BidGuard MCP tool: {name}")
    handler: Callable[[Mapping[str, Any]], dict[str, Any]] = _TOOL_DEFINITIONS[name]["handler"]
    return handler(dict(arguments or {}))


# ---------------------------------------------------------------------------
# Fallback MCP JSON-RPC 2.0 server (stdio + streamable-http)
# ---------------------------------------------------------------------------


class FallbackMCPServer:
    """Spec-compliant MCP JSON-RPC 2.0 server used when fastmcp is not installed."""

    def __init__(self) -> None:
        self.name = SERVER_NAME
        self.version = SERVER_VERSION
        self.tools = get_tool_registry()

    def list_tools_payload(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec["name"],
                "description": spec["description"],
                "inputSchema": spec["inputSchema"],
            }
            for spec in self.tools.values()
        ]

    def handle_jsonrpc(self, message: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        if isinstance(message, list):
            responses = [self._handle_single(item) for item in message]
            filtered = [resp for resp in responses if resp is not None]
            return filtered if filtered else None
        if isinstance(message, Mapping):
            return self._handle_single(message)
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request"},
        }

    def _handle_single(self, req: Mapping[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if req.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        # Notifications have no id (or null id for initialized notification)
        if method.startswith("notifications/") and req_id is None:
            return None

        if method == "initialize":
            client_version = params.get("protocolVersion") or MCP_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.name, "version": self.version},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools_payload()},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or tool_name not in self.tools:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"},
                }
            try:
                result = call_tool(tool_name, arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result)}],
                        "structuredContent": result,
                        "isError": False,
                    },
                }
            except Exception as exc:
                error_payload = {"error": str(exc), "tool": tool_name}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(error_payload)}],
                        "structuredContent": error_payload,
                        "isError": True,
                    },
                }

        if req_id is None:
            return None

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def run_stdio(self) -> None:
        """Serve newline-delimited JSON-RPC 2.0 over stdin/stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                response: Any = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                response = self.handle_jsonrpc(payload)

            if response is not None:
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()


def _register_tools_on_fastmcp(mcp: Any) -> Any:
    """Register the 6 BidGuard tools onto a FastMCP instance."""

    @mcp.tool()
    def ingest_tender_package(
        tender: dict[str, Any] | str,
        files: list[dict[str, Any] | str],
        vendors: list[dict[str, Any]] | None = None,
        requirements: list[dict[str, Any]] | None = None,
        scope_items: list[dict[str, Any]] | None = None,
        db_path: str | None = None,
    ) -> dict[str, Any]:
        return call_tool(
            "ingest_tender_package",
            {
                "tender": tender,
                "files": files,
                "vendors": vendors,
                "requirements": requirements,
                "scope_items": scope_items,
                "db_path": db_path,
            },
        )

    @mcp.tool()
    def level_bids(
        tender: dict[str, Any] | str,
        vendors: list[dict[str, Any]] | None = None,
        vendor: dict[str, Any] | str | None = None,
        scope_items: list[dict[str, Any]] | None = None,
        files_by_vendor: dict[str, list[dict[str, Any] | str]] | None = None,
        files: list[dict[str, Any] | str] | None = None,
        requirements: list[dict[str, Any]] | None = None,
        db_path: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        return call_tool(
            "level_bids",
            {
                "tender": tender,
                "vendors": vendors,
                "vendor": vendor,
                "scope_items": scope_items,
                "files_by_vendor": files_by_vendor,
                "files": files,
                "requirements": requirements,
                "db_path": db_path,
                "top_k": top_k,
            },
        )

    @mcp.tool()
    def check_compliance(
        tender: dict[str, Any] | str,
        vendors: list[dict[str, Any]] | None = None,
        vendor: dict[str, Any] | str | None = None,
        requirements: list[dict[str, Any]] | None = None,
        files_by_vendor: dict[str, list[dict[str, Any] | str]] | None = None,
        files: list[dict[str, Any] | str] | None = None,
        scope_items: list[dict[str, Any]] | None = None,
        db_path: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        return call_tool(
            "check_compliance",
            {
                "tender": tender,
                "vendors": vendors,
                "vendor": vendor,
                "requirements": requirements,
                "files_by_vendor": files_by_vendor,
                "files": files,
                "scope_items": scope_items,
                "db_path": db_path,
                "top_k": top_k,
            },
        )

    @mcp.tool()
    def score_vendor(
        tender: dict[str, Any] | str,
        vendor: dict[str, Any] | str | None = None,
        vendors: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any] | str] | None = None,
        files_by_vendor: dict[str, list[dict[str, Any] | str]] | None = None,
        db_path: str | None = None,
    ) -> dict[str, Any]:
        return call_tool(
            "score_vendor",
            {
                "tender": tender,
                "vendor": vendor,
                "vendors": vendors,
                "files": files,
                "files_by_vendor": files_by_vendor,
                "db_path": db_path,
            },
        )

    @mcp.tool()
    def predict_lead_time(
        equipment_category: str,
        tender: dict[str, Any] | str | None = None,
        vendors: list[dict[str, Any]] | None = None,
        historical_csv_path: str | None = None,
        historical_records: list[dict[str, Any]] | None = None,
        quantity: float = 1.0,
        origin: str | None = None,
        destination: str | None = None,
        partial_shipment_flag: bool = False,
        scoring_rule: dict[str, Any] | None = None,
        reference_po_date: str | None = None,
        target_delivery_date: str | None = None,
        promised_date: str | None = None,
        vendor_id: str | None = None,
        vendor_name: str | None = None,
        db_path: str | None = None,
    ) -> dict[str, Any]:
        return call_tool(
            "predict_lead_time",
            {
                "equipment_category": equipment_category,
                "tender": tender,
                "vendors": vendors,
                "historical_csv_path": historical_csv_path,
                "historical_records": historical_records,
                "quantity": quantity,
                "origin": origin,
                "destination": destination,
                "partial_shipment_flag": partial_shipment_flag,
                "scoring_rule": scoring_rule,
                "reference_po_date": reference_po_date,
                "target_delivery_date": target_delivery_date,
                "promised_date": promised_date,
                "vendor_id": vendor_id,
                "vendor_name": vendor_name,
                "db_path": db_path,
            },
        )

    @mcp.tool()
    def evaluate_tender_package(
        tender: dict[str, Any] | str,
        vendors: list[dict[str, Any]] | None = None,
        requirements: list[dict[str, Any]] | None = None,
        scope_items: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any] | str] | None = None,
        files_by_vendor: dict[str, list[dict[str, Any] | str]] | None = None,
        tender_documents: list[dict[str, Any] | str] | None = None,
        equipment_category: str = "switchgear",
        historical_csv_path: str | None = None,
        historical_records: list[dict[str, Any]] | None = None,
        delivery_scoring_rule: dict[str, Any] | None = None,
        mcda_weights: dict[str, float] | None = None,
        alternative_weightings: dict[str, dict[str, float]] | None = None,
        cost_shift_pct: float = 0.10,
        human_overrides: list[dict[str, Any]] | dict[str, Any] | None = None,
        db_path: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        return call_tool(
            "evaluate_tender_package",
            {
                "tender": tender,
                "vendors": vendors,
                "requirements": requirements,
                "scope_items": scope_items,
                "files": files,
                "files_by_vendor": files_by_vendor,
                "tender_documents": tender_documents,
                "equipment_category": equipment_category,
                "historical_csv_path": historical_csv_path,
                "historical_records": historical_records,
                "delivery_scoring_rule": delivery_scoring_rule,
                "mcda_weights": mcda_weights,
                "alternative_weightings": alternative_weightings,
                "cost_shift_pct": cost_shift_pct,
                "human_overrides": human_overrides,
                "db_path": db_path,
                "top_k": top_k,
            },
        )

    if hasattr(mcp, "custom_route"):
        @mcp.custom_route("/health", methods=["GET"])
        async def health(_request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "status": "ok",
                    "server": SERVER_NAME,
                    "version": SERVER_VERSION,
                    "tools": list(TOOL_NAMES),
                }
            )

    return mcp


def create_mcp_server() -> Any:
    """Create a FastMCP server if fastmcp is installed, otherwise FallbackMCPServer."""
    if FastMCP is not None:  # pragma: no cover
        mcp = FastMCP(SERVER_NAME)
        return _register_tools_on_fastmcp(mcp)
    return FallbackMCPServer()


def create_streamable_http_app() -> Starlette:
    """Create an ASGI application serving MCP Streamable HTTP JSON-RPC 2.0 at /mcp."""
    server = create_mcp_server()
    if FastMCP is not None and not isinstance(server, FallbackMCPServer):  # pragma: no cover
        for attr in ("http_app", "streamable_http_app"):
            factory = getattr(server, attr, None)
            if callable(factory):
                sig = inspect.signature(factory)
                if "transport" in sig.parameters:
                    return factory(transport="streamable-http")
                return factory()

    fallback = server if isinstance(server, FallbackMCPServer) else FallbackMCPServer()

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "server": SERVER_NAME,
                "version": SERVER_VERSION,
                "tools": list(TOOL_NAMES),
            }
        )

    async def mcp_endpoint(request: Request) -> Response:
        if request.method == "DELETE":
            return Response(status_code=204)
        if request.method == "GET":
            return JSONResponse(
                {
                    "server": SERVER_NAME,
                    "version": SERVER_VERSION,
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "tools": fallback.list_tools_payload(),
                }
            )

        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
                status_code=400,
            )

        session_id = request.headers.get("Mcp-Session-Id") or uuid.uuid4().hex
        rpc_response = fallback.handle_jsonrpc(body)
        if rpc_response is None:
            return Response(status_code=202, headers={"Mcp-Session-Id": session_id})

        return JSONResponse(
            rpc_response,
            headers={"Mcp-Session-Id": session_id},
        )

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/mcp", mcp_endpoint, methods=["GET", "POST", "DELETE"]),
        ]
    )


def run_server(
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run the BidGuard MCP server over stdio or streamable-http."""
    if transport not in {"stdio", "streamable-http"}:
        raise ValueError(f"Unsupported transport '{transport}'; expected 'stdio' or 'streamable-http'.")

    server = create_mcp_server()
    if FastMCP is not None and not isinstance(server, FallbackMCPServer):  # pragma: no cover
        if transport == "stdio":
            server.run(transport="stdio")
        else:
            server.run(transport="streamable-http", host=host, port=port)
        return

    if transport == "stdio":
        fallback = server if isinstance(server, FallbackMCPServer) else FallbackMCPServer()
        fallback.run_stdio()
        return

    import uvicorn

    app = create_streamable_http_app()
    uvicorn.run(app, host=host, port=port, log_level="info")


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BidGuard MCP Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol to serve (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind for streamable-http transport (default: 8000).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":  # pragma: no cover
    args = _parse_cli_args()
    run_server(transport=args.transport, host=args.host, port=args.port)
