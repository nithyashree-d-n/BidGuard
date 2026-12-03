"""End-to-end tests for BidGuardPipeline (`src/bidguard/pipeline.py`)."""

from __future__ import annotations

from pathlib import Path

from bidguard.agents.lead_time_oracle import DeliveryScoringRule, PredictionSourceLabel
from bidguard.agents.vendor_score import VerificationStatus
from bidguard.knowledge.models import (
    GateVerdict,
    MaterialityTier,
    Requirement,
    ScopeItem,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore
from bidguard.pipeline import (
    BidGuardPipeline,
    PackageDocumentInput,
    evaluate_tender_package,
    ingest_tender_package,
)


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _sample_tender_entities() -> tuple[Tender, list[Vendor], list[Requirement], list[ScopeItem]]:
    tender = Tender(
        tender_id="T-PIPE-001",
        title="11kV Switchgear Procurement",
        currency="INR",
        target_delivery_date="2026-09-01",
        tax_config={"tax_rate_pct": 18.0},
        rate_card={
            "freight_per_km_ton": 12.0,
            "commissioning_day_rate_inr": 25000.0,
        },
    )
    vendors = [
        Vendor(
            vendor_id="V-ALPHA",
            tender_id="T-PIPE-001",
            name="Alpha Power Systems",
            gstin="27AABCA1234F1Z5",
            base_bid_amount=1_000_000.0,
            currency="INR",
        ),
        Vendor(
            vendor_id="V-BETA",
            tender_id="T-PIPE-001",
            name="Beta Electricals",
            gstin="27AABCB9876F1Z2",
            base_bid_amount=850_000.0,
            currency="INR",
        ),
    ]
    requirements = [
        Requirement(
            requirement_id="REQ-1",
            tender_id="T-PIPE-001",
            code="REQ-IEC",
            title="IEC 62271 Type Test Compliance",
            description="Switchgear shall be type tested per IEC 62271-200 at 31.5 kA.",
            category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
            is_hard_gate=True,
        ),
        Requirement(
            requirement_id="REQ-IP",
            tender_id="T-PIPE-001",
            code="REQ-IP4X",
            title="IP4X Enclosure Protection",
            description="Enclosure ingress protection shall be IP4X.",
            category_tier=MaterialityTier.PERFORMANCE,
            is_hard_gate=False,
        ),
    ]
    scope_items = [
        ScopeItem(
            scope_item_id="SC-1",
            tender_id="T-PIPE-001",
            code="SC-PANEL",
            description="11kV VCB Switchgear Panels",
            unit="LOT",
            estimated_qty=1.0,
            default_rate=1_000_000.0,
        ),
        ScopeItem(
            scope_item_id="SC-2",
            tender_id="T-PIPE-001",
            code="SC-COMM",
            description="Site Testing and Commissioning",
            unit="LOT",
            estimated_qty=1.0,
            default_rate=120_000.0,
        ),
    ]
    return tender, vendors, requirements, scope_items


def test_ingest_tender_package_revisions_quality_and_idempotency(tmp_path: Path) -> None:
    tender, vendors, requirements, scope_items = _sample_tender_entities()

    spec_rev_a = _write_text(
        tmp_path / "tender_spec_revA.txt",
        "Revision: Rev A\nClause 4.1: Switchgear rating shall be 25 kA.\n",
    )
    addendum = _write_text(
        tmp_path / "addendum_1.txt",
        "Addendum No. 1\nSupersedes Clause 4.1: Switchgear rating shall be 31.5 kA per IEC 62271-200.\n",
    )
    alpha_bid = _write_text(
        tmp_path / "alpha_bid.txt",
        "Alpha Power Systems Bid\n"
        "11kV VCB Switchgear Panels: Included.\n"
        "Site Testing and Commissioning: Included.\n"
        "Switchgear is type tested per IEC 62271-200 at 31.5 kA. Enclosure is IP4X.\n",
    )
    empty_quality_doc = _write_text(
        tmp_path / "beta_scan_blank.txt",
        "   ",
    )

    db_path = tmp_path / "bidguard_pipe.db"
    store = KnowledgeStore(db_path)

    files = [
        PackageDocumentInput(path=spec_rev_a, doc_role="tender_spec"),
        PackageDocumentInput(path=addendum, doc_role="tender_addendum"),
        PackageDocumentInput(path=alpha_bid, doc_role="vendor_bid", vendor_id="V-ALPHA"),
        PackageDocumentInput(path=empty_quality_doc, doc_role="vendor_bid", vendor_id="V-BETA"),
    ]

    result_1 = ingest_tender_package(
        tender=tender,
        files=files,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        store=store,
    )
    assert len(result_1.parsed_documents) == 4
    assert any("Clause 4.1" in chunk.text and chunk.is_superseded for doc in result_1.parsed_documents for chunk in doc.chunks)
    assert len(result_1.quality_warnings) >= 1
    assert len(result_1.audit_event_ids) == 1

    # Re-ingesting same package into same store must be idempotent
    result_2 = ingest_tender_package(
        tender=tender,
        files=files,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        store=store,
    )
    assert len(result_2.parsed_documents) == 4
    assert len(store.list_vendors(tender.tender_id)) == 2
    assert len(store.list_documents(tender.tender_id)) == 4


def test_evaluate_tender_package_gates_isolation_and_prior_preservation(tmp_path: Path) -> None:
    tender, vendors, requirements, scope_items = _sample_tender_entities()

    spec_doc = _write_text(
        tmp_path / "tender_spec.txt",
        "Tender Specification: 11kV Switchgear per IEC 62271-200 at 31.5 kA, IP4X enclosure.\n",
    )
    alpha_bid = _write_text(
        tmp_path / "alpha_bid.txt",
        "Alpha Power Systems Technical & Commercial Proposal\n"
        "REQ-IEC: We fully comply with IEC 62271-200 type test at 31.5 kA.\n"
        "REQ-IP4X: Enclosure meets IP4X protection.\n"
        "11kV VCB Switchgear Panels: Included in base price.\n"
        "Site Testing and Commissioning: Included in base price.\n",
    )
    beta_bid = _write_text(
        tmp_path / "beta_bid.txt",
        "Beta Electricals Proposal\n"
        "REQ-IEC: We take exception and do NOT comply with IEC 62271-200 type test.\n"
        "11kV VCB Switchgear Panels: Included.\n"
        "Site Testing and Commissioning: Excluded.\n",
    )

    store = KnowledgeStore(tmp_path / "eval.db")
    ingested = ingest_tender_package(
        tender=tender,
        files=[
            {"path": spec_doc, "doc_role": "tender_spec"},
            {"path": alpha_bid, "doc_role": "vendor_bid", "vendor_id": "V-ALPHA"},
            {"path": beta_bid, "doc_role": "vendor_bid", "vendor_id": "V-BETA"},
        ],
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        store=store,
    )

    docs_by_vendor = {
        "V-ALPHA": [d for d in ingested.parsed_documents if d.document.vendor_id == "V-ALPHA"],
        "V-BETA": [d for d in ingested.parsed_documents if d.document.vendor_id == "V-BETA"],
    }
    tender_docs = [d for d in ingested.parsed_documents if d.document.vendor_id is None]

    eval_result = evaluate_tender_package(
        tender=tender,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        documents_by_vendor=docs_by_vendor,
        tender_documents=tender_docs,
        equipment_category="switchgear",
        historical_records=None,
        delivery_scoring_rule=None,
        store=store,
    )

    # Mandatory gates run before ranking: Beta fails REQ-IEC hard gate and cannot enter ranked_bidders
    ranked_ids = [p.vendor_id for p in eval_result.mcda_ranking.ranked_bidders]
    excluded_ids = [p.vendor_id for p in eval_result.mcda_ranking.excluded_bidders]
    assert "V-ALPHA" in ranked_ids
    assert "V-BETA" not in ranked_ids
    assert "V-BETA" in excluded_ids

    beta_gate = next(
        ev for ev in eval_result.gate_summary.evaluations if ev.vendor_id == "V-BETA"
    )
    assert beta_gate.effective_verdict == GateVerdict.FAIL_GATES
    assert beta_gate.eligible_for_ranking is False

    # Task 8 prior-based delivery estimates preserved and delivery_score stays unset without explicit rule
    assert len(eval_result.lead_times.forecasts) == 2
    for forecast in eval_result.lead_times.forecasts:
        assert forecast.prediction_label == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE
        assert forecast.delivery_score is None

    # VendorScore preserves NOT_VERIFIED when external APIs are unavailable (no invented facts)
    for profile in eval_result.vendor_scores.profiles:
        assert profile.not_verified_dimensions_count > 0
        assert any(
            dim.status == VerificationStatus.NOT_VERIFIED
            for dim in profile.dimensions.values()
        )
        assert len(profile.limitations) > 0

    # Citations and AuditBundle are populated
    assert len(eval_result.citations) > 0
    assert all(c.doc_version_id and c.quote_text for c in eval_result.citations)
    assert eval_result.audit_bundle.tender_id == "T-PIPE-001"
    assert len(eval_result.audit_bundle.audit_event_ids) >= 1

    # Explicit delivery_scoring_rule populates delivery_score
    pipeline = BidGuardPipeline(store=store)
    eval_with_rule = pipeline.evaluate_tender_package(
        tender=tender,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        documents_by_vendor=docs_by_vendor,
        tender_documents=tender_docs,
        equipment_category="switchgear",
        historical_records=None,
        delivery_scoring_rule=DeliveryScoringRule(
            max_acceptable_lead_time_days=180.0,
            require_calibrated=False,
        ),
        store=store,
    )
    assert all(f.delivery_score is not None for f in eval_with_rule.lead_times.forecasts)
