"""Verification tests for BidGuard Layer 1 (core) and Layer 2 (knowledge)."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from bidguard.core import (
    BidGuardError,
    BidGuardSettings,
    DocumentIntakeError,
    GateFailureError,
    NormalizationError,
    VerificationError,
    normalized_text_hash,
    sha256_bytes,
    sha256_file,
)
from bidguard.knowledge import (
    AdjustmentKind,
    AuditEvent,
    CostAdjustment,
    DocPage,
    DocumentRecord,
    Evidence,
    GateDecision,
    GateVerdict,
    KnowledgeStore,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeItem,
    ScopeState,
    Tender,
    Vendor,
    VendorResponse,
)


def test_core_exceptions_hierarchy() -> None:
    for exc_cls in (
        DocumentIntakeError,
        VerificationError,
        GateFailureError,
        NormalizationError,
    ):
        assert issubclass(exc_cls, BidGuardError)
        assert issubclass(exc_cls, Exception)


def test_bidguard_settings_defaults_and_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    for var in (
        "BIDGUARD_DB_PATH",
        "GOOGLE_API_KEY",
        "BIDGUARD_GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "BIDGUARD_OPENAI_API_KEY",
        "DATA_GOV_IN_API_KEY",
        "BIDGUARD_DATA_GOV_IN_API_KEY",
        "NEWS_API_KEY",
        "BIDGUARD_NEWS_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = BidGuardSettings()
    assert settings.db_path == Path("bidguard.db")
    assert settings.default_currency == "INR"
    assert settings.tax_rate_pct == pytest.approx(18.0)
    assert settings.freight_rate_per_km_ton == pytest.approx(12.0)
    assert settings.commissioning_day_rate_inr == pytest.approx(25000.0)
    assert settings.usd_to_inr_rate == pytest.approx(84.0)
    assert settings.mcda_weights == {
        "cost": 0.35,
        "technical": 0.30,
        "delivery": 0.15,
        "vendor": 0.15,
        "warranty": 0.05,
    }
    assert pytest.approx(sum(settings.mcda_weights.values())) == 1.0

    override_db = tmp_path / "custom.db"
    monkeypatch.setenv("BIDGUARD_DB_PATH", str(override_db))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("DATA_GOV_IN_API_KEY", "test-datagov-key")
    monkeypatch.setenv("NEWS_API_KEY", "test-news-key")

    overridden = BidGuardSettings()
    assert overridden.db_path == override_db
    assert overridden.google_api_key == "test-google-key"
    assert overridden.openai_api_key == "test-openai-key"
    assert overridden.data_gov_in_api_key == "test-datagov-key"
    assert overridden.news_api_key == "test-news-key"


def test_hashing_utilities(tmp_path: Path) -> None:
    payload = b"BidGuard tender specification v1.0"
    expected_digest = hashlib.sha256(payload).hexdigest()
    assert sha256_bytes(payload) == expected_digest

    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(payload)
    assert sha256_file(sample_file) == expected_digest

    h1 = normalized_text_hash("  Standard   Terms & Conditions: Net 30 Days! ")
    h2 = normalized_text_hash("standard terms conditions net 30 days")
    h3 = normalized_text_hash("Different clause text")
    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64


def test_ontology_enums() -> None:
    assert [s.value for s in ScopeState] == [
        "INCLUDED",
        "CONDITIONAL",
        "EXCLUDED",
        "NOT_ADDRESSED",
        "ALLOWANCE",
        "ALTERNATE",
        "OWNER_RESPONSIBILITY",
        "UNPRICED",
        "CONFLICTING",
    ]
    assert len(ScopeState) == 9

    assert [t.value for t in MaterialityTier] == [
        "CRITICAL_SAFETY_STATUTORY",
        "STRUCTURAL_ESSENTIAL",
        "PERFORMANCE",
        "DOCUMENTATION",
        "COSMETIC_PREFERENCE",
    ]
    assert len(MaterialityTier) == 5

    assert [lbl.value for lbl in NLILabel] == [
        "SUPPORTED",
        "CONTRADICTED",
        "NOT_ESTABLISHED",
    ]
    assert len(NLILabel) == 3

    assert [v.value for v in GateVerdict] == [
        "PASS_GATES",
        "CONDITIONAL",
        "FAIL_GATES",
    ]
    assert [k.value for k in AdjustmentKind] == [
        "KNOWN_SCOPE_ADJUSTMENT",
        "UNCERTAIN_RISK_EXPOSURE",
        "TAX_FREIGHT",
    ]


def test_foreign_key_enforcement_raises_integrity_error(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "fk_test.db")
    store.init_schema()

    with pytest.raises(sqlite3.IntegrityError):
        store.add_vendor(
            Vendor(
                vendor_id="v-bad",
                tender_id="non-existent-tender",
                name="Ghost Vendor",
            )
        )

    with pytest.raises(sqlite3.IntegrityError):
        store.add_doc_page(
            DocPage(
                page_id="p-bad",
                doc_version_id="non-existent-doc",
                page_number=1,
            )
        )


def test_knowledge_store_full_crud_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "bidguard_test.db"
    store = KnowledgeStore(db_path)
    store.init_schema()

    # 1. Tender
    tender = Tender(
        tender_id="t-001",
        title="220kV Substation Transformer Package",
        currency="INR",
        target_delivery_date="2026-09-30",
        tax_config={"gst_pct": 18.0},
        rate_card={"commissioning_day_rate": 25000.0},
    )
    store.create_tender(tender)
    fetched_tender = store.get_tender("t-001")
    assert fetched_tender == tender
    assert store.list_tenders() == [tender]

    # 2. Vendor
    vendor = Vendor(
        vendor_id="v-001",
        tender_id="t-001",
        name="Apex Power Systems Pvt Ltd",
        gstin="27AABCA1234F1Z5",
        cin="U31100MH2010PTC200001",
        base_bid_amount=12500000.0,
        currency="INR",
        status="ACTIVE",
    )
    store.add_vendor(vendor)
    assert store.get_vendor("v-001") == vendor
    assert store.list_vendors("t-001") == [vendor]

    # 3. DocumentRecord
    doc_v1 = DocumentRecord(
        doc_version_id="d-001-v1",
        tender_id="t-001",
        vendor_id="v-001",
        doc_role="VENDOR_BID",
        filename="apex_bid_r0.pdf",
        sha256=sha256_bytes(b"apex bid r0"),
        parser_version="1.0",
        ocr_engine=None,
        revision_label="R0",
        issue_date="2026-06-01",
        is_superseded=False,
    )
    store.add_document(doc_v1)
    assert store.get_document("d-001-v1") == doc_v1
    assert store.list_documents("t-001", vendor_id="v-001") == [doc_v1]

    store.mark_document_superseded("d-001-v1", is_superseded=True)
    assert store.get_document("d-001-v1").is_superseded is True
    assert store.list_documents("t-001", include_superseded=False) == []

    # 4. DocPage
    page = DocPage(
        page_id="p-001",
        doc_version_id="d-001-v1",
        page_number=1,
        text_content="1. Transformer rating 50 MVA, 220/33 kV.",
        quality_score=0.98,
        quality_flags=["CLEAN_TEXT"],
        visual_review_required=False,
        char_count=39,
    )
    store.add_doc_page(page)
    assert store.list_doc_pages("d-001-v1") == [page]

    # 5. Requirement
    req = Requirement(
        requirement_id="req-001",
        tender_id="t-001",
        code="TECH-01",
        title="Transformer MVA Rating",
        description="Minimum continuous rating 50 MVA",
        category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
        is_hard_gate=True,
        numeric_target=50.0,
        numeric_unit="MVA",
        min_val=50.0,
        max_val=None,
    )
    store.add_requirement(req)
    assert store.list_requirements("t-001") == [req]

    # 6. ScopeItem
    scope_item = ScopeItem(
        scope_item_id="si-001",
        tender_id="t-001",
        code="BOQ-1.1",
        description="Supply, Erection, Testing & Commissioning of 50 MVA Transformer",
        unit="NOS",
        estimated_qty=2.0,
        default_rate=6000000.0,
    )
    store.add_scope_item(scope_item)
    assert store.list_scope_items("t-001") == [scope_item]

    # 7. Evidence
    quote = "We offer 50 MVA, 220/33 kV transformer excluding oil filtration."
    ev = Evidence(
        evidence_id="ev-001",
        doc_version_id="d-001-v1",
        vendor_id="v-001",
        page_number=1,
        char_start=0,
        char_end=len(quote),
        bbox=[72.0, 120.5, 510.0, 142.0],
        quote_text=quote,
        normalized_text_hash=normalized_text_hash(quote),
        nli_label=NLILabel.SUPPORTED,
        confidence=0.95,
        deduplicated_from=None,
    )
    store.add_evidence(ev)
    assert store.get_evidence("ev-001") == ev
    assert store.list_evidence(doc_version_id="d-001-v1", vendor_id="v-001") == [ev]

    # 8. VendorResponse
    resp = VendorResponse(
        response_id="vr-001",
        tender_id="t-001",
        vendor_id="v-001",
        scope_item_id="si-001",
        requirement_id="req-001",
        scope_state=ScopeState.CONDITIONAL,
        condition_text="Excludes site oil filtration",
        alternate_spec=None,
        evidence_id="ev-001",
        escalated=True,
        notes="Requires cost add-back for oil filtration",
    )
    store.add_vendor_response(resp)
    assert store.list_vendor_responses("t-001", vendor_id="v-001") == [resp]

    # 9. CostAdjustment
    adj = CostAdjustment(
        adjustment_id="adj-001",
        tender_id="t-001",
        vendor_id="v-001",
        scope_item_id="si-001",
        adjustment_kind=AdjustmentKind.KNOWN_SCOPE_ADJUSTMENT,
        amount_min=150000.0,
        amount_expected=200000.0,
        amount_max=250000.0,
        currency="INR",
        assumption_text="Estimated oil filtration & commissioning crew for 8 days",
    )
    store.add_cost_adjustment(adj)
    assert store.list_cost_adjustments("t-001", vendor_id="v-001") == [adj]

    # 10. GateDecision
    gate = GateDecision(
        gate_id="gate-001",
        tender_id="t-001",
        vendor_id="v-001",
        requirement_id="req-001",
        verdict=GateVerdict.CONDITIONAL,
        rule_triggered="CRITICAL_TECH_WITH_COMMERCIAL_EXCLUSION",
        evidence_id="ev-001",
        human_override=False,
        override_reason=None,
    )
    store.add_gate_decision(gate)
    assert store.list_gate_decisions("t-001", vendor_id="v-001") == [gate]

    # 11. AuditEvent
    event = AuditEvent(
        audit_event_id="aud-001",
        tender_id="t-001",
        event_type="GATE_EVALUATED",
        actor="bidguard-engine",
        payload={"vendor_id": "v-001", "verdict": "CONDITIONAL"},
    )
    store.log_audit_event(event)
    assert store.list_audit_events("t-001") == [event]
