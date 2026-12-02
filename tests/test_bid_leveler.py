"""Comprehensive unit tests for BidLeveler and Transparent Cost Normalization (Task 4)."""

from __future__ import annotations

import pytest

from bidguard.agents import BidLeveler
from bidguard.core.exceptions import VerificationError
from bidguard.core.hashing import sha256_bytes
from bidguard.intake.parser import ParsedChunk, ParsedDocument
from bidguard.intake.quality_gate import PageQualityReport
from bidguard.intake.revision import RevisionInfo
from bidguard.intake.table_binder import bind_table
from bidguard.knowledge.models import (
    AdjustmentKind,
    DocPage,
    DocumentRecord,
    ScopeItem,
    ScopeState,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore


def _make_parsed_doc(
    *,
    tender_id: str,
    vendor_id: str,
    doc_version_id: str,
    text_chunks: list[tuple[int, str]],
    tables_raw: list[tuple[int, list[list[str | None]]]] | None = None,
) -> ParsedDocument:
    doc = DocumentRecord(
        doc_version_id=doc_version_id,
        tender_id=tender_id,
        vendor_id=vendor_id,
        doc_role="VENDOR_BID",
        filename=f"{vendor_id}_bid.txt",
        sha256=sha256_bytes(f"{doc_version_id}:{vendor_id}".encode("utf-8")),
    )
    pages: dict[int, DocPage] = {}
    quality_reports: dict[int, PageQualityReport] = {}
    chunks: list[ParsedChunk] = []

    for idx, (page_no, text) in enumerate(text_chunks):
        if page_no not in pages:
            pages[page_no] = DocPage(
                page_id=f"{doc_version_id}_p{page_no}",
                doc_version_id=doc_version_id,
                page_number=page_no,
                text_content=text,
                char_count=len(text),
            )
            quality_reports[page_no] = PageQualityReport(
                page_number=page_no,
                char_count=len(text),
                text_density=1.0,
                garbled_ratio=0.0,
                quality_score=1.0,
                flags=[],
                visual_review_required=False,
            )
        chunks.append(
            ParsedChunk(
                chunk_id=f"{doc_version_id}_c{idx}",
                doc_version_id=doc_version_id,
                page_number=page_no,
                char_start=0,
                char_end=len(text),
                text=text,
                chunk_type="text",
            )
        )

    bound_tables = []
    for tbl_idx, (page_no, rows) in enumerate(tables_raw or []):
        bt = bind_table(rows, page_number=page_no, table_index=tbl_idx)
        bound_tables.append(bt)
        if page_no not in pages:
            pages[page_no] = DocPage(
                page_id=f"{doc_version_id}_p{page_no}",
                doc_version_id=doc_version_id,
                page_number=page_no,
                text_content=" | ".join(bt.headers),
                char_count=len(" | ".join(bt.headers)),
            )
            quality_reports[page_no] = PageQualityReport(
                page_number=page_no,
                char_count=len(" | ".join(bt.headers)),
                text_density=1.0,
                garbled_ratio=0.0,
                quality_score=1.0,
                flags=[],
                visual_review_required=False,
            )

    return ParsedDocument(
        document=doc,
        revision=RevisionInfo(),
        pages=list(pages.values()),
        quality_reports=list(quality_reports.values()),
        tables=bound_tables,
        chunks=chunks,
        parser_version="1.0-test",
    )


def test_bid_leveler_covers_all_nine_scope_states_with_evidence() -> None:
    tender = Tender(
        tender_id="T-9STATES",
        title="11kV Switchgear Package",
        currency="INR",
        rate_card={
            "scope_item_rates": {
                "SC-03": 50000.0,
                "SC-04": 30000.0,
                "SC-07": 40000.0,
                "SC-08": 25000.0,
            },
            "risk_exposure": {
                "SC-02": {"min": 10000.0, "expected": 20000.0, "max": 35000.0},
                "SC-05": {"min": 5000.0, "expected": 15000.0, "max": 25000.0},
                "SC-06": {"min": 0.0, "expected": 12000.0, "max": 24000.0},
                "SC-09": {"min": 10000.0, "expected": 30000.0, "max": 60000.0},
            },
        },
    )
    vendor = Vendor(
        vendor_id="V-ALPHA",
        tender_id="T-9STATES",
        name="Alpha Switchgear",
        base_bid_amount=1000000.0,
        currency="INR",
    )
    scope_items = [
        ScopeItem(scope_item_id="si_1", tender_id="T-9STATES", code="SC-01", description="11kV VCB Panel"),
        ScopeItem(scope_item_id="si_2", tender_id="T-9STATES", code="SC-02", description="Relay Protection"),
        ScopeItem(scope_item_id="si_3", tender_id="T-9STATES", code="SC-03", description="Spares Kit"),
        ScopeItem(scope_item_id="si_4", tender_id="T-9STATES", code="SC-04", description="Civil Foundation"),
        ScopeItem(scope_item_id="si_5", tender_id="T-9STATES", code="SC-05", description="Site Cabling"),
        ScopeItem(scope_item_id="si_6", tender_id="T-9STATES", code="SC-06", description="Instrument Transformer"),
        ScopeItem(scope_item_id="si_7", tender_id="T-9STATES", code="SC-07", description="Auxiliary Power Supply"),
        ScopeItem(scope_item_id="si_8", tender_id="T-9STATES", code="SC-08", description="Factory Acceptance Test"),
        ScopeItem(scope_item_id="si_9", tender_id="T-9STATES", code="SC-09", description="SCADA Interface"),
    ]

    doc = _make_parsed_doc(
        tender_id="T-9STATES",
        vendor_id="V-ALPHA",
        doc_version_id="doc_alpha_1",
        text_chunks=[
            (1, "SC-01 11kV VCB Panel is included and complies with tender specs."),
            (1, "SC-02 Relay Protection is included subject to client approving relay make."),
            (2, "SC-03 Spares Kit is excluded from our scope of supply."),
            # SC-04 Civil Foundation intentionally omitted -> NOT_ADDRESSED
            (2, "SC-05 Site Cabling is covered under a provisional sum allowance."),
            (3, "SC-06 Instrument Transformer offered with alternate equivalent resin-cast CT."),
            (3, "SC-07 Auxiliary Power Supply shall be supplied by the owner."),
            (4, "SC-09 SCADA Interface is included in our base offer."),
            (5, "Footnote: SC-09 SCADA Interface is not included in base price."),
        ],
        tables_raw=[
            (
                4,
                [
                    ["Code", "Description", "Price (INR)", "Status"],
                    ["SC-08", "Factory Acceptance Test", "TBA", "Unpriced"],
                ],
            )
        ],
    )

    leveler = BidLeveler()
    report = leveler.level_tender(
        tender=tender,
        vendors=[vendor],
        scope_items=scope_items,
        documents_by_vendor={"V-ALPHA": [doc]},
    )

    assert report.bidders_evaluated == 1
    res = report.results[0]
    states_by_code = {m.code: m for m in res.scope_mappings}

    assert states_by_code["SC-01"].scope_state == ScopeState.INCLUDED
    assert states_by_code["SC-02"].scope_state == ScopeState.CONDITIONAL
    assert states_by_code["SC-03"].scope_state == ScopeState.EXCLUDED
    assert states_by_code["SC-04"].scope_state == ScopeState.NOT_ADDRESSED
    assert states_by_code["SC-05"].scope_state == ScopeState.ALLOWANCE
    assert states_by_code["SC-06"].scope_state == ScopeState.ALTERNATE
    assert states_by_code["SC-07"].scope_state == ScopeState.OWNER_RESPONSIBILITY
    assert states_by_code["SC-08"].scope_state == ScopeState.UNPRICED
    assert states_by_code["SC-09"].scope_state == ScopeState.CONFLICTING

    # Provenance check: addressed/table/conflicting items have evidence_id + source_location
    for code in ("SC-01", "SC-02", "SC-03", "SC-05", "SC-06", "SC-07", "SC-08", "SC-09"):
        mapping = states_by_code[code]
        assert mapping.evidence_id is not None
        assert mapping.source_location is not None
        assert mapping.source_location["doc_version_id"] == "doc_alpha_1"
        assert mapping.source_location["page_number"] >= 1

    assert states_by_code["SC-04"].evidence_id is None
    assert states_by_code["SC-09"].escalated is True
    assert states_by_code["SC-06"].escalated is True

    # Known adjustments: SC-03 (50k) + SC-04 (30k) + SC-07 (40k) + SC-08 (25k) = 145,000
    assert res.known_scope_adjustments == pytest.approx(145000.0)
    # Uncertain exposure: SC-02 + SC-05 + SC-06 + SC-09
    assert res.uncertain_risk_min == pytest.approx(25000.0)
    assert res.uncertain_risk_expected == pytest.approx(77000.0)
    assert res.uncertain_risk_max == pytest.approx(144000.0)
    assert res.evaluated_cost_min == pytest.approx(1000000.0 + 145000.0 + 25000.0)
    assert res.evaluated_cost_expected == pytest.approx(1000000.0 + 145000.0 + 77000.0)
    assert res.evaluated_cost_max == pytest.approx(1000000.0 + 145000.0 + 144000.0)


def test_inr_usd_conversion_and_explicit_rate_card_rules() -> None:
    tender = Tender(
        tender_id="T-FX",
        title="Switchgear Export/Import",
        currency="INR",
        tax_config={"gst_pct": 18.0, "tax_inclusive": False},
        rate_card={
            "usd_to_inr_rate": 85.0,
            "delivery_term": "DDP",
            "freight_rate_per_km_ton": 10.0,
            "distance_km": 500.0,
            "weight_tons": 4.0,
            "commissioning_days": 5,
            "commissioning_day_rate_inr": 20000.0,
            "factory_testing_fee": 35000.0,
        },
    )
    vendor_usd = Vendor(
        vendor_id="V-USD",
        tender_id="T-FX",
        name="Global Electric LLC",
        base_bid_amount=10000.0,
        currency="USD",
    )
    vendor_inr = Vendor(
        vendor_id="V-INR",
        tender_id="T-FX",
        name="Desi Power Ltd",
        base_bid_amount=900000.0,
        currency="INR",
    )
    scope_items = [
        ScopeItem(
            scope_item_id="si_panel",
            tender_id="T-FX",
            code="SC-01",
            description="11kV Switchgear Panel",
        )
    ]

    doc_usd = _make_parsed_doc(
        tender_id="T-FX",
        vendor_id="V-USD",
        doc_version_id="doc_usd_1",
        text_chunks=[
            (1, "SC-01 11kV Switchgear Panel is included. Delivery term is EXW factory."),
        ],
    )
    doc_inr = _make_parsed_doc(
        tender_id="T-FX",
        vendor_id="V-INR",
        doc_version_id="doc_inr_1",
        text_chunks=[
            (1, "SC-01 11kV Switchgear Panel is included. Delivery term is DDP site."),
        ],
    )

    leveler = BidLeveler()
    report = leveler.level_tender(
        tender=tender,
        vendors=[vendor_usd, vendor_inr],
        scope_items=scope_items,
        documents_by_vendor={"V-USD": [doc_usd], "V-INR": [doc_inr]},
    )

    assert report.bidders_evaluated == 2
    res_usd = report.results[0]
    res_inr = report.results[1]

    # Preserved quoted base bid + currency
    assert res_usd.base_bid_amount == pytest.approx(10000.0)
    assert res_usd.base_currency == "USD"
    assert res_usd.normalized_currency == "INR"
    assert res_usd.fx_rate_applied == pytest.approx(85.0)
    assert res_usd.base_bid_normalized == pytest.approx(850000.0)

    # Tax (18% of 850,000 = 153,000) + Freight (10 * 500 * 4 = 20,000) = 173,000
    assert res_usd.tax_freight_adjustments == pytest.approx(173000.0)
    # Commissioning (5 * 20,000 = 100,000) + FAT (35,000) = 135,000
    assert res_usd.known_scope_adjustments == pytest.approx(135000.0)
    assert res_usd.evaluated_cost_expected == pytest.approx(850000.0 + 173000.0 + 135000.0)
    assert res_usd.reliable_total is True

    # INR bidder has DDP delivery, so no freight penalty; only 18% GST (162,000) + comm + FAT
    assert res_inr.tax_freight_adjustments == pytest.approx(162000.0)
    assert res_inr.known_scope_adjustments == pytest.approx(135000.0)
    assert res_inr.evaluated_cost_expected == pytest.approx(900000.0 + 162000.0 + 135000.0)
    assert res_inr.reliable_total is True

    # Every adjustment carries explicit assumption_text
    for adj in res_usd.adjustments:
        assert adj.assumption_text.strip() != ""
        assert adj.currency == "INR"


def test_missing_config_never_guesses_and_flags_unreliable_total() -> None:
    # Empty tax_config and rate_card: must NOT fall back to BidGuardSettings defaults
    tender = Tender(
        tender_id="T-MISSING",
        title="Unconfigured Tender",
        currency="INR",
        tax_config={},
        rate_card={"delivery_term": "DDP"},
    )
    vendor = Vendor(
        vendor_id="V-FOREIGN",
        tender_id="T-MISSING",
        name="Unconfigured Bidder",
        base_bid_amount=5000.0,
        currency="USD",
    )
    scope_items = [
        ScopeItem(
            scope_item_id="si_missing_rate",
            tender_id="T-MISSING",
            code="SC-10",
            description="Earthing System",
            default_rate=0.0,
        )
    ]
    doc = _make_parsed_doc(
        tender_id="T-MISSING",
        vendor_id="V-FOREIGN",
        doc_version_id="doc_f1",
        text_chunks=[
            (1, "SC-10 Earthing System is excluded. Delivery is EXW; taxes extra as applicable."),
        ],
    )

    leveler = BidLeveler()
    res = leveler.level_vendor(
        tender=tender,
        vendor=vendor,
        scope_items=scope_items,
        documents=[doc],
    )

    assert res.reliable_total is False
    assert res.fx_rate_applied is None
    assert res.base_bid_normalized is None
    assert res.evaluated_cost_expected is None
    assert res.known_scope_adjustments == 0.0
    assert res.tax_freight_adjustments == 0.0
    assert any("FX rate" in f for f in res.review_flags)
    assert any("SC-10" in f for f in res.review_flags)
    assert any("gst_pct" in f or "tax_rate_pct" in f for f in res.review_flags)
    assert any("freight" in f.lower() for f in res.review_flags)


def test_bidder_isolation_and_knowledge_store_persistence() -> None:
    store = KnowledgeStore(":memory:")
    store.init_schema()

    tender = Tender(
        tender_id="T-STORE",
        title="Persisted Tender",
        currency="INR",
        tax_config={"gst_pct": 18.0},
        rate_card={},
    )
    store.create_tender(tender)

    vendor = Vendor(
        vendor_id="V-ONE",
        tender_id="T-STORE",
        name="Vendor One",
        base_bid_amount=500000.0,
        currency="INR",
    )
    store.add_vendor(vendor)

    scope_item = ScopeItem(
        scope_item_id="si_store_1",
        tender_id="T-STORE",
        code="SC-01",
        description="11kV Switchgear",
        default_rate=25000.0,
    )
    store.add_scope_item(scope_item)

    doc = _make_parsed_doc(
        tender_id="T-STORE",
        vendor_id="V-ONE",
        doc_version_id="doc_vone_1",
        text_chunks=[
            (1, "SC-01 11kV Switchgear is excluded from our bid."),
        ],
    )
    store.add_document(doc.document)

    leveler = BidLeveler()
    res = leveler.level_vendor(
        tender=tender,
        vendor=vendor,
        scope_items=[scope_item],
        documents=[doc],
        store=store,
    )

    assert len(store.list_evidence(vendor_id="V-ONE")) == len(res.evidence_items)
    persisted_resps = store.list_vendor_responses("T-STORE", vendor_id="V-ONE")
    assert len(persisted_resps) == 1
    assert persisted_resps[0].scope_item_id == "si_store_1"
    assert persisted_resps[0].requirement_id is None
    assert persisted_resps[0].scope_state == ScopeState.EXCLUDED

    persisted_adjs = store.list_cost_adjustments("T-STORE", vendor_id="V-ONE")
    assert len(persisted_adjs) == 2
    kinds = {a.adjustment_kind for a in persisted_adjs}
    assert kinds == {AdjustmentKind.KNOWN_SCOPE_ADJUSTMENT, AdjustmentKind.TAX_FREIGHT}

    # Bidder isolation: passing a document belonging to another vendor raises VerificationError
    foreign_doc = _make_parsed_doc(
        tender_id="T-STORE",
        vendor_id="V-OTHER",
        doc_version_id="doc_other_1",
        text_chunks=[(1, "SC-01 11kV Switchgear is included.")],
    )
    with pytest.raises(VerificationError, match="Bidder isolation"):
        leveler.level_vendor(
            tender=tender,
            vendor=vendor,
            scope_items=[scope_item],
            documents=[foreign_doc],
        )

    store.close()
