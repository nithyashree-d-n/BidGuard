"""Adversarial benchmark suite covering all 12 mandatory BidGuard edge cases.

Mandatory cases:
1. Negation ("does not comply", "shall not be included", etc.)
2. Exceptions ("comply with exception...", carve-outs)
3. Conditional statements ("subject to...", "if...", "provided that...")
4. Responsibility transfer ("by buyer", "excluded from vendor scope", "owner to supply")
5. Silence (missing requirement response -> NOT_ESTABLISHED / NOT_ADDRESSED)
6. Alternates (alternative technical/commercial proposal flagged, not base compliance)
7. Conflicts (contradictory statements across sections or clauses)
8. Table context (table cell values bound to row/column headers via table_binder / parser)
9. Revisions (superseded document vs. Addendum/latest revision via revision.py / ingest_tender_package)
10. Deduplication (duplicate clauses/evidence not double-counted in cost or scoring)
11. Ambiguous pricing (missing unit/currency, "as applicable", range/unclear pricing -> review flags)
12. Unverified public data (VendorScoreAgent / VendorRegistryConnector returning NOT_VERIFIED)
"""

from __future__ import annotations

from pathlib import Path

from bidguard.agents.bid_leveler import BidLeveler
from bidguard.agents.spec_guard import SpecGuard
from bidguard.agents.vendor_score import (
    DataGovInConnector,
    NewsApiConnector,
    VendorDimension,
    VendorScoreAgent,
    VerificationStatus,
)
from bidguard.core.config import BidGuardSettings
from bidguard.intake.parser import DocumentIntakeParser, ParsedDocument
from bidguard.intake.revision import detect_revision_metadata
from bidguard.intake.table_binder import bind_table, extract_text_tables
from bidguard.knowledge.models import (
    AdjustmentKind,
    GateVerdict,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeItem,
    ScopeState,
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
from bidguard.verification.nli import NLIClassifier
from bidguard.verification.retriever import HybridRetriever, RetrievedPassage
from bidguard.verification.verifier import EvidenceVerifier


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _make_tender(
    tender_id: str = "T-ADV-001",
    currency: str = "INR",
    tax_config: dict | None = None,
    rate_card: dict | None = None,
) -> Tender:
    return Tender(
        tender_id=tender_id,
        title="11kV Metal-Clad Switchgear Adversarial Benchmark",
        currency=currency,
        target_delivery_date="2026-10-01",
        tax_config=tax_config or {"tax_rate_pct": 18.0, "tax_inclusive": True},
        rate_card=rate_card or {},
    )


def _make_vendor(
    vendor_id: str = "V-ADV",
    tender_id: str = "T-ADV-001",
    name: str = "Adversarial Bidder Pvt Ltd",
    base_bid_amount: float = 1_000_000.0,
    currency: str = "INR",
) -> Vendor:
    return Vendor(
        vendor_id=vendor_id,
        tender_id=tender_id,
        name=name,
        base_bid_amount=base_bid_amount,
        currency=currency,
    )


def _make_req(
    req_id: str = "REQ-1",
    code: str = "REQ-IEC",
    title: str = "IEC 62271-200 Type Test",
    description: str = "11kV switchgear shall comply with IEC 62271-200 internal arc test.",
    tier: MaterialityTier = MaterialityTier.CRITICAL_SAFETY_STATUTORY,
    is_hard_gate: bool = True,
    tender_id: str = "T-ADV-001",
    numeric_target: float | None = None,
    numeric_unit: str | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
) -> Requirement:
    return Requirement(
        requirement_id=req_id,
        tender_id=tender_id,
        code=code,
        title=title,
        description=description,
        category_tier=tier,
        is_hard_gate=is_hard_gate,
        numeric_target=numeric_target,
        numeric_unit=numeric_unit,
        min_val=min_val,
        max_val=max_val,
    )


def _make_scope_item(
    scope_item_id: str = "SC-1",
    code: str = "SC-RELAY",
    description: str = "Numerical Earth Fault Protection Relay",
    default_rate: float = 100_000.0,
    tender_id: str = "T-ADV-001",
) -> ScopeItem:
    return ScopeItem(
        scope_item_id=scope_item_id,
        tender_id=tender_id,
        code=code,
        description=description,
        unit="LOT",
        estimated_qty=1.0,
        default_rate=default_rate,
    )


def _parse_vendor_text(
    tmp_path: Path,
    filename: str,
    content: str,
    *,
    tender_id: str = "T-ADV-001",
    vendor_id: str = "V-ADV",
    doc_role: str = "vendor_bid",
) -> ParsedDocument:
    p = _write_text(tmp_path / filename, content)
    return DocumentIntakeParser().parse_file(
        p,
        tender_id=tender_id,
        doc_role=doc_role,
        vendor_id=vendor_id,
    )


# ---------------------------------------------------------------------------
# 1. Negation ("does not comply", "shall not be included", etc.)
# ---------------------------------------------------------------------------
def test_01_adversarial_negation(tmp_path: Path) -> None:
    classifier = NLIClassifier()
    req = _make_req()

    negated_phrases = [
        "REQ-IEC: Offered 11kV switchgear does not comply with IEC 62271-200 internal arc test.",
        "REQ-IEC: Internal arc test per IEC 62271-200 shall not be included in our offer.",
        "REQ-IEC: IEC 62271-200 internal arc test is not included in vendor scope.",
        "REQ-IEC: IEC 62271-200 internal arc test is excluded.",
    ]

    for idx, text in enumerate(negated_phrases):
        passage = RetrievedPassage(
            chunk_id=f"c-neg-{idx}",
            doc_version_id="doc-neg",
            vendor_id="V-ADV",
            page_number=1,
            char_start=0,
            char_end=len(text),
            text=text,
            bm25_score=1.0,
            semantic_score=1.0,
            hybrid_score=1.0,
        )
        assessment = classifier.classify(req, passage)
        assert assessment.label == NLILabel.CONTRADICTED, (
            f"Negation failed for '{text}': got {assessment.label}"
        )
        assert assessment.detected_scope_state == ScopeState.EXCLUDED, (
            f"Expected EXCLUDED for '{text}': got {assessment.detected_scope_state}"
        )

    # End-to-end check with SpecGuard & BidLeveler
    tender = _make_tender()
    vendor = _make_vendor()
    item = _make_scope_item()
    doc = _parse_vendor_text(
        tmp_path,
        "negation_bid.txt",
        "REQ-IEC: Offered switchgear does not comply with IEC 62271-200 internal arc test.\n\n"
        "SC-RELAY: Numerical Earth Fault Protection Relay shall not be included.\n",
    )
    res = evaluate_tender_package(
        tender=tender,
        vendors=[vendor],
        requirements=[req],
        scope_items=[item],
        documents_by_vendor={"V-ADV": [doc]},
    )
    assert res.gate_summary.evaluations[0].effective_verdict == GateVerdict.FAIL_GATES
    assert res.bid_leveling.results[0].known_scope_adjustments == 100_000.0


# ---------------------------------------------------------------------------
# 2. Exceptions ("comply with exception...", carve-outs)
# ---------------------------------------------------------------------------
def test_02_adversarial_exceptions(tmp_path: Path) -> None:
    classifier = NLIClassifier()
    req = _make_req(
        code="REQ-PROT",
        title="Protection & Relay Scope",
        description="Provide full protection relays and arc flash detection.",
        tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
    )

    exception_phrases = [
        "REQ-PROT: Protection relays are included except for arc flash detection sensors.",
        "REQ-PROT: Vendor complies with exception of arc flash detection sensors.",
        "REQ-PROT: Full protection scope provided with the exception of arc flash detection.",
    ]

    for idx, text in enumerate(exception_phrases):
        passage = RetrievedPassage(
            chunk_id=f"c-exc-{idx}",
            doc_version_id="doc-exc",
            vendor_id="V-ADV",
            page_number=1,
            char_start=0,
            char_end=len(text),
            text=text,
            bm25_score=1.0,
            semantic_score=1.0,
            hybrid_score=1.0,
        )
        assessment = classifier.classify(req, passage)
        assert assessment.label == NLILabel.CONTRADICTED, (
            f"Exception carve-out should not be SUPPORTED for '{text}': got {assessment.label}"
        )
        assert assessment.detected_scope_state in {ScopeState.CONDITIONAL, ScopeState.EXCLUDED}
        assert assessment.condition_text is not None


# ---------------------------------------------------------------------------
# 3. Conditional statements ("subject to...", "if...", "provided that...")
# ---------------------------------------------------------------------------
def test_03_adversarial_conditional_statements(tmp_path: Path) -> None:
    tender = _make_tender()
    vendor = _make_vendor()
    req = _make_req(
        code="REQ-FAT",
        title="Witnessed Factory Acceptance Test",
        description="Factory acceptance test shall be witnessed by buyer engineers.",
        tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
        is_hard_gate=False,
    )
    item = _make_scope_item(
        code="SC-FAT",
        description="Factory Acceptance Test",
        default_rate=80_000.0,
    )
    doc = _parse_vendor_text(
        tmp_path,
        "conditional_bid.txt",
        "REQ-FAT: Witnessed Factory Acceptance Test is included subject to 30 days prior notice.\n\n"
        "SC-FAT: Factory Acceptance Test provided that buyer bears inspector travel expenses.\n",
    )

    res = evaluate_tender_package(
        tender=tender,
        vendors=[vendor],
        requirements=[req],
        scope_items=[item],
        documents_by_vendor={"V-ADV": [doc]},
    )

    req_eval = res.spec_guard.vendor_matrices[0].evaluations[0]
    assert req_eval.scope_state == ScopeState.CONDITIONAL
    assert req_eval.verdict == GateVerdict.CONDITIONAL
    assert req_eval.escalated is True

    bid_res = res.bid_leveling.results[0]
    assert bid_res.scope_mappings[0].scope_state == ScopeState.CONDITIONAL
    assert bid_res.scope_mappings[0].condition_text is not None
    assert bid_res.uncertain_risk_min == 0.0
    assert bid_res.uncertain_risk_expected == 40_000.0
    assert bid_res.uncertain_risk_max == 80_000.0


# ---------------------------------------------------------------------------
# 4. Responsibility transfer ("by buyer", "excluded from vendor scope", "owner to supply")
# ---------------------------------------------------------------------------
def test_04_adversarial_responsibility_transfer(tmp_path: Path) -> None:
    classifier = NLIClassifier()
    req = _make_req(
        code="REQ-CIVIL",
        title="Cable Trench & Earthing Grid",
        description="Supply and installation of cable trench and earthing grid.",
        tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
    )

    phrases = [
        ("Cable trench and earthing grid shall be arranged by buyer.", ScopeState.OWNER_RESPONSIBILITY),
        ("Earthing grid is excluded from vendor scope.", ScopeState.EXCLUDED),
        ("Cable trench and earthing grid: owner to supply at site.", ScopeState.OWNER_RESPONSIBILITY),
    ]

    for idx, (text, expected_state) in enumerate(phrases):
        passage = RetrievedPassage(
            chunk_id=f"c-resp-{idx}",
            doc_version_id="doc-resp",
            vendor_id="V-ADV",
            page_number=1,
            char_start=0,
            char_end=len(text),
            text=text,
            bm25_score=1.0,
            semantic_score=1.0,
            hybrid_score=1.0,
        )
        assessment = classifier.classify(req, passage)
        assert assessment.label == NLILabel.CONTRADICTED, (
            f"Responsibility transfer '{text}' must be CONTRADICTED, got {assessment.label}"
        )
        assert assessment.detected_scope_state == expected_state, (
            f"Expected {expected_state} for '{text}', got {assessment.detected_scope_state}"
        )


# ---------------------------------------------------------------------------
# 5. Silence (missing requirement response -> NOT_ESTABLISHED / NOT_ADDRESSED)
# ---------------------------------------------------------------------------
def test_05_adversarial_silence_never_assumed_compliant(tmp_path: Path) -> None:
    tender = _make_tender()
    vendor = _make_vendor()
    req = _make_req(
        code="REQ-SEISMIC",
        title="Seismic Qualification Zone IV",
        description="Switchgear shall be seismically qualified for Zone IV.",
        tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
        is_hard_gate=True,
    )
    item = _make_scope_item(
        code="SC-SPARES",
        description="Mandatory 2-Year Operational Spares",
        default_rate=150_000.0,
    )
    # Bid only talks about paint color; completely silent on REQ-SEISMIC and SC-SPARES
    doc = _parse_vendor_text(
        tmp_path,
        "silent_bid.txt",
        "Vendor General Profile: ISO 9001 certified manufacturer. Paint shade RAL 7035.\n",
    )

    res = evaluate_tender_package(
        tender=tender,
        vendors=[vendor],
        requirements=[req],
        scope_items=[item],
        documents_by_vendor={"V-ADV": [doc]},
    )

    eval_row = res.spec_guard.vendor_matrices[0].evaluations[0]
    assert eval_row.nli_label == NLILabel.NOT_ESTABLISHED
    assert eval_row.scope_state == ScopeState.NOT_ADDRESSED
    assert eval_row.verdict == GateVerdict.FAIL_GATES
    assert res.gate_summary.evaluations[0].effective_verdict == GateVerdict.FAIL_GATES
    assert "V-ADV" in res.gate_summary.excluded_vendor_ids

    bid_res = res.bid_leveling.results[0]
    assert bid_res.scope_mappings[0].scope_state == ScopeState.NOT_ADDRESSED
    assert bid_res.known_scope_adjustments == 150_000.0


# ---------------------------------------------------------------------------
# 6. Alternates (alternative proposal flagged, not silently treated as base compliance)
# ---------------------------------------------------------------------------
def test_06_adversarial_alternates_flagged(tmp_path: Path) -> None:
    tender = _make_tender()
    vendor = _make_vendor()
    req = _make_req(
        code="REQ-INS",
        title="Air Insulated Switchgear",
        description="11kV switchgear shall be air-insulated metal-clad.",
        tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
        is_hard_gate=True,
    )
    item = _make_scope_item(
        code="SC-PANEL",
        description="11kV Air Insulated Switchgear Panel",
        default_rate=500_000.0,
    )
    doc = _parse_vendor_text(
        tmp_path,
        "alternate_bid.txt",
        "REQ-INS: Vendor proposes an alternative SF6 gas-insulated switchgear in lieu of air-insulated.\n\n"
        "SC-PANEL: 11kV Switchgear Panel offered as equivalent SF6 alternate design.\n",
    )

    res = evaluate_tender_package(
        tender=tender,
        vendors=[vendor],
        requirements=[req],
        scope_items=[item],
        documents_by_vendor={"V-ADV": [doc]},
    )

    eval_row = res.spec_guard.vendor_matrices[0].evaluations[0]
    assert eval_row.scope_state == ScopeState.ALTERNATE
    assert eval_row.nli_label == NLILabel.NOT_ESTABLISHED
    assert eval_row.verdict == GateVerdict.FAIL_GATES
    assert eval_row.requires_human_signoff is True
    assert eval_row.alternate_spec is not None

    bid_res = res.bid_leveling.results[0]
    assert bid_res.scope_mappings[0].scope_state == ScopeState.ALTERNATE
    assert bid_res.scope_mappings[0].escalated is True
    assert any("ALTERNATE" in f for f in bid_res.review_flags)
    assert bid_res.uncertain_risk_max == 500_000.0


# ---------------------------------------------------------------------------
# 7. Conflicts (contradictory statements across sections or clauses)
# ---------------------------------------------------------------------------
def test_07_adversarial_conflicts_across_sections(tmp_path: Path) -> None:
    tender = _make_tender()
    vendor = _make_vendor()
    req = _make_req(
        code="REQ-ARC",
        title="Internal Arc Classification AFLR",
        description="Switchgear shall be AFLR internal arc classified.",
        tier=MaterialityTier.PERFORMANCE,
        is_hard_gate=False,
        numeric_target=31.5,
        numeric_unit="kA",
    )
    item = _make_scope_item(
        code="SC-RELAY",
        description="Numerical Earth Fault Protection Relay",
        default_rate=100_000.0,
    )
    doc = _parse_vendor_text(
        tmp_path,
        "conflicting_bid.txt",
        "Section 1 Technical Compliance:\n"
        "REQ-ARC: Switchgear complies with AFLR internal arc classification at 31.5 kA.\n\n"
        "Section 2 Commercial Clarifications:\n"
        "REQ-ARC: AFLR internal arc classification is excluded from standard offer.\n\n"
        "Section 3 BOQ Notes:\n"
        "SC-RELAY: Numerical Earth Fault Protection Relay is included.\n\n"
        "Section 4 Deviations:\n"
        "SC-RELAY: Numerical Earth Fault Protection Relay is not included in base price.\n",
    )

    res = evaluate_tender_package(
        tender=tender,
        vendors=[vendor],
        requirements=[req],
        scope_items=[item],
        documents_by_vendor={"V-ADV": [doc]},
    )

    matrix = res.spec_guard.vendor_matrices[0]
    eval_row = matrix.evaluations[0]
    assert eval_row.scope_state == ScopeState.CONFLICTING
    assert eval_row.nli_label == NLILabel.NOT_ESTABLISHED
    assert eval_row.escalated is True
    assert eval_row.verdict == GateVerdict.CONDITIONAL
    assert "REQ-ARC" in matrix.unreliable_requirements

    bid_res = res.bid_leveling.results[0]
    assert bid_res.scope_mappings[0].scope_state == ScopeState.CONFLICTING
    assert any("Conflicting" in f for f in bid_res.review_flags)


# ---------------------------------------------------------------------------
# 8. Table context (table cell values bound to row/column headers)
# ---------------------------------------------------------------------------
def test_08_adversarial_table_context_binding(tmp_path: Path) -> None:
    raw_table = [
        ["Item Code", "Description", "Unit", "Quoted Price (INR)", "Status"],
        ["SC-VCB", "11kV VCB Panel", "Nos", "450,000", "Included"],
        ["SC-RELAY", "Earth Fault Relay", "LOT", "TBA", "Optional"],
    ]
    bound = bind_table(raw_table, page_number=2, table_index=0)
    assert not bound.is_broken
    assert "INR" in bound.units_detected

    # Verify exact row/column binding on cell (row 1, col 3 -> SC-VCB / Quoted Price (INR))
    price_cell = next(
        c for c in bound.cells if c.row_header == "SC-VCB" and "Quoted Price" in c.column_header
    )
    assert price_cell.cell_value == "450,000"
    assert price_cell.unit == "INR"

    # Verify SpecGuard & BidLeveler consume parsed markdown tables cleanly
    doc = _parse_vendor_text(
        tmp_path,
        "table_bid.txt",
        "| Item Code | Description | Rating (kA) | Status |\n"
        "|---|---|---|---|\n"
        "| REQ-SC | Short Circuit Withstand | 31.5 kA | Included |\n\n"
        "| Item Code | Description | Price (INR) | Status |\n"
        "|---|---|---|---|\n"
        "| SC-RELAY | Numerical Earth Fault Relay | TBA | Optional |\n",
    )
    extracted = extract_text_tables(doc.pages[0].text_content, page_number=1)
    assert len(extracted) == 2

    tender = _make_tender()
    vendor = _make_vendor()
    req = _make_req(
        code="REQ-SC",
        title="Short Circuit Withstand",
        description="Short circuit withstand current rating",
        tier=MaterialityTier.PERFORMANCE,
        is_hard_gate=True,
        numeric_target=31.5,
        numeric_unit="kA",
    )
    item = _make_scope_item(
        code="SC-RELAY",
        description="Numerical Earth Fault Relay",
        default_rate=90_000.0,
    )
    res = evaluate_tender_package(
        tender=tender,
        vendors=[vendor],
        requirements=[req],
        scope_items=[item],
        documents_by_vendor={"V-ADV": [doc]},
    )

    eval_row = res.spec_guard.vendor_matrices[0].evaluations[0]
    assert eval_row.quoted_numeric_value == 31.5
    assert eval_row.quoted_numeric_unit == "kA"
    assert eval_row.verdict == GateVerdict.PASS_GATES

    bid_res = res.bid_leveling.results[0]
    assert bid_res.scope_mappings[0].scope_state == ScopeState.UNPRICED
    assert bid_res.known_scope_adjustments == 90_000.0


# ---------------------------------------------------------------------------
# 9. Revisions (superseded document vs. Addendum/latest revision)
# ---------------------------------------------------------------------------
def test_09_adversarial_revisions_and_addenda(tmp_path: Path) -> None:
    rev_a_text = (
        "Revision: Rev A\n"
        "Date: 2026-08-01\n"
        "Clause 4.1: REQ-IEC Switchgear is type tested per IEC 62271-200.\n"
    )
    rev_info = detect_revision_metadata(
        "Addendum No. 1\nDate: 2026-08-15\nSupersedes Clause 4.1: Switchgear rating revised to 40 kA.",
        filename="addendum_1.txt",
    )
    assert rev_info.is_addendum is True
    assert rev_info.addendum_number == 1
    assert "4.1" in rev_info.supersedes_clauses

    tender = _make_tender()
    vendor = _make_vendor()
    req = _make_req()

    vendor_rev_a = _write_text(tmp_path / "vendor_bid_revA.txt", rev_a_text)
    vendor_rev_b = _write_text(
        tmp_path / "vendor_bid_revB.txt",
        "Revision: Rev B\n"
        "Date: 2026-08-20\n"
        "Clause 4.1: REQ-IEC Switchgear does not have IEC 62271-200 type test; excluded.\n",
    )

    store = KnowledgeStore(tmp_path / "rev_bench.db")
    ingest_res = ingest_tender_package(
        tender=tender,
        files=[
            PackageDocumentInput(path=vendor_rev_a, doc_role="vendor_bid", vendor_id="V-ADV"),
            PackageDocumentInput(path=vendor_rev_b, doc_role="vendor_bid", vendor_id="V-ADV"),
        ],
        vendors=[vendor],
        requirements=[req],
        store=store,
    )

    assert len(ingest_res.superseded_doc_ids) == 1
    docs_by_name = {d.document.filename: d for d in ingest_res.parsed_documents}
    assert docs_by_name["vendor_bid_revA.txt"].document.is_superseded is True
    assert docs_by_name["vendor_bid_revB.txt"].document.is_superseded is False

    # Superseded Rev A compliance claim must NOT establish compliance
    eval_res = evaluate_tender_package(
        tender=tender,
        vendors=[vendor],
        requirements=[req],
        scope_items=[],
        documents_by_vendor={"V-ADV": ingest_res.parsed_documents},
        store=store,
    )
    assert eval_res.gate_summary.evaluations[0].effective_verdict == GateVerdict.FAIL_GATES
    assert "V-ADV" in eval_res.gate_summary.excluded_vendor_ids


# ---------------------------------------------------------------------------
# 10. Deduplication (duplicate clauses not double-counted in cost or scoring)
# ---------------------------------------------------------------------------
def test_10_adversarial_deduplication_no_double_counting(tmp_path: Path) -> None:
    dup_clause = "SC-RELAY: Numerical Earth Fault Protection Relay is excluded from vendor scope."
    doc = _parse_vendor_text(
        tmp_path,
        "duplicate_clauses_bid.txt",
        f"{dup_clause}\n\f{dup_clause}\n\f{dup_clause}\n",
    )

    req = _make_req(
        code="SC-RELAY",
        title="Numerical Earth Fault Protection Relay",
        description="Numerical Earth Fault Protection Relay",
        tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
    )
    verifier = EvidenceVerifier()
    retriever = HybridRetriever([doc], vendor_id="V-ADV")
    ver_res = verifier.verify_requirement(req, vendor_id="V-ADV", retriever=retriever, top_k=5)

    assert ver_res.deduplicated_count == 2
    assert len(ver_res.evidence_items) == 1

    # BidLeveler must not triple-count the CostAdjustment for SC-RELAY
    tender = _make_tender()
    vendor = _make_vendor()
    item = _make_scope_item(default_rate=100_000.0)
    level_res = BidLeveler().level_tender(
        tender=tender,
        vendors=[vendor],
        scope_items=[item],
        documents_by_vendor={"V-ADV": [doc]},
    )
    bid_res = level_res.results[0]
    assert bid_res.known_scope_adjustments == 100_000.0
    assert len(bid_res.adjustments) == 1


# ---------------------------------------------------------------------------
# 11. Ambiguous pricing (missing currency/FX, "as applicable", range/unclear pricing)
# ---------------------------------------------------------------------------
def test_11_adversarial_ambiguous_pricing(tmp_path: Path) -> None:
    # 11a: Missing FX rate & taxes excluded without gst_pct
    tender_no_fx = _make_tender(
        tender_id="T-AMB-1",
        currency="INR",
        tax_config={"tax_inclusive": False},
        rate_card={},
    )
    usd_vendor = _make_vendor(vendor_id="V-USD", tender_id="T-AMB-1", currency="USD", base_bid_amount=15_000.0)
    doc_tax_extra = _parse_vendor_text(
        tmp_path,
        "ambiguous_tax_fx.txt",
        "All prices are in USD. GST and local taxes extra at actuals.\n",
        tender_id="T-AMB-1",
        vendor_id="V-USD",
    )
    res_fx = BidLeveler().level_tender(
        tender=tender_no_fx,
        vendors=[usd_vendor],
        scope_items=[],
        documents_by_vendor={"V-USD": [doc_tax_extra]},
    ).results[0]
    assert res_fx.base_bid_normalized is None
    assert res_fx.reliable_total is False
    assert any("FX" in f for f in res_fx.review_flags)
    assert any("gst_pct" in f or "Taxes" in f for f in res_fx.review_flags)

    # 11b: Ambiguous table pricing ("as applicable" and range "INR 50,000 - 80,000")
    tender_inr = _make_tender(tender_id="T-AMB-2", currency="INR")
    inr_vendor = _make_vendor(vendor_id="V-AMB", tender_id="T-AMB-2", currency="INR")
    items = [
        _make_scope_item("SC-APP", "SC-APP", "Special Testing Charges", default_rate=40_000.0, tender_id="T-AMB-2"),
        _make_scope_item("SC-RNG", "SC-RNG", "Site Civil Modification", default_rate=65_000.0, tender_id="T-AMB-2"),
    ]
    amb_doc = _parse_vendor_text(
        tmp_path,
        "ambiguous_table.txt",
        "| Item Code | Description | Price (INR) | Status |\n"
        "|---|---|---|---|\n"
        "| SC-APP | Special Testing Charges | As applicable | Included |\n"
        "| SC-RNG | Site Civil Modification | 50,000 - 80,000 | Included |\n",
        tender_id="T-AMB-2",
        vendor_id="V-AMB",
    )
    res_amb = BidLeveler().level_tender(
        tender=tender_inr,
        vendors=[inr_vendor],
        scope_items=items,
        documents_by_vendor={"V-AMB": [amb_doc]},
    ).results[0]
    assert [m.scope_state for m in res_amb.scope_mappings] == [ScopeState.UNPRICED, ScopeState.UNPRICED]
    assert res_amb.known_scope_adjustments == 105_000.0
    assert len(res_amb.review_flags) >= 2
    assert any("UNPRICED" in f for f in res_amb.review_flags)

    # 11c: Unconfigured default_rate on ambiguous/unpriced items -> reliable_total is False
    items_unconfigured = [
        _make_scope_item("SC-APP", "SC-APP", "Special Testing Charges", default_rate=0.0, tender_id="T-AMB-2"),
        _make_scope_item("SC-RNG", "SC-RNG", "Site Civil Modification", default_rate=0.0, tender_id="T-AMB-2"),
    ]
    res_amb_unconf = BidLeveler().level_tender(
        tender=tender_inr,
        vendors=[inr_vendor],
        scope_items=items_unconfigured,
        documents_by_vendor={"V-AMB": [amb_doc]},
    ).results[0]
    assert res_amb_unconf.reliable_total is False
    assert [m.scope_state for m in res_amb_unconf.scope_mappings] == [ScopeState.UNPRICED, ScopeState.UNPRICED]
    assert len(res_amb_unconf.review_flags) >= 2


# ---------------------------------------------------------------------------
# 12. Unverified public data (NOT_VERIFIED when live public data unavailable)
# ---------------------------------------------------------------------------
def test_12_adversarial_unverified_public_data(tmp_path: Path) -> None:
    settings = BidGuardSettings(data_gov_in_api_key=None, news_api_key=None)
    vendor = _make_vendor(vendor_id="V-UNV", name="Unverified Fictional Corp")

    # Direct connectors must return NOT_VERIFIED, never fabricated data
    gov_res = DataGovInConnector().lookup(vendor, settings)
    news_res = NewsApiConnector().lookup(vendor, settings)
    assert gov_res.status == VerificationStatus.NOT_VERIFIED
    assert news_res.status == VerificationStatus.NOT_VERIFIED

    # VendorScoreAgent & Pipeline must preserve NOT_VERIFIED and never fabricate scores
    tender = _make_tender()
    doc = _parse_vendor_text(
        tmp_path,
        "minimal_bid.txt",
        "Unverified Fictional Corp offers 11kV switchgear.\n",
        vendor_id="V-UNV",
    )
    agent = VendorScoreAgent(settings=settings)
    report = agent.assess_tender(
        tender=tender,
        vendors=[vendor],
        documents_by_vendor={"V-UNV": [doc]},
    )
    profile = report.profiles[0]
    assert profile.dimensions[VendorDimension.CORPORATE_VERIFICATION].status == VerificationStatus.NOT_VERIFIED
    assert profile.vendor_reliable is False
    assert profile.overall_vendor_score is None
    assert profile.not_verified_dimensions_count >= 1
    assert any("not verified" in lim.lower() or "not configured" in lim.lower() for lim in profile.limitations)
