"""Comprehensive unit tests for SpecGuard and 5-Tier Requirement Decision Matrix (Task 5)."""

from __future__ import annotations

import pytest

from bidguard.agents import SpecGuard
from bidguard.core.exceptions import VerificationError
from bidguard.core.hashing import sha256_bytes
from bidguard.intake.parser import ParsedChunk, ParsedDocument
from bidguard.intake.quality_gate import PageQualityReport, QualityFlag
from bidguard.intake.revision import RevisionInfo
from bidguard.intake.table_binder import bind_table
from bidguard.knowledge.models import (
    DocPage,
    DocumentRecord,
    GateVerdict,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeState,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore


def _make_doc(
    *,
    tender_id: str,
    vendor_id: str,
    doc_version_id: str,
    text_chunks: list[tuple[int, str]],
    tables_raw: list[tuple[int, list[list[str | None]]]] | None = None,
    is_superseded: bool = False,
    visual_review_required: bool = False,
    quality_flags: list[str] | None = None,
) -> ParsedDocument:
    doc = DocumentRecord(
        doc_version_id=doc_version_id,
        tender_id=tender_id,
        vendor_id=vendor_id,
        doc_role="VENDOR_BID",
        filename=f"{vendor_id}_tech.txt",
        sha256=sha256_bytes(f"{doc_version_id}:{vendor_id}".encode("utf-8")),
        is_superseded=is_superseded,
    )
    pages: dict[int, DocPage] = {}
    reports: dict[int, PageQualityReport] = {}
    chunks: list[ParsedChunk] = []

    for idx, (page_no, text) in enumerate(text_chunks):
        if page_no not in pages:
            pages[page_no] = DocPage(
                page_id=f"{doc_version_id}_p{page_no}",
                doc_version_id=doc_version_id,
                page_number=page_no,
                text_content=text,
                quality_score=0.2 if visual_review_required else 1.0,
                quality_flags=list(quality_flags or []),
                visual_review_required=visual_review_required,
                char_count=len(text),
            )
            reports[page_no] = PageQualityReport(
                page_number=page_no,
                char_count=len(text),
                text_density=1.0,
                garbled_ratio=0.0,
                quality_score=0.2 if visual_review_required else 1.0,
                flags=list(quality_flags or []),
                visual_review_required=visual_review_required,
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
                is_superseded=is_superseded,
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
            reports[page_no] = PageQualityReport(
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
        quality_reports=list(reports.values()),
        tables=bound_tables,
        chunks=chunks,
        parser_version="1.0-test",
    )


def test_all_five_materiality_tiers_and_all_bidders_evaluated() -> None:
    tender = Tender(tender_id="T-SG-1", title="11kV Switchgear", currency="INR")
    vendor_low = Vendor(
        vendor_id="V-LOW",
        tender_id="T-SG-1",
        name="Low Price Bidder",
        base_bid_amount=800000.0,
    )
    vendor_high = Vendor(
        vendor_id="V-HIGH",
        tender_id="T-SG-1",
        name="Compliant Bidder",
        base_bid_amount=1200000.0,
    )

    reqs = [
        Requirement(
            requirement_id="req_safety",
            tender_id="T-SG-1",
            code="REQ-01",
            title="Arc Flash Containment IEC 62271",
            description="Switchgear must comply with IEC 62271-200 arc flash safety.",
            category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
            is_hard_gate=True,
        ),
        Requirement(
            requirement_id="req_struct",
            tender_id="T-SG-1",
            code="REQ-02",
            title="IP4X Enclosure",
            description="Enclosure ingress protection IP4X.",
            category_tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
            is_hard_gate=True,
        ),
        Requirement(
            requirement_id="req_perf",
            tender_id="T-SG-1",
            code="REQ-03",
            title="Short Time Withstand Current",
            description="Rated short-time withstand current.",
            category_tier=MaterialityTier.PERFORMANCE,
            is_hard_gate=True,
            numeric_target=25.0,
            numeric_unit="kA",
            min_val=25.0,
            max_val=31.5,
        ),
        Requirement(
            requirement_id="req_doc",
            tender_id="T-SG-1",
            code="REQ-04",
            title="Type Test Certificates",
            description="Provide CPRI type test certificates.",
            category_tier=MaterialityTier.DOCUMENTATION,
            is_hard_gate=False,
        ),
        Requirement(
            requirement_id="req_cosm",
            tender_id="T-SG-1",
            code="REQ-05",
            title="Panel Paint Shade",
            description="RAL 7035 light grey powder coat.",
            category_tier=MaterialityTier.COSMETIC_PREFERENCE,
            is_hard_gate=False,
        ),
    ]

    # Low-price bidder fails critical safety & performance below min
    doc_low = _make_doc(
        tender_id="T-SG-1",
        vendor_id="V-LOW",
        doc_version_id="doc_low_1",
        text_chunks=[
            (1, "REQ-01 Arc Flash Containment IEC 62271 is excluded from our design."),
            (1, "REQ-02 IP4X Enclosure is included and complies."),
            (2, "REQ-03 Short Time Withstand Current is 20 kA."),
            # REQ-04 omitted -> CONDITIONAL
            (2, "REQ-05 Panel Paint Shade RAL 7035 is not included; standard grey."),
        ],
    )
    # High-price bidder passes everything (CRITICAL_SAFETY still requires human sign-off)
    doc_high = _make_doc(
        tender_id="T-SG-1",
        vendor_id="V-HIGH",
        doc_version_id="doc_high_1",
        text_chunks=[
            (1, "REQ-01 Arc Flash Containment IEC 62271 complies fully."),
            (1, "REQ-02 IP4X Enclosure is included and complies."),
            (2, "REQ-04 Type Test Certificates CPRI provided."),
            (2, "REQ-05 Panel Paint Shade RAL 7035 complies."),
        ],
        tables_raw=[
            (
                2,
                [
                    ["Code", "Parameter", "Guaranteed Value", "Unit"],
                    ["REQ-03", "Short Time Withstand Current", "26.5", "kA"],
                ],
            )
        ],
    )

    guard = SpecGuard()
    result = guard.evaluate_tender(
        tender=tender,
        vendors=[vendor_low, vendor_high],
        requirements=reqs,
        documents_by_vendor={"V-LOW": [doc_low], "V-HIGH": [doc_high]},
    )

    assert result.bidders_evaluated == 2
    assert result.requirements_evaluated == 5

    low_matrix = result.vendor_matrices[0]
    high_matrix = result.vendor_matrices[1]

    assert low_matrix.overall_verdict == GateVerdict.FAIL_GATES
    assert low_matrix.requires_human_signoff is True
    low_by_code = {e.code: e for e in low_matrix.evaluations}
    assert low_by_code["REQ-01"].verdict == GateVerdict.FAIL_GATES
    assert low_by_code["REQ-01"].requires_human_signoff is True
    assert low_by_code["REQ-02"].verdict == GateVerdict.PASS_GATES
    assert low_by_code["REQ-03"].verdict == GateVerdict.FAIL_GATES
    assert "BELOW_MIN" in low_by_code["REQ-03"].rule_triggered
    assert low_by_code["REQ-04"].verdict == GateVerdict.CONDITIONAL
    assert low_by_code["REQ-05"].verdict == GateVerdict.CONDITIONAL

    assert high_matrix.overall_verdict == GateVerdict.PASS_GATES
    assert high_matrix.requires_human_signoff is True
    high_by_code = {e.code: e for e in high_matrix.evaluations}
    assert high_by_code["REQ-01"].verdict == GateVerdict.PASS_GATES
    assert high_by_code["REQ-01"].requires_human_signoff is True
    assert high_by_code["REQ-03"].verdict == GateVerdict.PASS_GATES
    assert high_by_code["REQ-03"].quoted_numeric_value == pytest.approx(26.5)
    assert high_by_code["REQ-03"].quoted_numeric_unit == "kA"


def test_performance_unit_mismatch_and_unconfigured_tolerance_never_guess() -> None:
    tender = Tender(tender_id="T-PERF", title="Transformer", currency="INR")
    vendor = Vendor(vendor_id="V-1", tender_id="T-PERF", name="Vendor One")

    reqs = [
        Requirement(
            requirement_id="r_unit",
            tender_id="T-PERF",
            code="P-01",
            title="Rated Voltage",
            description="System voltage rating.",
            category_tier=MaterialityTier.PERFORMANCE,
            is_hard_gate=False,
            numeric_target=11.0,
            numeric_unit="kV",
        ),
        Requirement(
            requirement_id="r_noconfig",
            tender_id="T-PERF",
            code="P-02",
            title="No-Load Loss",
            description="Maximum no-load loss.",
            category_tier=MaterialityTier.PERFORMANCE,
            is_hard_gate=False,
            # numeric_target, min_val, max_val all omitted -> must NOT invent tolerance
        ),
    ]
    doc = _make_doc(
        tender_id="T-PERF",
        vendor_id="V-1",
        doc_version_id="doc_p1",
        text_chunks=[
            # Quoted in V instead of kV -> must NOT assume 11000 V == 11 kV
            (1, "P-01 Rated Voltage is 11000 V compliant."),
            (1, "P-02 No-Load Loss is 1200 W."),
        ],
    )

    matrix = SpecGuard().evaluate_vendor(tender, vendor, reqs, [doc])
    by_code = {e.code: e for e in matrix.evaluations}

    assert by_code["P-01"].verdict == GateVerdict.CONDITIONAL
    assert "UNIT_MISMATCH" in by_code["P-01"].rule_triggered
    assert any("Unit mismatch" in r for r in by_code["P-01"].unreliable_reasons)

    assert by_code["P-02"].verdict == GateVerdict.CONDITIONAL
    assert by_code["P-02"].rule_triggered == "PERFORMANCE_UNCONFIGURED_TARGET_OR_TOLERANCE"
    assert matrix.unreliable_requirements == ["P-01", "P-02"]


def test_alternate_conflicting_unreadable_and_superseded_handling() -> None:
    tender = Tender(tender_id="T-HONEST", title="Switchgear", currency="INR")
    vendor = Vendor(vendor_id="V-2", tender_id="T-HONEST", name="Vendor Two")

    reqs = [
        Requirement(
            requirement_id="r_alt",
            tender_id="T-HONEST",
            code="R-ALT",
            title="Protection Relay",
            description="Numerical protection relay.",
            category_tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
            is_hard_gate=False,
        ),
        Requirement(
            requirement_id="r_conf",
            tender_id="T-HONEST",
            code="R-CONF",
            title="Remote Monitoring",
            description="SCADA remote monitoring.",
            category_tier=MaterialityTier.DOCUMENTATION,
            is_hard_gate=False,
        ),
        Requirement(
            requirement_id="r_ocr",
            tender_id="T-HONEST",
            code="R-OCR",
            title="Seismic Qualification",
            description="Seismic zone IV qualification.",
            category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
            is_hard_gate=True,
        ),
    ]

    doc_good = _make_doc(
        tender_id="T-HONEST",
        vendor_id="V-2",
        doc_version_id="doc_good",
        text_chunks=[
            (1, "R-ALT Protection Relay offered with alternate equivalent Siemens 7SJ82."),
            (1, "R-CONF SCADA remote monitoring is included."),
            (2, "R-CONF SCADA remote monitoring is excluded from scope."),
        ],
    )
    doc_ocr = _make_doc(
        tender_id="T-HONEST",
        vendor_id="V-2",
        doc_version_id="doc_ocr",
        text_chunks=[
            (1, "R-OCR Seismic Qualification Zone IV complies."),
        ],
        visual_review_required=True,
        quality_flags=[QualityFlag.GARBLED_OCR_TEXT.value],
    )
    doc_superseded = _make_doc(
        tender_id="T-HONEST",
        vendor_id="V-2",
        doc_version_id="doc_old",
        text_chunks=[
            (1, "R-OCR Seismic Qualification Zone IV complies."),
        ],
        is_superseded=True,
    )

    matrix = SpecGuard().evaluate_vendor(tender, vendor, reqs, [doc_good, doc_ocr, doc_superseded])
    by_code = {e.code: e for e in matrix.evaluations}

    assert by_code["R-ALT"].scope_state == ScopeState.ALTERNATE
    assert by_code["R-ALT"].verdict == GateVerdict.CONDITIONAL
    assert by_code["R-ALT"].escalated is True
    assert by_code["R-ALT"].requires_human_signoff is True
    assert by_code["R-ALT"].alternate_spec is not None

    assert by_code["R-CONF"].scope_state == ScopeState.CONFLICTING
    assert by_code["R-CONF"].verdict == GateVerdict.CONDITIONAL
    assert by_code["R-CONF"].escalated is True

    assert by_code["R-OCR"].nli_label == NLILabel.NOT_ESTABLISHED
    assert by_code["R-OCR"].verdict == GateVerdict.FAIL_GATES
    assert by_code["R-OCR"].requires_human_signoff is True


def test_knowledge_store_persistence_and_bidder_isolation() -> None:
    store = KnowledgeStore(":memory:")
    store.init_schema()

    tender = Tender(tender_id="T-DB", title="Persisted SpecGuard", currency="INR")
    store.create_tender(tender)

    vendor = Vendor(vendor_id="V-DB", tender_id="T-DB", name="DB Vendor")
    store.add_vendor(vendor)

    req = Requirement(
        requirement_id="req_db_1",
        tender_id="T-DB",
        code="REQ-DB",
        title="Type Test",
        description="CPRI type test report.",
        category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
        is_hard_gate=True,
    )
    store.add_requirement(req)

    doc = _make_doc(
        tender_id="T-DB",
        vendor_id="V-DB",
        doc_version_id="doc_db_1",
        text_chunks=[(1, "REQ-DB Type Test CPRI report is included and complies.")],
    )
    store.add_document(doc.document)

    guard = SpecGuard()
    matrix = guard.evaluate_vendor(tender, vendor, [req], [doc], store=store)

    assert matrix.overall_verdict == GateVerdict.PASS_GATES
    assert len(store.list_evidence(vendor_id="V-DB")) == 1
    assert len(store.list_vendor_responses("T-DB", vendor_id="V-DB")) == 1
    decisions = store.list_gate_decisions("T-DB", vendor_id="V-DB")
    assert len(decisions) == 1
    assert decisions[0].verdict == GateVerdict.PASS_GATES
    assert decisions[0].requirement_id == "req_db_1"

    foreign_doc = _make_doc(
        tender_id="T-DB",
        vendor_id="V-INTRUDER",
        doc_version_id="doc_intruder",
        text_chunks=[(1, "REQ-DB Type Test complies.")],
    )
    with pytest.raises(VerificationError, match="Bidder isolation"):
        guard.evaluate_vendor(tender, vendor, [req], [foreign_doc])

    store.close()
