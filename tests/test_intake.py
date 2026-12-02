"""Verification tests for BidGuard Layer 1 intake, quality gating, revisions, and tables."""

from __future__ import annotations

import zlib
from pathlib import Path

import pytest

from bidguard.core import DocumentIntakeError, sha256_file
from bidguard.intake import (
    BoundTable,
    DocumentIntakeParser,
    PageQualityReport,
    QualityFlag,
    assess_page_quality,
    bind_table,
    detect_revision_metadata,
    extract_text_tables,
)
from bidguard.knowledge import KnowledgeStore, Tender


def _build_minimal_pdf(
    pages_lines: list[list[tuple[float, float, str]]],
    *,
    compress: bool = True,
    image_only_pages: set[int] | None = None,
) -> bytes:
    """Construct a valid minimal PDF 1.4 byte payload in pure Python."""
    image_only_pages = image_only_pages or set()
    objects: dict[int, bytes] = {}

    # 1: Catalog, 2: Pages, 3: Font
    num_pages = len(pages_lines)
    page_obj_ids = [4 + i * 2 for i in range(num_pages)]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>".encode("ascii")
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    for idx, lines in enumerate(pages_lines):
        page_id = 4 + idx * 2
        content_id = page_id + 1

        if (idx + 1) in image_only_pages:
            stream_bytes = b"q 100 0 0 100 50 700 cm /Im1 Do Q"
            objects[page_id] = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /XObject << /Im1 99 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        else:
            bt_parts = ["BT", "/F1 12 Tf"]
            for x, y, text in lines:
                escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                bt_parts.append(f"1 0 0 1 {x:.1f} {y:.1f} Tm ({escaped}) Tj")
            bt_parts.append("ET")
            stream_bytes = "\n".join(bt_parts).encode("latin-1")
            objects[page_id] = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")

        if compress:
            comp = zlib.compress(stream_bytes)
            objects[content_id] = (
                f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + comp
                + b"\nendstream"
            )
        else:
            objects[content_id] = (
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"\nendstream"
            )

    buf = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = len(buf)
        buf.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.extend(objects[obj_id])
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    max_id = max(objects)
    buf.extend(f"xref\n0 {max_id + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for obj_id in range(1, max_id + 1):
        off = offsets.get(obj_id, 0)
        flag = "n" if obj_id in offsets else "f"
        buf.extend(f"{off:010d} 00000 {flag} \n".encode("ascii"))

    buf.extend(
        f"trailer\n<< /Size {max_id + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(buf)


def test_multipage_pdf_intake_and_knowledge_store_persistence(tmp_path: Path) -> None:
    pdf_path = tmp_path / "tender_spec_rev_a.pdf"
    pdf_bytes = _build_minimal_pdf(
        [
            [
                (72.0, 740.0, "Page 1 - Technical Specification Rev A"),
                (72.0, 710.0, "Clause 4.2: Transformer continuous rating shall be 50 MVA at 220/33 kV."),
            ],
            [
                (72.0, 740.0, "Page 2 - Commercial Schedule"),
                (72.0, 710.0, "Delivery period shall be 24 weeks from date of purchase order."),
            ],
        ]
    )
    pdf_path.write_bytes(pdf_bytes)

    store = KnowledgeStore(tmp_path / "intake.db")
    store.init_schema()
    store.create_tender(Tender(tender_id="t-100", title="Substation Package"))

    parser = DocumentIntakeParser()
    parsed = parser.parse_file(
        pdf_path,
        tender_id="t-100",
        doc_role="tender_spec",
        store=store,
    )

    expected_sha = sha256_file(pdf_path)
    assert parsed.document.sha256 == expected_sha
    assert parsed.document.doc_version_id == f"t-100-{expected_sha[:16]}"
    assert parsed.revision.revision_label == "Rev A"
    assert len(parsed.pages) == 2
    assert [p.page_number for p in parsed.pages] == [1, 2]

    text_chunks = [c for c in parsed.chunks if c.chunk_type == "text"]
    assert len(text_chunks) >= 2
    for chunk in text_chunks:
        page_text = parsed.pages[chunk.page_number - 1].text_content
        assert page_text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.bbox is not None
        assert len(chunk.bbox) == 4
        assert chunk.bbox[2] > chunk.bbox[0]
        assert chunk.bbox[3] > chunk.bbox[1]

    # Verify persistence in KnowledgeStore
    stored_doc = store.get_document(parsed.document.doc_version_id)
    assert stored_doc is not None
    assert stored_doc.sha256 == expected_sha
    stored_pages = store.list_doc_pages(parsed.document.doc_version_id)
    assert len(stored_pages) == 2
    assert "50 MVA" in stored_pages[0].text_content


def test_table_extraction_and_context_binding() -> None:
    page_text = (
        "BOQ Schedule:\n"
        "| Item | Qty (Nos) | Unit Price (INR) | Rating |\n"
        "| --- | --- | --- | --- |\n"
        "| 50 MVA Transformer | 2 | 450,000 INR | 220 kV |\n"
        "| Circuit Breaker | 4 | 125,000 | 33 kV |\n"
    )
    tables = extract_text_tables(page_text, page_number=3)
    assert len(tables) == 1
    tbl: BoundTable = tables[0]
    assert tbl.is_broken is False
    assert tbl.page_number == 3
    assert tbl.headers == ["Item", "Qty (Nos)", "Unit Price (INR)", "Rating"]
    assert "Nos" in tbl.units_detected
    assert "INR" in tbl.units_detected
    assert "kV" in tbl.units_detected

    price_cells = [
        c
        for c in tbl.cells
        if c.row_header == "50 MVA Transformer" and c.column_header == "Unit Price (INR)"
    ]
    assert len(price_cells) == 1
    assert price_cells[0].cell_value == "450,000 INR"
    assert price_cells[0].unit == "INR"

    breaker_price = [
        c
        for c in tbl.cells
        if c.row_header == "Circuit Breaker" and c.column_header == "Unit Price (INR)"
    ][0]
    assert breaker_price.cell_value == "125,000"
    assert breaker_price.unit == "INR"  # inherited from header

    broken = bind_table([["Item", ""], ["Switchgear", "100"]], page_number=1)
    assert broken.is_broken is True


def test_addendum_and_revision_supersession(tmp_path: Path) -> None:
    base_spec = tmp_path / "spec_rev_a.txt"
    base_spec.write_text(
        "Technical Specification Rev A\n"
        "Issue Date: 2026-05-01\n\n"
        "Clause 4.2: Transformer impedance shall be 10.5%.\n\n"
        "Clause 4.3: Cooling type shall be ONAN/ONAF.\n",
        encoding="utf-8",
    )

    addendum = tmp_path / "addendum_1_rev_b.txt"
    addendum.write_text(
        "Addendum #1 (Rev B)\n"
        "Issue Date: 2026-05-15\n\n"
        "This addendum supersedes clause 4.2: Transformer impedance shall be 12.0%.\n",
        encoding="utf-8",
    )

    rev_meta = detect_revision_metadata(addendum.read_text(encoding="utf-8"), addendum.name)
    assert rev_meta.is_addendum is True
    assert rev_meta.addendum_number == 1
    assert rev_meta.revision_label == "Rev B"
    assert rev_meta.issue_date == "2026-05-15"
    assert "4.2" in rev_meta.supersedes_clauses

    store = KnowledgeStore(tmp_path / "rev.db")
    store.init_schema()
    store.create_tender(Tender(tender_id="t-200", title="Addendum Test"))

    parser = DocumentIntakeParser()
    docs = parser.ingest_package(
        tender_id="t-200",
        files=[
            {"path": base_spec, "doc_role": "tender_spec"},
            {"path": addendum, "doc_role": "addendum"},
        ],
        store=store,
    )
    base_doc, add_doc = docs[0], docs[1]

    clause_42_chunks = [c for c in base_doc.chunks if "4.2" in c.text]
    clause_43_chunks = [c for c in base_doc.chunks if "4.3" in c.text]
    assert len(clause_42_chunks) == 1
    assert clause_42_chunks[0].is_superseded is True
    assert clause_42_chunks[0].superseded_by == add_doc.document.doc_version_id

    assert len(clause_43_chunks) == 1
    assert clause_43_chunks[0].is_superseded is False

    # Whole-document revision supersession (Rev A -> Rev B with same doc_role)
    store.create_tender(Tender(tender_id="t-201", title="Revision Test"))
    rev_b_spec = tmp_path / "spec_rev_b.txt"
    rev_b_spec.write_text(
        "Technical Specification Rev B\nIssue Date: 2026-05-20\nUpdated full spec.\n",
        encoding="utf-8",
    )
    docs_rev = parser.ingest_package(
        tender_id="t-201",
        files=[
            {"path": base_spec, "doc_role": "tender_spec_full"},
            {"path": rev_b_spec, "doc_role": "tender_spec_full"},
        ],
        store=store,
    )
    assert docs_rev[0].document.is_superseded is True
    assert store.get_document(docs_rev[0].document.doc_version_id).is_superseded is True
    assert docs_rev[1].document.is_superseded is False


def test_low_quality_scanned_garbled_and_broken_table_flags(tmp_path: Path) -> None:
    # 1. Scanned image-only page in PDF
    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(_build_minimal_pdf([[]], image_only_pages={1}))

    parser = DocumentIntakeParser()
    parsed_scanned = parser.parse_file(scanned_pdf, tender_id="t-300", doc_role="vendor_bid")
    rep_scanned: PageQualityReport = parsed_scanned.quality_reports[0]
    assert rep_scanned.visual_review_required is True
    assert QualityFlag.SCANNED_IMAGE_ONLY.value in rep_scanned.flags
    assert QualityFlag.LOW_TEXT_DENSITY.value in rep_scanned.flags

    # 2. Garbled OCR text
    garbled_text = "Page 1 " + ("\ufffd" * 30) + " normal words here for length"
    rep_garbled = assess_page_quality(1, garbled_text, expected_page_number=1)
    assert rep_garbled.visual_review_required is True
    assert QualityFlag.GARBLED_OCR_TEXT.value in rep_garbled.flags

    # 3. Broken table
    rep_broken = assess_page_quality(
        1,
        "Page 1\nValid text content with sufficient length to avoid low density flag.",
        expected_page_number=1,
        has_broken_table=True,
    )
    assert rep_broken.visual_review_required is True
    assert QualityFlag.BROKEN_TABLE.value in rep_broken.flags


def test_plain_text_pagination_and_intake_errors(tmp_path: Path) -> None:
    md_path = tmp_path / "bid_notes.md"
    md_path.write_text(
        "Page 1: Executive Summary\n--- Page 2 ---\nPage 2: Commercial Terms",
        encoding="utf-8",
    )

    parser = DocumentIntakeParser()
    parsed = parser.parse_file(md_path, tender_id="t-400", doc_role="vendor_bid")
    assert len(parsed.pages) == 2
    assert "Executive Summary" in parsed.pages[0].text_content
    assert "Commercial Terms" in parsed.pages[1].text_content

    with pytest.raises(DocumentIntakeError):
        parser.parse_file(tmp_path / "does_not_exist.pdf", tender_id="t-400", doc_role="tender_spec")

    unsupported = tmp_path / "archive.zip"
    unsupported.write_bytes(b"PK\x03\x04")
    with pytest.raises(DocumentIntakeError):
        parser.parse_file(unsupported, tender_id="t-400", doc_role="tender_spec")
