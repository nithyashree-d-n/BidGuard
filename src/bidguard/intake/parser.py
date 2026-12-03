"""Document intake parser for PDF and plain-text procurement packages."""

from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from bidguard.core.exceptions import DocumentIntakeError
from bidguard.core.hashing import sha256_file
from bidguard.intake.quality_gate import PageQualityReport, assess_page_quality
from bidguard.intake.revision import RevisionInfo, detect_revision_metadata
from bidguard.intake.table_binder import (
    BoundTable,
    bind_table,
    extract_text_tables,
    locate_row,
)
from bidguard.knowledge.models import DocPage, DocumentRecord
from bidguard.knowledge.store import KnowledgeStore

try:
    import pdfplumber
except ImportError:  # pragma: no cover - optional in offline environments
    pdfplumber = None  # type: ignore[assignment]

_SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
_PAGE_MARKER_RE = re.compile(
    r"^\s*(?:---|===|\[\[)\s*Page\s+\d+\s*(?:---|===|\]\])\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Pure-Python PDF 1.x parsing patterns
_PDF_OBJ_RE = re.compile(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj", re.DOTALL)
_PDF_STREAM_RE = re.compile(rb"<<(.*?)>>\s*stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_PDF_PAGE_TYPE_RE = re.compile(rb"/Type\s*/Page(?![a-zA-Z])")
_PDF_CONTENTS_SINGLE_RE = re.compile(rb"/Contents\s+(\d+)\s+\d+\s+R")
_PDF_CONTENTS_ARRAY_RE = re.compile(rb"/Contents\s*\[(.*?)\]", re.DOTALL)
_PDF_REF_RE = re.compile(rb"(\d+)\s+\d+\s+R")
_PDF_BT_ET_RE = re.compile(r"BT\b(.*?)\bET", re.DOTALL)
_PDF_TM_RE = re.compile(
    r"([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+"
    r"([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+Tm"
)
_PDF_TD_RE = re.compile(r"([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+T[dD]")
_PDF_TJ_SINGLE_RE = re.compile(r"\((?:\\.|[^\\()])*\)\s*Tj")
_PDF_TJ_ARRAY_RE = re.compile(r"\[(.*?)\]\s*TJ", re.DOTALL)
_PDF_STRING_TOKEN_RE = re.compile(r"\((?:\\.|[^\\()])*\)")
_PDF_DO_OP_RE = re.compile(rb"(?:^|[\s\[\]/()])/[A-Za-z0-9_.-]+\s+Do(?:\s|$)")


class ParsedChunk(BaseModel):
    """Granular text or table chunk with exact page and character-span provenance."""

    chunk_id: str
    doc_version_id: str
    page_number: int
    char_start: int
    char_end: int
    bbox: list[float] | None = None
    text: str
    chunk_type: str = "text"
    is_superseded: bool = False
    superseded_by: str | None = None
    table_data: BoundTable | None = None


class ParsedDocument(BaseModel):
    """Complete parsed representation of an ingested procurement document."""

    document: DocumentRecord
    revision: RevisionInfo
    pages: list[DocPage]
    quality_reports: list[PageQualityReport]
    tables: list[BoundTable]
    chunks: list[ParsedChunk]
    parser_version: str
    ocr_engine: str | None = None


def _unescape_pdf_string(raw: str) -> str:
    """Decode a PDF literal string '(...)' into Python text."""
    inner = raw[1:-1] if raw.startswith("(") and raw.endswith(")") else raw
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        i += 1
        if i >= n:
            break
        esc = inner[i]
        if esc == "n":
            out.append("\n")
            i += 1
        elif esc == "r":
            out.append("\r")
            i += 1
        elif esc == "t":
            out.append("\t")
            i += 1
        elif esc == "b":
            out.append("\b")
            i += 1
        elif esc == "f":
            out.append("\f")
            i += 1
        elif esc in ("\\", "(", ")"):
            out.append(esc)
            i += 1
        elif esc in ("\r", "\n"):
            if esc == "\r" and i + 1 < n and inner[i + 1] == "\n":
                i += 2
            else:
                i += 1
        elif "0" <= esc <= "7":
            oct_digits = esc
            i += 1
            for _ in range(2):
                if i < n and "0" <= inner[i] <= "7":
                    oct_digits += inner[i]
                    i += 1
                else:
                    break
            out.append(chr(int(oct_digits, 8)))
        else:
            out.append(esc)
            i += 1
    return "".join(out)


def _decode_pdf_stream(obj_bytes: bytes) -> str:
    """Extract and optionally zlib-decompress a PDF stream object."""
    m = _PDF_STREAM_RE.search(obj_bytes)
    if not m:
        return ""
    header, raw_stream = m.group(1), m.group(2)
    data = raw_stream
    if b"/FlateDecode" in header:
        try:
            data = zlib.decompress(raw_stream)
        except zlib.error:
            try:
                data = zlib.decompress(raw_stream.rstrip(b"\r\n"))
            except zlib.error:
                return ""
    return data.decode("latin-1", errors="replace")


def _parse_bt_et_stream(stream_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse PDF BT..ET text blocks into page text and positioned spans."""
    spans: list[dict[str, Any]] = []
    lines_by_y: list[tuple[float, float, str]] = []

    for bt_match in _PDF_BT_ET_RE.finditer(stream_text):
        block = bt_match.group(1)
        x, y = 0.0, 0.0
        # Walk operators in order inside the BT..ET block
        token_re = re.compile(
            r"(?P<tm>" + _PDF_TM_RE.pattern + r")"
            r"|(?P<td>" + _PDF_TD_RE.pattern + r")"
            r"|(?P<tstar>\bT\*)"
            r"|(?P<tj>" + _PDF_TJ_SINGLE_RE.pattern + r")"
            r"|(?P<TJ>" + _PDF_TJ_ARRAY_RE.pattern + r")",
            re.DOTALL,
        )
        for tok in token_re.finditer(block):
            if tok.group("tm"):
                m = _PDF_TM_RE.match(tok.group("tm"))
                if m:
                    x = float(m.group(5))
                    y = float(m.group(6))
            elif tok.group("td"):
                m = _PDF_TD_RE.match(tok.group("td"))
                if m:
                    x += float(m.group(1))
                    y += float(m.group(2))
            elif tok.group("tstar"):
                y -= 14.0
            elif tok.group("tj"):
                m = _PDF_STRING_TOKEN_RE.search(tok.group("tj"))
                if m:
                    txt = _unescape_pdf_string(m.group(0))
                    if txt:
                        lines_by_y.append((y, x, txt))
            elif tok.group("TJ"):
                arr_content = tok.group("TJ")
                parts = [
                    _unescape_pdf_string(sm.group(0))
                    for sm in _PDF_STRING_TOKEN_RE.finditer(arr_content)
                ]
                txt = "".join(parts)
                if txt:
                    lines_by_y.append((y, x, txt))

    if not lines_by_y:
        return "", []

    # Group spans that share roughly the same y coordinate into lines
    # (preserving PDF stream order when y values are distinct or decreasing)
    page_parts: list[str] = []
    cursor = 0
    prev_y: float | None = None
    for idx, (cur_y, cur_x, txt) in enumerate(lines_by_y):
        if idx > 0:
            if prev_y is not None and abs(cur_y - prev_y) <= 2.0:
                sep = " "
            else:
                sep = "\n"
            page_parts.append(sep)
            cursor += len(sep)
        char_start = cursor
        page_parts.append(txt)
        cursor += len(txt)
        char_end = cursor
        approx_w = max(8.0, len(txt) * 5.5)
        spans.append(
            {
                "char_start": char_start,
                "char_end": char_end,
                "bbox": [round(cur_x, 2), round(cur_y, 2), round(cur_x + approx_w, 2), round(cur_y + 12.0, 2)],
            }
        )
        prev_y = cur_y

    return "".join(page_parts), spans


def _extract_pdf_pages_pure_python(path: Path) -> list[dict[str, Any]]:
    """Pure-Python PDF 1.x page extractor using zlib + regex."""
    raw = path.read_bytes()
    if not raw.lstrip().startswith(b"%PDF-"):
        raise DocumentIntakeError(f"Invalid PDF header in {path}")

    objects: dict[int, bytes] = {}
    for m in _PDF_OBJ_RE.finditer(raw):
        obj_id = int(m.group(1))
        objects[obj_id] = m.group(2)

    page_objs: list[tuple[int, bytes]] = [
        (obj_id, body)
        for obj_id, body in objects.items()
        if _PDF_PAGE_TYPE_RE.search(body)
    ]

    pages: list[dict[str, Any]] = []
    if page_objs:
        for page_num, (_, page_body) in enumerate(page_objs, start=1):
            content_ids: list[int] = []
            single_m = _PDF_CONTENTS_SINGLE_RE.search(page_body)
            if single_m:
                content_ids.append(int(single_m.group(1)))
            else:
                arr_m = _PDF_CONTENTS_ARRAY_RE.search(page_body)
                if arr_m:
                    content_ids.extend(
                        int(ref.group(1)) for ref in _PDF_REF_RE.finditer(arr_m.group(1))
                    )
            stream_texts = [
                _decode_pdf_stream(objects[cid])
                for cid in content_ids
                if cid in objects
            ]
            combined_stream = "\n".join(t for t in stream_texts if t)
            text, spans = _parse_bt_et_stream(combined_stream)
            image_only = not text.strip() and (
                b"/Image" in page_body or b"/XObject" in page_body
            )
            pages.append(
                {
                    "page_number": page_num,
                    "text": text,
                    "spans": spans,
                    "raw_tables": [],
                    "image_only": image_only,
                }
            )
        return pages

    # Fallback: scan all streams if /Page objects were not directly matched
    page_num = 1
    for obj_id in sorted(objects):
        stream_text = _decode_pdf_stream(objects[obj_id])
        if "BT" in stream_text and "ET" in stream_text:
            text, spans = _parse_bt_et_stream(stream_text)
            if text.strip():
                pages.append(
                    {
                        "page_number": page_num,
                        "text": text,
                        "spans": spans,
                        "raw_tables": [],
                        "image_only": False,
                    }
                )
                page_num += 1

    if not pages:
        pages.append(
            {
                "page_number": 1,
                "text": "",
                "spans": [],
                "raw_tables": [],
                "image_only": b"/Image" in raw,
            }
        )
    return pages


def _resolve_pdf_obj(obj: Any) -> Any:
    """Resolve a pdfminer PDFObjRef if needed."""
    while hasattr(obj, "resolve"):
        obj = obj.resolve()
    return obj


def _pdfplumber_page_has_image(page: Any) -> bool:
    """Return True when a pdfplumber page contains image objects or image XObject invocations."""
    if getattr(page, "images", []):
        return True
    page_obj = getattr(page, "page_obj", None)
    if page_obj is None:
        return False

    try:
        resources = _resolve_pdf_obj(getattr(page_obj, "resources", None))
    except Exception:
        resources = None

    has_xobject = False
    if isinstance(resources, dict):
        try:
            xobjects = _resolve_pdf_obj(resources.get("XObject"))
        except Exception:
            xobjects = None
        if isinstance(xobjects, dict) and xobjects:
            has_xobject = True
            for ref in xobjects.values():
                try:
                    resolved = _resolve_pdf_obj(ref)
                except Exception:
                    continue
                attrs = getattr(resolved, "attrs", None)
                if isinstance(attrs, dict):
                    subtype = attrs.get("Subtype")
                    if (
                        str(subtype) in {"/Image", "Image", "/'Image'"}
                        or getattr(subtype, "name", None) == "Image"
                    ):
                        return True

    if has_xobject:
        contents = getattr(page_obj, "contents", None) or []
        for stream in contents:
            try:
                data = stream.get_data()
            except Exception:
                continue
            if isinstance(data, bytes) and _PDF_DO_OP_RE.search(data):
                return True

    return False


def _extract_pdf_pages_pdfplumber(path: Path) -> list[dict[str, Any]]:
    """Extract PDF pages using pdfplumber when installed."""
    pages: list[dict[str, Any]] = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            raw_tables = page.extract_tables() or []
            words = page.extract_words() or []
            spans: list[dict[str, Any]] = []
            cursor = 0
            for w in words:
                w_text = w.get("text", "")
                if not w_text:
                    continue
                idx = text.find(w_text, cursor)
                if idx != -1:
                    spans.append(
                        {
                            "char_start": idx,
                            "char_end": idx + len(w_text),
                            "bbox": [
                                float(w.get("x0", 0.0)),
                                float(w.get("top", 0.0)),
                                float(w.get("x1", 0.0)),
                                float(w.get("bottom", 0.0)),
                            ],
                        }
                    )
                    cursor = idx + len(w_text)
            image_only = not text.strip() and _pdfplumber_page_has_image(page)
            pages.append(
                {
                    "page_number": page_num,
                    "text": text,
                    "spans": spans,
                    "raw_tables": raw_tables,
                    "image_only": image_only,
                }
            )
    return pages


def _extract_text_pages(path: Path) -> list[dict[str, Any]]:
    """Extract paginated pages from .txt, .md, or .csv files."""
    content = path.read_text(encoding="utf-8", errors="replace")
    if "\f" in content:
        raw_pages = content.split("\f")
    elif _PAGE_MARKER_RE.search(content):
        raw_pages = [p for p in _PAGE_MARKER_RE.split(content) if p.strip()]
    else:
        raw_pages = [content]

    if not raw_pages:
        raw_pages = [""]

    return [
        {
            "page_number": idx,
            "text": page_text.strip("\r\n"),
            "spans": [],
            "raw_tables": [],
            "image_only": False,
        }
        for idx, page_text in enumerate(raw_pages, start=1)
    ]


def _merge_bbox(spans: list[dict[str, Any]], char_start: int, char_end: int) -> list[float] | None:
    """Compute enclosing [x0, y0, x1, y1] bbox for spans overlapping [char_start, char_end]."""
    overlapping = [
        s["bbox"]
        for s in spans
        if s["char_end"] > char_start and s["char_start"] < char_end and s.get("bbox")
    ]
    if not overlapping:
        return None
    return [
        min(b[0] for b in overlapping),
        min(b[1] for b in overlapping),
        max(b[2] for b in overlapping),
        max(b[3] for b in overlapping),
    ]


def _split_text_chunks(text: str) -> list[tuple[int, int, str]]:
    """Split page text into paragraph chunks with exact (char_start, char_end, text)."""
    if not text.strip():
        return []
    chunks: list[tuple[int, int, str]] = []
    for m in re.finditer(r"(?:[^\n]|\n(?!\n))+", text):
        raw_segment = m.group(0)
        stripped = raw_segment.strip()
        if not stripped:
            continue
        leading_ws = len(raw_segment) - len(raw_segment.lstrip())
        start = m.start() + leading_ws
        # Each piped table row is its own chunk so one row cannot decide another.
        for part in re.finditer(r"^[ \t]*\|[^\n]*|(?:^(?![ \t]*\|)[^\n]*\n?)+", stripped, re.MULTILINE):
            raw_part = part.group(0)
            body = raw_part.strip()
            if not body:
                continue
            p_start = start + part.start() + len(raw_part) - len(raw_part.lstrip())
            chunks.append((p_start, p_start + len(body), body))
    return chunks


def _revision_rank(rev: RevisionInfo) -> tuple[int, int, str]:
    """Compute a comparable tuple (is_addendum_or_rev, numeric_order, label_or_date) for ordering."""
    add_num = rev.addendum_number or 0
    rev_score = 0
    if rev.revision_label:
        m = re.search(r"([A-Z])$", rev.revision_label.strip(), re.IGNORECASE)
        if m:
            rev_score = ord(m.group(1).upper()) - ord("A") + 1
        else:
            m_num = re.search(r"(\d+)", rev.revision_label)
            if m_num:
                rev_score = int(m_num.group(1))
    date_str = rev.issue_date or ""
    return (add_num, rev_score, date_str)


class DocumentIntakeParser:
    """Ingests PDF and text procurement documents with quality gating and provenance."""

    PARSER_VERSION = "1.0.0"

    def parse_file(
        self,
        path: str | Path,
        tender_id: str,
        doc_role: str,
        vendor_id: str | None = None,
        store: KnowledgeStore | None = None,
    ) -> ParsedDocument:
        """Parse a single PDF or text document and optionally persist it to KnowledgeStore."""
        file_path = Path(path)
        if not file_path.is_file():
            raise DocumentIntakeError(f"Document file not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix not in _SUPPORTED_EXTENSIONS:
            raise DocumentIntakeError(
                f"Unsupported document format '{suffix}' for {file_path.name}"
            )

        file_hash = sha256_file(file_path)
        doc_version_id = f"{tender_id}-{file_hash[:16]}"
        if vendor_id:
            # Two bidders may submit identical files; each keeps its own record.
            doc_version_id += f"-{vendor_id}"

        if suffix == ".pdf":
            if pdfplumber is not None:
                raw_pages = _extract_pdf_pages_pdfplumber(file_path)
            else:
                raw_pages = _extract_pdf_pages_pure_python(file_path)
        else:
            raw_pages = _extract_text_pages(file_path)

        full_text = "\n\n".join(p["text"] for p in raw_pages if p["text"])
        revision = detect_revision_metadata(full_text, filename=file_path.name)

        doc_record = DocumentRecord(
            doc_version_id=doc_version_id,
            tender_id=tender_id,
            vendor_id=vendor_id,
            doc_role=doc_role,
            filename=file_path.name,
            sha256=file_hash,
            parser_version=self.PARSER_VERSION,
            ocr_engine=None,
            revision_label=revision.revision_label,
            issue_date=revision.issue_date,
            is_superseded=False,
        )

        pages: list[DocPage] = []
        quality_reports: list[PageQualityReport] = []
        all_tables: list[BoundTable] = []
        chunks: list[ParsedChunk] = []

        for raw_page in raw_pages:
            page_num: int = raw_page["page_number"]
            page_text: str = raw_page["text"]
            spans: list[dict[str, Any]] = raw_page["spans"]
            raw_tables: list[list[list[str | None]]] = raw_page.get("raw_tables", [])

            page_tables: list[BoundTable] = []
            if raw_tables:
                for t_idx, raw_rows in enumerate(raw_tables):
                    page_tables.append(
                        bind_table(raw_rows, page_number=page_num, table_index=t_idx)
                    )
            else:
                page_tables = extract_text_tables(page_text, page_number=page_num)

            all_tables.extend(page_tables)
            has_broken = any(t.is_broken for t in page_tables)

            report = assess_page_quality(
                page_number=page_num,
                text=page_text,
                expected_page_number=page_num,
                has_broken_table=has_broken,
                image_only=bool(raw_page.get("image_only", False)),
            )
            quality_reports.append(report)

            doc_page = DocPage(
                page_id=f"{doc_version_id}-p{page_num}",
                doc_version_id=doc_version_id,
                page_number=page_num,
                text_content=page_text,
                quality_score=report.quality_score,
                quality_flags=report.flags,
                visual_review_required=report.visual_review_required,
                char_count=report.char_count,
            )
            pages.append(doc_page)

            chunk_idx = 0
            for c_start, c_end, c_text in _split_text_chunks(page_text):
                chunks.append(
                    ParsedChunk(
                        chunk_id=f"{doc_version_id}-p{page_num}-c{chunk_idx}",
                        doc_version_id=doc_version_id,
                        page_number=page_num,
                        char_start=c_start,
                        char_end=c_end,
                        bbox=_merge_bbox(spans, c_start, c_end),
                        text=c_text,
                        chunk_type="text",
                    )
                )
                chunk_idx += 1

            for tbl in page_tables:
                t_start, t_end = locate_row(page_text, tbl.headers)
                chunks.append(
                    ParsedChunk(
                        chunk_id=f"{doc_version_id}-p{page_num}-t{tbl.table_index}",
                        doc_version_id=doc_version_id,
                        page_number=page_num,
                        char_start=t_start,
                        char_end=t_end,
                        bbox=_merge_bbox(spans, t_start, t_end),
                        text=page_text[t_start:t_end],
                        chunk_type="table",
                        table_data=tbl,
                    )
                )

        if store is not None:
            store.add_document(doc_record)
            for page in pages:
                store.add_doc_page(page)

        return ParsedDocument(
            document=doc_record,
            revision=revision,
            pages=pages,
            quality_reports=quality_reports,
            tables=all_tables,
            chunks=chunks,
            parser_version=self.PARSER_VERSION,
            ocr_engine=None,
        )

    def ingest_package(
        self,
        tender_id: str,
        files: list[dict[str, Any]],
        store: KnowledgeStore | None = None,
    ) -> list[ParsedDocument]:
        """Ingest a package of documents and mark superseded documents and chunks."""
        parsed_docs: list[ParsedDocument] = []
        for entry in files:
            doc = self.parse_file(
                path=entry["path"],
                tender_id=tender_id,
                doc_role=entry.get("doc_role", "tender_spec"),
                vendor_id=entry.get("vendor_id"),
                store=store,
            )
            parsed_docs.append(doc)

        # Detect cross-document addenda / revision supersession
        for idx_newer, newer in enumerate(parsed_docs):
            rev_newer = newer.revision
            newer_id = newer.document.doc_version_id
            newer_rank = _revision_rank(rev_newer)
            is_newer_addendum = rev_newer.is_addendum or (
                "addendum" in newer.document.doc_role.lower()
                or "corrigendum" in newer.document.doc_role.lower()
            )

            for idx_older, older in enumerate(parsed_docs):
                if idx_older == idx_newer:
                    continue
                if older.document.vendor_id != newer.document.vendor_id:
                    continue

                older_rank = _revision_rank(older.revision)
                same_role = older.document.doc_role == newer.document.doc_role
                is_older_addendum = older.revision.is_addendum or (
                    "addendum" in older.document.doc_role.lower()
                    or "corrigendum" in older.document.doc_role.lower()
                )

                # 1. Clause-level supersession from addenda / corrigenda
                if rev_newer.supersedes_clauses and (
                    is_newer_addendum or newer_rank > older_rank
                ):
                    for clause_id in rev_newer.supersedes_clauses:
                        clause_pat = re.compile(
                            rf"(?:\bclause\s+|\bsection\s+|\bitem\s+)?\b{re.escape(clause_id)}\b",
                            re.IGNORECASE,
                        )
                        for chunk in older.chunks:
                            if clause_pat.search(chunk.text):
                                chunk.is_superseded = True
                                chunk.superseded_by = newer_id

                # 2. Whole-document supersession when a newer revision replaces an older one
                if same_role and not is_newer_addendum and not is_older_addendum:
                    if newer_rank > older_rank:
                        older.document.is_superseded = True
                        for chunk in older.chunks:
                            chunk.is_superseded = True
                            chunk.superseded_by = newer_id
                        if store is not None:
                            store.mark_document_superseded(
                                older.document.doc_version_id, True
                            )

        return parsed_docs
