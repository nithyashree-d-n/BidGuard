"""Table extraction and context binding for BidGuard document intake."""

from __future__ import annotations

import re
from pydantic import BaseModel, Field

_HEADER_UNIT_RE = re.compile(
    r"[\(\[]\s*([A-Za-z%₹$€£°Ω][A-Za-z0-9_/%.\-\s]{0,15}?)\s*[\)\]]\s*$"
)
_VALUE_SUFFIX_UNIT_RE = re.compile(
    r"^[-+]?\d[\d,]*(?:\.\d+)?\s*"
    r"(kV|MVA|kVA|MW|kW|VA|Hz|INR|USD|EUR|GBP|Rs\.?|Nos\.?|nos\.?|pcs|units?|"
    r"kg|MT|tonnes?|tons?|m|km|mm|cm|days?|weeks?|months?|years?|%|A|V|W|Ω|ohms?)\b",
    re.IGNORECASE,
)
_VALUE_PREFIX_UNIT_RE = re.compile(
    r"^(INR|USD|EUR|GBP|Rs\.?|₹|\$|€|£)\s*[-+]?\d[\d,]*(?:\.\d+)?",
    re.IGNORECASE,
)
_MARKDOWN_SEP_RE = re.compile(r"^[\s|:\-]+$")
_MULTI_SPACE_TAB_SPLIT_RE = re.compile(r"\t+|\s{2,}")


class BoundTableCell(BaseModel):
    """Single table cell bound to its row header, column header, and unit."""

    row_header: str
    column_header: str
    cell_value: str
    unit: str | None = None
    page_number: int
    row_index: int
    col_index: int


class BoundTable(BaseModel):
    """Structured table extracted from a document page with header/unit bindings."""

    table_index: int
    page_number: int
    headers: list[str]
    cells: list[BoundTableCell]
    is_broken: bool = False
    units_detected: list[str] = Field(default_factory=list)


def _extract_header_unit(header: str) -> str | None:
    match = _HEADER_UNIT_RE.search(header.strip())
    if not match:
        return None
    unit = match.group(1).strip()
    return unit or None


def _extract_value_unit(value: str) -> str | None:
    cleaned = value.strip()
    if not cleaned:
        return None
    suffix_match = _VALUE_SUFFIX_UNIT_RE.match(cleaned)
    if suffix_match:
        return suffix_match.group(1).rstrip(".")
    prefix_match = _VALUE_PREFIX_UNIT_RE.match(cleaned)
    if prefix_match:
        token = prefix_match.group(1).rstrip(".")
        return "INR" if token == "₹" else token
    return None


def bind_table(
    raw_rows: list[list[str | None]],
    page_number: int,
    table_index: int = 0,
) -> BoundTable:
    """Bind raw table rows into a BoundTable with row/column headers and units."""
    if not raw_rows:
        return BoundTable(
            table_index=table_index,
            page_number=page_number,
            headers=[],
            cells=[],
            is_broken=True,
            units_detected=[],
        )

    headers = [(cell or "").strip() for cell in raw_rows[0]]
    expected_cols = len(headers)
    is_broken = expected_cols == 0 or any(h == "" for h in headers)

    header_units: list[str | None] = [_extract_header_unit(h) for h in headers]
    units_seen: list[str] = []
    for unit in header_units:
        if unit and unit not in units_seen:
            units_seen.append(unit)

    cells: list[BoundTableCell] = []
    for row_index, raw_row in enumerate(raw_rows[1:], start=1):
        if len(raw_row) != expected_cols:
            is_broken = True
        row_header = (raw_row[0] or "").strip() if raw_row else ""
        for col_index, raw_val in enumerate(raw_row):
            cell_value = (raw_val or "").strip()
            column_header = (
                headers[col_index] if col_index < expected_cols else f"col_{col_index}"
            )
            value_unit = _extract_value_unit(cell_value)
            header_unit = header_units[col_index] if col_index < expected_cols else None
            unit = value_unit or header_unit
            if unit and unit not in units_seen:
                units_seen.append(unit)
            cells.append(
                BoundTableCell(
                    row_header=row_header,
                    column_header=column_header,
                    cell_value=cell_value,
                    unit=unit,
                    page_number=page_number,
                    row_index=row_index,
                    col_index=col_index,
                )
            )

    return BoundTable(
        table_index=table_index,
        page_number=page_number,
        headers=headers,
        cells=cells,
        is_broken=is_broken,
        units_detected=units_seen,
    )


def _split_pipe_row(line: str) -> list[str | None]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [part.strip() for part in stripped.split("|")]


def _is_pipe_row(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and len(stripped) > 1


def _is_separator_line(line: str) -> bool:
    return bool(_MARKDOWN_SEP_RE.match(line.strip()))


def _split_aligned_row(line: str) -> list[str | None] | None:
    stripped = line.strip()
    if not stripped or _is_separator_line(stripped) or _is_pipe_row(stripped):
        return None
    parts = [p.strip() for p in _MULTI_SPACE_TAB_SPLIT_RE.split(stripped)]
    if len(parts) < 2:
        return None
    return parts


def extract_text_tables(text: str, page_number: int) -> list[BoundTable]:
    """Extract pipe-delimited or multi-space/tab-aligned tables from page text."""
    lines = text.splitlines()
    tables: list[BoundTable] = []
    table_index = 0
    idx = 0

    while idx < len(lines):
        line = lines[idx]

        # 1. Pipe-delimited table block
        if _is_pipe_row(line):
            raw_rows: list[list[str | None]] = []
            while idx < len(lines) and _is_pipe_row(lines[idx]):
                if not _is_separator_line(lines[idx]):
                    raw_rows.append(_split_pipe_row(lines[idx]))
                idx += 1
            if len(raw_rows) >= 2:
                tables.append(
                    bind_table(raw_rows, page_number=page_number, table_index=table_index)
                )
                table_index += 1
            continue

        # 2. Multi-space or tab-aligned table block
        aligned_first = _split_aligned_row(line)
        if aligned_first is not None:
            raw_rows = [aligned_first]
            j = idx + 1
            while j < len(lines):
                if _is_separator_line(lines[j]):
                    j += 1
                    continue
                next_row = _split_aligned_row(lines[j])
                if next_row is None:
                    break
                raw_rows.append(next_row)
                j += 1
            if len(raw_rows) >= 2:
                tables.append(
                    bind_table(raw_rows, page_number=page_number, table_index=table_index)
                )
                table_index += 1
                idx = j
                continue

        idx += 1

    return tables


def locate_row(page_text: str, values: list[str]) -> tuple[int, int]:
    """Find a table row's exact (start, end) span in the page text.

    Falls back to the line holding the row's first cell, then to an empty span.
    """
    words = [w for v in values for w in v.split()]
    if not words:
        return 0, 0
    match = re.search(r"[\s|]*".join(re.escape(w) for w in words), page_text)
    if match is None:
        first = next(v for v in values if v.strip()).split()
        match = re.search(r"\s+".join(re.escape(w) for w in first) + r"[^\n]*", page_text)
    return match.span() if match else (0, 0)


def row_citation(
    page_text: str, values: list[str], fallback: str
) -> tuple[int, int, str]:
    """Return (char_start, char_end, quote) pointing at a table row in its page."""
    start, end = locate_row(page_text, values)
    return (start, end, page_text[start:end]) if end > start else (0, 0, fallback)
