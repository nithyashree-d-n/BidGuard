"""Page-level document quality assessment and visual-review gating."""

from __future__ import annotations

import re
import unicodedata
from enum import Enum

from pydantic import BaseModel, Field


class QualityFlag(str, Enum):
    """Quality defect flags raised during page-level intake assessment."""

    LOW_TEXT_DENSITY = "LOW_TEXT_DENSITY"
    GARBLED_OCR_TEXT = "GARBLED_OCR_TEXT"
    BROKEN_TABLE = "BROKEN_TABLE"
    READING_ORDER_ANOMALY = "READING_ORDER_ANOMALY"
    MISSING_PAGE_NUMBER = "MISSING_PAGE_NUMBER"
    SCANNED_IMAGE_ONLY = "SCANNED_IMAGE_ONLY"


class PageQualityReport(BaseModel):
    """Per-page quality metrics, defect flags, and visual-review decision."""

    page_number: int
    char_count: int
    text_density: float
    garbled_ratio: float
    quality_score: float
    flags: list[str] = Field(default_factory=list)
    visual_review_required: bool = False


_SEVERE_FLAGS = {
    QualityFlag.SCANNED_IMAGE_ONLY.value,
    QualityFlag.LOW_TEXT_DENSITY.value,
    QualityFlag.GARBLED_OCR_TEXT.value,
    QualityFlag.BROKEN_TABLE.value,
    QualityFlag.READING_ORDER_ANOMALY.value,
}


def _is_garbled_char(ch: str) -> bool:
    """Return True if a character looks like OCR noise, replacement, or control junk."""
    if ch == "\ufffd":
        return True
    if ch in "\n\r\t\f ":
        return False
    cat = unicodedata.category(ch)
    if cat in {"Cc", "Cs", "Co", "Cn"}:
        return True
    if cat in {"So", "Sk"}:
        return True
    return False


def _has_page_number_marker(text: str, expected_page: int) -> bool:
    """Check whether extracted page text contains a marker matching expected_page."""
    p = str(expected_page)
    patterns = (
        rf"\b(?:page|pg\.?|p\.?)\s*{re.escape(p)}\b",
        rf"^\s*[-–—]?\s*{re.escape(p)}\s*[-–—]?\s*$",
    )
    return any(re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE) for pat in patterns)


def assess_page_quality(
    page_number: int,
    text: str,
    *,
    expected_page_number: int | None = None,
    has_broken_table: bool = False,
    has_reading_order_anomaly: bool = False,
    image_only: bool = False,
) -> PageQualityReport:
    """Assess extracted page text quality and determine if visual review is required."""
    stripped = text.strip()
    char_count = len(stripped)
    text_density = round(min(1.0, char_count / 1000.0), 4)

    if char_count > 0:
        garbled_count = sum(1 for ch in stripped if _is_garbled_char(ch))
        garbled_ratio = round(garbled_count / char_count, 4)
    else:
        garbled_ratio = 0.0

    flags: list[str] = []
    score = 1.0

    if image_only:
        flags.append(QualityFlag.SCANNED_IMAGE_ONLY.value)
        score -= 0.65

    if char_count < 40:
        flags.append(QualityFlag.LOW_TEXT_DENSITY.value)
        score -= 0.55 if char_count == 0 else 0.45

    if garbled_ratio > 0.15:
        flags.append(QualityFlag.GARBLED_OCR_TEXT.value)
        score -= min(0.70, max(0.35, garbled_ratio * 1.5))

    if has_broken_table:
        flags.append(QualityFlag.BROKEN_TABLE.value)
        score -= 0.25

    if has_reading_order_anomaly:
        flags.append(QualityFlag.READING_ORDER_ANOMALY.value)
        score -= 0.25

    if expected_page_number is not None and not _has_page_number_marker(text, expected_page_number):
        flags.append(QualityFlag.MISSING_PAGE_NUMBER.value)
        score -= 0.05

    quality_score = round(max(0.0, min(1.0, score)), 4)
    visual_review_required = any(flag in _SEVERE_FLAGS for flag in flags) or quality_score < 0.65

    return PageQualityReport(
        page_number=page_number,
        char_count=char_count,
        text_density=text_density,
        garbled_ratio=garbled_ratio,
        quality_score=quality_score,
        flags=flags,
        visual_review_required=visual_review_required,
    )
