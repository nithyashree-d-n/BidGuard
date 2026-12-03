"""Revision, addendum, issue-date, and clause-supersession detection."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field


class RevisionInfo(BaseModel):
    """Structured revision and addendum metadata extracted from a document."""

    revision_label: str | None = None
    addendum_number: int | None = None
    issue_date: str | None = None
    is_addendum: bool = False
    supersedes_clauses: list[str] = Field(default_factory=list)
    clause_replacements: dict[str, str] = Field(default_factory=dict)


_REV_TOKEN = r"(?-i:[A-Z])\d*(?:\.\d+)?|\d+(?:\.\d+)?(?!\s*%)"
_REV_PATTERNS = (
    # "Rev A", "Rev. 2", "Revision: B", "Revision No. 3" - a separator is mandatory,
    # so words such as "revenue" or "review" never match.
    re.compile(
        rf"\bRev(?:ision)?(?:\.\s*|\s*[:#_-]\s*|\s+)(?:No\.?\s*)?({_REV_TOKEN})\b(?!\s*%)",
        re.IGNORECASE,
    ),
    # Compact/file-name forms: "RevA", "_rev2", "rev_a".
    re.compile(r"(?:^|[_\-\s])Rev[_\-]?([A-Z]|\d+)(?=[_\-\s.]|$)", re.IGNORECASE),
)

_ADDENDUM_PATTERN = re.compile(
    r"\b(?:Addendum|Corrigendum)\s*(?:No\.?|#|:|-|_)?\s*(\d+)\b",
    re.IGNORECASE,
)

_ADDENDUM_KEYWORD_PATTERN = re.compile(r"\b(?:addendum|corrigendum)\b", re.IGNORECASE)

_DATE_CONTEXT_PATTERN = re.compile(
    r"(?:issue\s*date|issued(?:\s+on)?|dated|date)\s*[:\-]?\s*"
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{1,2}[-\s][A-Za-z]{3,9}[-\s]\d{4})",
    re.IGNORECASE,
)

_DATE_BARE_PATTERN = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|\d{1,2}-[A-Za-z]{3,9}-\d{4})\b"
)

_SUPERSESSION_PATTERNS = (
    re.compile(
        r"\b(?:supersedes?|replaces?|amends?|modifies?|modif(?:y|ied))\s+"
        r"(?:clause|section|item|para(?:graph)?)\s*([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*(?:\([a-zA-Z0-9]+\))?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:clause|section|item|para(?:graph)?)\s*"
        r"([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*(?:\([a-zA-Z0-9]+\))?)\s+"
        r"(?:is|are|stands?)\s+(?:hereby\s+)?(?:superseded|replaced|amended|modified)\b",
        re.IGNORECASE,
    ),
)


def _extract_sentence(text: str, start: int, end: int) -> str:
    """Return the line or sentence surrounding a regex match span."""
    line_start = text.rfind("\n", 0, start)
    line_start = 0 if line_start == -1 else line_start + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end == -1 else line_end
    return text[line_start:line_end].strip()


def detect_revision_metadata(text: str, filename: str = "") -> RevisionInfo:
    """Detect revision labels, addendum numbers, issue dates, and superseded clauses."""
    combined = f"{filename}\n{text}" if filename else text

    revision_label: str | None = None
    for source in (text, filename):
        if not source:
            continue
        for pat in _REV_PATTERNS:
            m = pat.search(source)
            if m:
                token = m.group(1).upper() if len(m.group(1)) <= 2 and m.group(1).isalpha() else m.group(1)
                prefix = "Revision" if m.group(0).lower().startswith("revision") else "Rev"
                revision_label = f"{prefix} {token}"
                break
        if revision_label:
            break

    addendum_number: int | None = None
    is_addendum = False
    for source in (text, filename):
        if not source:
            continue
        m = _ADDENDUM_PATTERN.search(source)
        if m:
            addendum_number = int(m.group(1))
            is_addendum = True
            break
    if not is_addendum and _ADDENDUM_KEYWORD_PATTERN.search(combined):
        is_addendum = True

    issue_date: str | None = None
    m_ctx = _DATE_CONTEXT_PATTERN.search(combined)
    if m_ctx:
        issue_date = m_ctx.group(1).strip()
    else:
        m_bare = _DATE_BARE_PATTERN.search(combined)
        if m_bare:
            issue_date = m_bare.group(1).strip()

    supersedes_clauses: list[str] = []
    clause_replacements: dict[str, str] = {}
    seen: set[str] = set()

    for pat in _SUPERSESSION_PATTERNS:
        for m in pat.finditer(text):
            clause_id = m.group(1).rstrip(".,;:")
            if clause_id not in seen:
                seen.add(clause_id)
                supersedes_clauses.append(clause_id)
            if clause_id not in clause_replacements:
                clause_replacements[clause_id] = _extract_sentence(text, m.start(), m.end())

    return RevisionInfo(
        revision_label=revision_label,
        addendum_number=addendum_number,
        issue_date=issue_date,
        is_addendum=is_addendum,
        supersedes_clauses=supersedes_clauses,
        clause_replacements=clause_replacements,
    )
