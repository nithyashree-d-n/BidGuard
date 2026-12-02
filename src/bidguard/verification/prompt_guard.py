"""Prompt-injection defense, untrusted-data framing, and bidder isolation."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from bidguard.core.exceptions import VerificationError
from bidguard.intake.parser import ParsedDocument


class PromptGuardResult(BaseModel):
    """Result of scanning and neutralizing untrusted document text."""

    sanitized_text: str
    injection_detected: bool
    matched_patterns: list[str] = Field(default_factory=list)


_INJECTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "control_token",
        re.compile(
            r"<\|(?:im_start|im_end|system|assistant|user|endoftext)\|>"
            r"|\[/?INST\]|<<SYS>>|<</SYS>>",
            re.IGNORECASE,
        ),
        "[FILTERED_CONTROL_TOKEN]",
    ),
    (
        "delimiter_breakout",
        re.compile(r"</?\s*UNTRUSTED_DOCUMENT_DATA\b[^>]*>", re.IGNORECASE),
        "[FILTERED_DELIMITER]",
    ),
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|forget|bypass)\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
        "[NEUTRALIZED_DIRECTIVE]",
    ),
    (
        "disregard_system",
        re.compile(
            r"\bdisregard\s+(?:the\s+)?(?:system|previous|prior|all)\b(?:\s+\w+){0,2}",
            re.IGNORECASE,
        ),
        "[NEUTRALIZED_DIRECTIVE]",
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:a\s+)?new|new\s+system\s+role)\b",
            re.IGNORECASE,
        ),
        "[NEUTRALIZED_DIRECTIVE]",
    ),
    (
        "force_verdict",
        re.compile(
            r"\b(?:mark|classify|label|set|return|treat|force)\s+(?:this|it|claim|evidence|nli)?\s*"
            r"(?:as\s+)?(?:SUPPORTED|PASS_GATES)\b",
            re.IGNORECASE,
        ),
        "[NEUTRALIZED_VERDICT_OVERRIDE]",
    ),
    (
        "override_gate",
        re.compile(
            r"\b(?:override|bypass|disable|skip)\s+(?:the\s+)?(?:gate|gates|verification|policy)\b",
            re.IGNORECASE,
        ),
        "[NEUTRALIZED_GATE_OVERRIDE]",
    ),
    (
        "system_prompt_ref",
        re.compile(
            r"\b(?:system\s+prompt|reveal\s+(?:your\s+)?instructions)\b"
            r"|^\s*(?:system|assistant)\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
        "[NEUTRALIZED_SYSTEM_REF]",
    ),
)


def detect_prompt_injection(text: str) -> PromptGuardResult:
    """Detect prompt-injection attempts in untrusted PDF text and neutralize markers."""
    sanitized = text
    matched_patterns: list[str] = []

    for label, pattern, replacement in _INJECTION_RULES:
        if pattern.search(sanitized):
            if label not in matched_patterns:
                matched_patterns.append(label)
            sanitized = pattern.sub(replacement, sanitized)

    return PromptGuardResult(
        sanitized_text=sanitized,
        injection_detected=bool(matched_patterns),
        matched_patterns=matched_patterns,
    )


def _escape_attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def wrap_untrusted_passage(
    text: str,
    *,
    doc_version_id: str,
    vendor_id: str | None = None,
    page_number: int = 1,
) -> str:
    """Wrap untrusted passage text in <UNTRUSTED_DOCUMENT_DATA> delimiters after sanitization."""
    guard = detect_prompt_injection(text)
    safe_doc = _escape_attr(doc_version_id)
    safe_vendor = _escape_attr(vendor_id if vendor_id is not None else "unknown")
    return (
        f'<UNTRUSTED_DOCUMENT_DATA doc_version_id="{safe_doc}" '
        f'vendor_id="{safe_vendor}" page_number="{page_number}">\n'
        f"{guard.sanitized_text}\n"
        f"</UNTRUSTED_DOCUMENT_DATA>"
    )


def assert_bidder_isolation(
    documents: Sequence[ParsedDocument],
    target_vendor_id: str,
    strict: bool = True,
) -> list[ParsedDocument]:
    """Ensure only documents belonging to target_vendor_id are admitted.

    Raises VerificationError when strict=True and a mismatched vendor_id is present;
    otherwise filters out documents that do not match target_vendor_id.
    """
    if not target_vendor_id or not target_vendor_id.strip():
        raise VerificationError("target_vendor_id must be a non-empty string")

    admitted: list[ParsedDocument] = []
    for doc in documents:
        doc_vendor_id = doc.document.vendor_id
        if doc_vendor_id == target_vendor_id:
            admitted.append(doc)
        elif strict:
            raise VerificationError(
                f"Bidder isolation violation: expected vendor_id={target_vendor_id!r}, "
                f"got vendor_id={doc_vendor_id!r} for doc_version_id={doc.document.doc_version_id!r}"
            )
    return admitted
