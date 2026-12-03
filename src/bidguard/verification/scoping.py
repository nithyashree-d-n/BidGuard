"""Item-code scoping: keeps text about one requirement/scope item away from another."""

from __future__ import annotations

import re
from collections.abc import Sequence

from bidguard.verification.retriever import HybridRetriever, RetrievedPassage


def code_pattern(code: str) -> str:
    """Regex for a whole code: 'SC-1' matches neither 'SC-10' nor 'SC-1-A'."""
    return (
        rf"(?<![A-Za-z0-9])(?<![A-Za-z0-9]-){re.escape(code.strip())}"
        rf"(?![A-Za-z0-9]|-[A-Za-z0-9])"
    )


def contains_code(text: str, code: str) -> bool:
    if not code or not code.strip():
        return False
    return bool(re.search(code_pattern(code), text, re.IGNORECASE))


class ScopedRetriever:
    """Narrows passages to the parts that are not labelled with another item's code."""

    def __init__(
        self, inner: HybridRetriever, target_code: str, all_codes: Sequence[str]
    ) -> None:
        self._inner = inner
        self.vendor_id = inner.vendor_id
        self._target = target_code.strip()
        codes = {c.strip() for c in all_codes if c.strip()}
        self._others = [c for c in codes if c.lower() != self._target.lower()]
        labels = [code_pattern(c) for c in codes | ({self._target} if self._target else set())]
        # A code at the start of a line (optionally bulleted/piped) opens a new segment.
        self._label_re = (
            re.compile(rf"^[ \t|*•\-\[(]*(?:\d+[.)]\s*)?(?:{'|'.join(labels)})", re.I | re.M)
            if labels
            else None
        )

    def _segments(self, passage: RetrievedPassage) -> list[RetrievedPassage]:
        text = passage.text
        starts = [m.start() for m in self._label_re.finditer(text)] if self._label_re else []
        if len(starts) == 0 or starts == [0]:
            return [passage]
        bounds = sorted({0, *starts, len(text)})
        out: list[RetrievedPassage] = []
        for begin, end in zip(bounds, bounds[1:]):
            raw = text[begin:end]
            body = raw.strip()
            if not body:
                continue
            offset = begin + len(raw) - len(raw.lstrip())
            out.append(
                passage.model_copy(
                    update={
                        "text": body,
                        "char_start": passage.char_start + offset,
                        "char_end": passage.char_start + offset + len(body),
                    }
                )
            )
        return out

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedPassage]:
        own: list[RetrievedPassage] = []
        uncoded: list[RetrievedPassage] = []
        for passage in self._inner.retrieve(query, top_k=max(top_k * 10, 50)):
            for seg in self._segments(passage):
                if contains_code(seg.text, self._target):
                    own.append(seg)
                elif not any(contains_code(seg.text, c) for c in self._others):
                    uncoded.append(seg)
        # Explicitly labelled statements come first so they can never be crowded out.
        return (own + uncoded)[:top_k]
