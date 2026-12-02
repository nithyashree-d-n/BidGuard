"""Bidder-isolated hybrid BM25 + TF-IDF retriever with exact span provenance."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from bidguard.intake.parser import ParsedChunk, ParsedDocument
from bidguard.verification.prompt_guard import assert_bidder_isolation

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for pure-Python Okapi BM25."""
    return _TOKEN_RE.findall(text.lower())


class RetrievedPassage(BaseModel):
    """Retrieved document chunk with hybrid relevance scores and provenance."""

    chunk_id: str
    doc_version_id: str
    vendor_id: str | None = None
    revision_label: str | None = None
    page_number: int
    char_start: int
    char_end: int
    bbox: list[float] | None = None
    text: str
    bm25_score: float
    semantic_score: float
    hybrid_score: float
    is_superseded: bool = False
    visual_review_required: bool = False
    quality_flags: list[str] = Field(default_factory=list)


@dataclass(slots=True)
class _IndexedChunk:
    chunk: ParsedChunk
    doc_version_id: str
    vendor_id: str | None
    revision_label: str | None
    is_superseded: bool
    visual_review_required: bool
    quality_flags: list[str]
    tokens: list[str]
    term_freqs: Counter[str]


class HybridRetriever:
    """Hybrid Okapi BM25 + TF-IDF cosine retriever with strict bidder isolation."""

    def __init__(
        self,
        documents: Sequence[ParsedDocument],
        vendor_id: str | None = None,
        exclude_superseded: bool = True,
        *,
        bm25_weight: float = 0.5,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if vendor_id is not None:
            isolated_docs = assert_bidder_isolation(documents, vendor_id, strict=True)
        else:
            isolated_docs = list(documents)

        self.vendor_id = vendor_id
        self.exclude_superseded = exclude_superseded
        self.bm25_weight = max(0.0, min(1.0, bm25_weight))
        self.k1 = k1
        self.b = b

        self._items: list[_IndexedChunk] = []
        for parsed_doc in isolated_docs:
            if exclude_superseded and parsed_doc.document.is_superseded:
                continue

            quality_by_page: dict[int, tuple[bool, list[str]]] = {}
            for page in parsed_doc.pages:
                quality_by_page[page.page_number] = (
                    page.visual_review_required,
                    list(page.quality_flags),
                )
            for report in parsed_doc.quality_reports:
                prev_review, prev_flags = quality_by_page.get(report.page_number, (False, []))
                merged_flags = list(dict.fromkeys([*prev_flags, *report.flags]))
                quality_by_page[report.page_number] = (
                    prev_review or report.visual_review_required,
                    merged_flags,
                )

            rev_label = parsed_doc.revision.revision_label or parsed_doc.document.revision_label
            for chunk in parsed_doc.chunks:
                chunk_superseded = chunk.is_superseded or parsed_doc.document.is_superseded
                if exclude_superseded and chunk_superseded:
                    continue
                visual_req, q_flags = quality_by_page.get(chunk.page_number, (False, []))
                tokens = _tokenize(chunk.text)
                self._items.append(
                    _IndexedChunk(
                        chunk=chunk,
                        doc_version_id=parsed_doc.document.doc_version_id,
                        vendor_id=parsed_doc.document.vendor_id,
                        revision_label=rev_label,
                        is_superseded=chunk_superseded,
                        visual_review_required=visual_req,
                        quality_flags=q_flags,
                        tokens=tokens,
                        term_freqs=Counter(tokens),
                    )
                )

        self._doc_count = len(self._items)
        self._avgdl = (
            sum(len(item.tokens) for item in self._items) / self._doc_count
            if self._doc_count > 0
            else 0.0
        )
        self._doc_freqs: Counter[str] = Counter()
        for item in self._items:
            for term in item.term_freqs:
                self._doc_freqs[term] += 1

        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        if self._items:
            try:
                vectorizer = TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    token_pattern=r"(?u)\b\w+\b",
                )
                self._tfidf_matrix = vectorizer.fit_transform(
                    [item.chunk.text for item in self._items]
                )
                self._vectorizer = vectorizer
            except ValueError:
                self._vectorizer = None
                self._tfidf_matrix = None

    def _compute_bm25_scores(self, query_tokens: list[str]) -> list[float]:
        if not self._items or not query_tokens:
            return [0.0] * len(self._items)

        n_docs = self._doc_count
        avgdl = self._avgdl if self._avgdl > 0 else 1.0
        scores: list[float] = []

        for item in self._items:
            dl = len(item.tokens)
            if dl == 0:
                scores.append(0.0)
                continue
            score = 0.0
            for term in query_tokens:
                tf = item.term_freqs.get(term, 0)
                if tf == 0:
                    continue
                df = self._doc_freqs.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append(score)

        return scores

    def _compute_semantic_scores(self, query: str) -> list[float]:
        if not self._items or self._vectorizer is None or self._tfidf_matrix is None:
            return [0.0] * len(self._items)
        try:
            query_vec = self._vectorizer.transform([query])
            sims = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
            return [max(0.0, float(val)) for val in sims]
        except ValueError:
            return [0.0] * len(self._items)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedPassage]:
        """Return top-k passages ranked by hybrid BM25 + TF-IDF cosine similarity."""
        if top_k <= 0 or not self._items or not query.strip():
            return []

        query_tokens = _tokenize(query)
        raw_bm25 = self._compute_bm25_scores(query_tokens)
        max_bm25 = max(raw_bm25) if raw_bm25 else 0.0
        norm_bm25 = [s / max_bm25 if max_bm25 > 0.0 else 0.0 for s in raw_bm25]

        semantic_scores = self._compute_semantic_scores(query)

        scored: list[tuple[float, float, float, _IndexedChunk]] = []
        for idx, item in enumerate(self._items):
            b_score = norm_bm25[idx]
            s_score = semantic_scores[idx]
            h_score = self.bm25_weight * b_score + (1.0 - self.bm25_weight) * s_score
            scored.append((h_score, raw_bm25[idx], s_score, item))

        scored.sort(
            key=lambda row: (
                -row[0],
                -row[1],
                -row[2],
                row[3].doc_version_id,
                row[3].chunk.page_number,
                row[3].chunk.char_start,
            )
        )

        results: list[RetrievedPassage] = []
        for h_score, raw_b_score, s_score, item in scored[:top_k]:
            chunk = item.chunk
            results.append(
                RetrievedPassage(
                    chunk_id=chunk.chunk_id,
                    doc_version_id=item.doc_version_id,
                    vendor_id=item.vendor_id,
                    revision_label=item.revision_label,
                    page_number=chunk.page_number,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    bbox=chunk.bbox,
                    text=chunk.text,
                    bm25_score=round(raw_b_score, 6),
                    semantic_score=round(s_score, 6),
                    hybrid_score=round(h_score, 6),
                    is_superseded=item.is_superseded,
                    visual_review_required=item.visual_review_required,
                    quality_flags=list(item.quality_flags),
                )
            )
        return results
