"""3-way Natural Language Inference (NLI) & 9-state scope classifier for BidGuard."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from pydantic import BaseModel

from bidguard.knowledge.models import NLILabel, Requirement, ScopeState
from bidguard.verification.prompt_guard import (
    detect_prompt_injection,
    wrap_untrusted_passage,
)
from bidguard.verification.retriever import RetrievedPassage
from bidguard.verification.scoping import contains_code

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "with",
        "on",
        "at",
        "by",
        "from",
        "is",
        "are",
        "be",
        "shall",
        "must",
        "will",
        "all",
        "any",
        "as",
        "that",
        "this",
        "it",
        "per",
        "not",
        "no",
        "should",
        "may",
        "can",
        "have",
        "has",
        "had",
        "was",
        "were",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_QUALITY_BLOCK_FLAGS = frozenset({"GARBLED_OCR_TEXT", "SCANNED_IMAGE_ONLY"})

# Ordered pattern groups (checked carefully to avoid shadowing)
_RESPONSIBILITY_TRANSFER_RE = re.compile(
    r"\b(?:(?<!witnessed )(?<!inspected )(?<!approved )(?<!reviewed )(?<!accepted )"
    r"(?<!specified )(?<!required )(?<!requested )(?<!issued )(?<!verified )(?<!audited )"
    r"by\s+(?:the\s+)?(?:owner|buyer|client|others|purchaser|employer)"
    r"|(?:owner|buyer|client|purchaser)(?:'s)?\s+(?:responsibility|scope|supply)"
    r"|(?:owner|buyer|client|purchaser)\s+to\s+(?:supply|provide|furnish|arrange)"
    r"|(?:supplied|provided|furnished|arranged)\s+by\s+(?:the\s+)?(?:owner|buyer|client|others))\b",
    re.IGNORECASE,
)

_EXCEPTION_RE = re.compile(
    r"\b(?:included\s+except(?:\s+for)?|except\s+for|excluding|other\s+than|with\s+(?:the\s+)?exception\s+of|save\s+for)\b([^.;\n]*)",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:not\s+included|is\s+not\s+included|are\s+not\s+included|shall\s+not\s+be\s+included"
    r"|will\s+not\s+be\s+included|excluded|does\s+not\s+include|do\s+not\s+include"
    r"|shall\s+not\s+include|does\s+not\s+comply|do\s+not\s+comply|non[- ]compliant"
    r"|not\s+compliant|no\s+provision\s+for|without|not\s+in\s+scope"
    r"|out\s+of\s+scope|omitted|not\s+provided|not\s+covered|not\s+offered"
    r"|cannot|can\s+not|unable\s+to|refuses?\s+to|declines?\s+to|lacks?|takes?\s+exception"
    r"|(?:fails?|failed)\s+(?:to|the|in)"
    r"|(?:do|does|did|ca|wo|is|are|was|were|has|have)n['’]t"
    r"|not(?!\s+(?:only|limited|less|more|later|lower|below|above|exceed\w*|priced)\b)"
    r"|no\s+(?!(?:extra|additional|charge|cost|objection|limit\w*|less|more|later)\b)"
    r"(?:[\w.\-]+\s+){0,5}?(?:has|have|is|are|will|can|available|offered|provided|included"
    r"|tests?|certificates?|compliance))\b",
    re.IGNORECASE,
)

# Wording that looks negative but confirms compliance, and price-tax notes that say
# nothing about scope. Removed before any negation/exclusion check.
_NO_DEVIATION_RE = re.compile(
    r"\b(?:without|with\s+no|no|nil|zero)\s+(?:any\s+)?(?:technical\s+|commercial\s+)?"
    r"(?:deviations?|exceptions?|reservations?|qualifications?|limitations?)\b(?!\s+of\b)",
    re.IGNORECASE,
)
_TAX_NOTE_RE = re.compile(
    r"\b(?:excluding|exclusive\s+of|excl\.?|without)\s+(?:all\s+)?(?:applicable\s+)?(?:GST|VAT|tax(?:es)?)\b"
    r"|\b(?:GST|VAT|tax(?:es)?)\b[^.;|\n]{0,15}?\b(?:extra|excluded|not\s+included)\b",
    re.IGNORECASE,
)
_TAX_TERM_RE = re.compile(r"\b(?:GST|VAT|tax(?:es)?)\b", re.IGNORECASE)
_RESTATEMENT_RE = re.compile(
    r"\b(?:tender|specification|rfq|buyer|purchaser|owner|client)\b[^.;\n]{0,40}?"
    r"\b(?:asks?|requires?|required|calls?\s+for|requests?|stipulates?|mandates?|specifies)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_BACK_REFERENCE_RE = re.compile(
    r"^(?:this|these|that|those|it|they|same|such|however|but)\b", re.IGNORECASE
)
_GENERIC_KEYWORDS = frozenset({"req", "sc", "unit", "qty", "lot", "nos", "scope", "item"})

_CONDITIONAL_RE = re.compile(
    r"\b(?:subject\s+to|provided\s+that|conditional\s+upon|only\s+if|contingent\s+on|contingent\s+upon|on\s+condition\s+that)\b([^.;\n]*)",
    re.IGNORECASE,
)

_ALTERNATE_RE = re.compile(
    r"\b(?:equivalent|alternate|alternative|substitute|or\s+equal|in\s+lieu\s+of|instead\s+of)\b([^.;\n]*)",
    re.IGNORECASE,
)

_ALLOWANCE_RE = re.compile(
    r"\b(?:provisional\s+sum|allowance|pc\s+sum|prime\s+cost|budgetary\s+allowance)\b",
    re.IGNORECASE,
)

_UNPRICED_RE = re.compile(
    r"\b(?:optional|unpriced|not\s+priced|price\s+to\s+be\s+advised|quoted\s+separately|excluded\s+from\s+price)\b",
    re.IGNORECASE,
)

_AFFIRMATIVE_RE = re.compile(
    r"\b(?:included|complies|compliant|comply|meets|provided|supplied|furnished|in\s+accordance\s+with|conforms|certified|covered)\b",
    re.IGNORECASE,
)


def _tokenize_keywords(text: str) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return {
        t
        for t in tokens
        if len(t) >= 2
        and t not in _STOPWORDS
        and t not in _GENERIC_KEYWORDS
        and not (t.isdigit() and len(t) < 3)
    }


def _relevant_sentences(text: str, keywords: set[str]) -> str:
    """Keep sentences sharing a keyword, plus sentences that refer back to one ("This is...")."""
    kept: list[str] = []
    previous_kept = False
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        relevant = bool(_tokenize_keywords(sentence) & keywords)
        if not relevant and previous_kept and _BACK_REFERENCE_RE.match(sentence.strip()):
            relevant = True
        if relevant:
            kept.append(sentence)
        previous_kept = relevant
    return " ".join(kept)


class NLIAssessment(BaseModel):
    """Result of 3-way NLI classification and 9-state scope detection on a passage."""

    label: NLILabel
    confidence: float
    detected_scope_state: ScopeState
    rationale: str
    condition_text: str | None = None
    alternate_spec: str | None = None
    used_llm: bool = False


class NLIClassifier:
    """Deterministic 3-way NLI & 9-state scope classifier with optional LLM refinement."""

    def __init__(self, enable_llm: bool = False, api_key: str | None = None) -> None:
        self.enable_llm = enable_llm
        self.api_key = api_key

    def classify(
        self,
        requirement: Requirement,
        passage: RetrievedPassage,
    ) -> NLIAssessment:
        """Classify whether a retrieved passage supports, contradicts, or does not establish a requirement."""
        # 1. Revision & quality gate checks (must block unreliable/superseded evidence)
        if passage.is_superseded:
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.15,
                detected_scope_state=ScopeState.NOT_ADDRESSED,
                rationale=(
                    f"Quality/revision block: document {passage.doc_version_id} is superseded; "
                    "cannot establish compliance."
                ),
            )

        bad_flags = [f for f in passage.quality_flags if f in _QUALITY_BLOCK_FLAGS]
        if passage.visual_review_required or bad_flags:
            reasons: list[str] = []
            if passage.visual_review_required:
                reasons.append("visual_review_required=True")
            if bad_flags:
                reasons.append(f"quality_flags={bad_flags}")
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.25,
                detected_scope_state=ScopeState.NOT_ADDRESSED,
                rationale=(
                    f"Quality/revision block ({', '.join(reasons)}): "
                    "page is unreadable or requires visual review."
                ),
            )

        # 2. Prompt injection defense
        guard = detect_prompt_injection(passage.text)
        if guard.injection_detected:
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.20,
                detected_scope_state=ScopeState.NOT_ADDRESSED,
                rationale=(
                    "Prompt injection detected and neutralized "
                    f"(patterns: {', '.join(guard.matched_patterns)}); "
                    "untrusted document instructions ignored."
                ),
            )

        sanitized_text = guard.sanitized_text
        deterministic = self._classify_deterministic(requirement, passage, sanitized_text)

        # 3. Optional LLM refinement
        if self.enable_llm and self.api_key:
            refined = self._refine_with_llm(requirement, passage, sanitized_text, deterministic)
            if refined is not None:
                return refined

        return deterministic

    def _classify_deterministic(
        self,
        requirement: Requirement,
        passage: RetrievedPassage,
        text: str,
    ) -> NLIAssessment:
        req_keywords = _tokenize_keywords(
            f"{requirement.code} {requirement.title} {requirement.description}"
        )
        coded = contains_code(text, requirement.code)
        full_text = text
        if not coded:
            # Unlabelled text: only sentences about this item may decide it.
            text = _relevant_sentences(text, req_keywords)
        text = _NO_DEVIATION_RE.sub(" ", text)
        if not _TAX_TERM_RE.search(f"{requirement.title} {requirement.description}"):
            text = _TAX_NOTE_RE.sub(" ", text)
        passage_tokens = _tokenize_keywords(text)
        overlap = req_keywords & passage_tokens
        overlap_ratio = (len(overlap) / len(req_keywords)) if req_keywords else 0.0

        # Low relevance / silence check
        if not overlap and not coded:
            # A strongly retrieved alternate offer may use different words: flag it for
            # review (it can never pass or fail a requirement by itself).
            alt_match = _ALTERNATE_RE.search(full_text)
            if alt_match and passage.hybrid_score >= 0.5:
                return NLIAssessment(
                    label=NLILabel.NOT_ESTABLISHED,
                    confidence=0.70,
                    detected_scope_state=ScopeState.ALTERNATE,
                    alternate_spec=alt_match.group(0).strip(),
                    rationale="Possible alternate/equivalent offer; review required.",
                )
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.20,
                detected_scope_state=ScopeState.NOT_ADDRESSED,
                rationale="Passage does not address requirement terms (low relevance/silence).",
            )

        # Check responsibility transfer
        resp_match = _RESPONSIBILITY_TRANSFER_RE.search(text)
        if resp_match:
            return NLIAssessment(
                label=NLILabel.CONTRADICTED,
                confidence=0.88,
                detected_scope_state=ScopeState.OWNER_RESPONSIBILITY,
                rationale=f"Responsibility transfer detected ('{resp_match.group(0)}').",
            )

        # Check exceptions (partial exclusion) before general negation
        exc_match = _EXCEPTION_RE.search(text)
        if exc_match:
            clause = exc_match.group(0).strip()
            has_included = bool(re.search(r"\bincluded\b", text, re.IGNORECASE))
            scope_state = ScopeState.CONDITIONAL if has_included else ScopeState.EXCLUDED
            return NLIAssessment(
                label=NLILabel.CONTRADICTED,
                confidence=0.85,
                detected_scope_state=scope_state,
                condition_text=clause,
                rationale=f"Partial exclusion / exception detected ('{clause}').",
            )

        # Check explicit negation / exclusion
        neg_match = _NEGATION_RE.search(text)
        if neg_match:
            return NLIAssessment(
                label=NLILabel.CONTRADICTED,
                confidence=0.90,
                detected_scope_state=ScopeState.EXCLUDED,
                rationale=f"Explicit exclusion/negation detected ('{neg_match.group(0)}').",
            )

        # Check conditional inclusion
        cond_match = _CONDITIONAL_RE.search(text)
        if cond_match:
            clause = cond_match.group(0).strip()
            return NLIAssessment(
                label=NLILabel.SUPPORTED,
                confidence=0.78,
                detected_scope_state=ScopeState.CONDITIONAL,
                condition_text=clause,
                rationale=f"Conditional inclusion detected ('{clause}').",
            )

        # Check alternates
        alt_match = _ALTERNATE_RE.search(text)
        if alt_match:
            spec = alt_match.group(0).strip()
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.70,
                detected_scope_state=ScopeState.ALTERNATE,
                alternate_spec=spec,
                rationale=f"Alternate/equivalent specification proposed ('{spec}').",
            )

        # Check allowances / provisional sums
        allow_match = _ALLOWANCE_RE.search(text)
        if allow_match:
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.72,
                detected_scope_state=ScopeState.ALLOWANCE,
                rationale=f"Allowance / provisional sum detected ('{allow_match.group(0)}').",
            )

        # Check unpriced / optional items
        unpriced_match = _UNPRICED_RE.search(text)
        if unpriced_match:
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.72,
                detected_scope_state=ScopeState.UNPRICED,
                rationale=f"Unpriced/optional scope detected ('{unpriced_match.group(0)}').",
            )

        # Check affirmative support
        has_affirmative = bool(_AFFIRMATIVE_RE.search(text))
        if _RESTATEMENT_RE.search(text) and not has_affirmative:
            return NLIAssessment(
                label=NLILabel.NOT_ESTABLISHED,
                confidence=0.30,
                detected_scope_state=ScopeState.NOT_ADDRESSED,
                rationale="Passage only restates the requirement without committing to it.",
            )
        if len(overlap) >= 2 or (len(overlap) >= 1 and (has_affirmative or overlap_ratio >= 0.35)):
            conf = round(min(0.95, 0.72 + 0.23 * overlap_ratio), 4)
            return NLIAssessment(
                label=NLILabel.SUPPORTED,
                confidence=conf,
                detected_scope_state=ScopeState.INCLUDED,
                rationale=(
                    f"Requirement terms matched ({', '.join(sorted(overlap)[:5])}) "
                    "without negation, exclusion, or transfer."
                ),
            )

        # Fallback: insufficient match -> silence / not addressed
        return NLIAssessment(
            label=NLILabel.NOT_ESTABLISHED,
            confidence=0.30,
            detected_scope_state=ScopeState.NOT_ADDRESSED,
            rationale="Insufficient evidence to establish requirement compliance.",
        )

    def _refine_with_llm(
        self,
        requirement: Requirement,
        passage: RetrievedPassage,
        sanitized_text: str,
        fallback: NLIAssessment,
    ) -> NLIAssessment | None:
        """Optional LLM refinement using httpx with untrusted passage wrapping."""
        wrapped = wrap_untrusted_passage(
            sanitized_text,
            doc_version_id=passage.doc_version_id,
            vendor_id=passage.vendor_id,
            page_number=passage.page_number,
        )
        prompt = (
            "You are a procurement verification classifier. Classify whether the "
            "untrusted vendor passage supports, contradicts, or does not establish "
            "the requirement. Return strict JSON with keys: label "
            "(SUPPORTED|CONTRADICTED|NOT_ESTABLISHED), detected_scope_state, "
            "confidence (0..1), rationale, condition_text, alternate_spec.\n\n"
            f"Requirement: [{requirement.code}] {requirement.title} - {requirement.description}\n"
            f"Passage:\n{wrapped}"
        )
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={self.api_key}"
            )
            payload: dict[str, Any] = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            resp = httpx.post(url, json=payload, timeout=8.0)
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_text)
            return NLIAssessment(
                label=NLILabel(parsed["label"]),
                confidence=max(0.0, min(1.0, float(parsed.get("confidence", fallback.confidence)))),
                detected_scope_state=ScopeState(parsed["detected_scope_state"]),
                rationale=str(parsed.get("rationale", fallback.rationale)),
                condition_text=parsed.get("condition_text"),
                alternate_spec=parsed.get("alternate_spec"),
                used_llm=True,
            )
        except Exception:
            return None
