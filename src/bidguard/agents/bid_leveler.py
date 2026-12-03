"""BidLeveler Agent & Transparent Cost Normalization Engine (Layers 3 & 4)."""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from bidguard.core.hashing import normalized_text_hash
from bidguard.intake.parser import ParsedDocument
from bidguard.intake.table_binder import BoundTable, BoundTableCell, row_citation
from bidguard.knowledge.models import (
    AdjustmentKind,
    CostAdjustment,
    Evidence,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeItem,
    ScopeState,
    Tender,
    Vendor,
    VendorResponse,
)
from bidguard.knowledge.store import KnowledgeStore
from bidguard.verification.nli import NLIClassifier
from bidguard.verification.prompt_guard import detect_prompt_injection
from bidguard.verification.retriever import HybridRetriever, RetrievedPassage
from bidguard.verification.scoping import ScopedRetriever, contains_code
from bidguard.verification.verifier import EvidenceVerifier

_NUMERIC_AMOUNT_RE = re.compile(
    r"(?:INR|USD|EUR|GBP|Rs\.?|₹|\$)?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_SCALE_WORDS = (
    (re.compile(r"^\s*(?:crores?|cr)\b", re.IGNORECASE), 1e7),
    (re.compile(r"^\s*(?:lakhs?|lacs?)\b", re.IGNORECASE), 1e5),
    (re.compile(r"^\s*(?:billions?|bn)\b", re.IGNORECASE), 1e9),
    (re.compile(r"^\s*(?:millions?|mn|mio)\b", re.IGNORECASE), 1e6),
    (re.compile(r"^\s*thousands?\b", re.IGNORECASE), 1e3),
)
_CURRENCY_RE = re.compile(r"\b(INR|USD|EUR|GBP|Rs\.?)\b|(₹|\$)", re.IGNORECASE)
_DELIVERY_TERM_RE = re.compile(
    r"\b(EXW|Ex-Works|FOB|CIF|CIP|DDP|DAP)\b",
    re.IGNORECASE,
)
_TAX_EXCLUSIVE_RE = re.compile(
    r"\b(?:taxes?\s+(?:extra|excluded)|excluding\s+(?:GST|tax|taxes)|plus\s+GST)\b",
    re.IGNORECASE,
)
_PRICE_COL_RE = re.compile(
    r"\b(?:price|amount|total|cost|rate|value|bid)\b",
    re.IGNORECASE,
)
_STATUS_COL_RE = re.compile(
    r"\b(?:status|state|scope|remark|remarks|notes?|comment|comments|inclusion)\b",
    re.IGNORECASE,
)
_UNPRICED_CELL_RE = re.compile(
    r"\b(?:unpriced|not\s+priced|tba|tbd|optional|quoted\s+separately|n/?a"
    r"|as\s+applicable|at\s+actuals|to\s+be\s+agreed|subject\s+to\s+site)\b"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:-|–|—|to)\s*\d[\d,]*(?:\.\d+)?|^[-–—]+$",
    re.IGNORECASE,
)


class ScopeMappingResult(BaseModel):
    """Mapped commercial scope state for a single ScopeItem and vendor."""

    scope_item_id: str
    code: str
    description: str
    scope_state: ScopeState
    quoted_amount: float | None = None
    quoted_currency: str | None = None
    condition_text: str | None = None
    alternate_spec: str | None = None
    evidence_id: str | None = None
    source_location: dict[str, Any] | None = None
    escalated: bool = False
    notes: str | None = None


class LeveledBidResult(BaseModel):
    """Transparent commercial normalization result for a single bidder."""

    tender_id: str
    vendor_id: str
    vendor_name: str
    base_bid_amount: float
    base_currency: str
    normalized_currency: str
    base_bid_normalized: float | None = None
    fx_rate_applied: float | None = None
    known_scope_adjustments: float = 0.0
    tax_freight_adjustments: float = 0.0
    uncertain_risk_min: float = 0.0
    uncertain_risk_expected: float = 0.0
    uncertain_risk_max: float = 0.0
    evaluated_cost_min: float | None = None
    evaluated_cost_expected: float | None = None
    evaluated_cost_max: float | None = None
    reliable_total: bool = True
    review_flags: list[str] = Field(default_factory=list)
    scope_mappings: list[ScopeMappingResult] = Field(default_factory=list)
    adjustments: list[CostAdjustment] = Field(default_factory=list)
    evidence_items: list[Evidence] = Field(default_factory=list)
    vendor_responses: list[VendorResponse] = Field(default_factory=list)


class BidLevelingReport(BaseModel):
    """Commercial leveling report covering every bidder in a tender."""

    tender_id: str
    currency: str
    bidders_evaluated: int
    results: list[LeveledBidResult] = Field(default_factory=list)


def _normalize_currency_code(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().upper()
    if cleaned in {"₹", "RS", "RS.", "INR"}:
        return "INR"
    if cleaned in {"$", "USD"}:
        return "USD"
    return cleaned


def _scale_after(text: str) -> float | None:
    for pattern, scale in _SCALE_WORDS:
        if pattern.match(text):
            return scale
    return None


def _parse_amount_and_currency(
    text: str,
    unit_hint: str | None = None,
    default_currency: str | None = None,
    header: str = "",
) -> tuple[float | None, str | None]:
    """Parse a price, applying a scale (crore, lakh, million...) from the cell or its header."""
    cleaned = text.strip()
    if not cleaned or _UNPRICED_CELL_RE.search(cleaned):
        return None, None
    match = _NUMERIC_AMOUNT_RE.search(cleaned)
    if not match:
        return None, None
    try:
        amount = float(match.group(1).replace(",", ""))
    except ValueError:
        return None, None

    scale = _scale_after(cleaned[match.end() :])
    if scale is None:
        scale = next(
            (s for m in re.finditer(r"[A-Za-z]+", header) if (s := _scale_after(m.group(0)))),
            1.0,
        )
    amount = round(amount * scale, 2)

    curr_match = _CURRENCY_RE.search(cleaned) or _CURRENCY_RE.search(header)
    currency = _normalize_currency_code(
        (curr_match.group(1) or curr_match.group(2)) if curr_match else unit_hint
    )
    if currency is None:
        currency = default_currency
    return amount, currency


def _build_source_location(ev: Evidence) -> dict[str, Any]:
    return {
        "doc_version_id": ev.doc_version_id,
        "page_number": ev.page_number,
        "char_start": ev.char_start,
        "char_end": ev.char_end,
        "bbox": ev.bbox,
    }


def _scope_item_to_requirement(item: ScopeItem) -> Requirement:
    return Requirement(
        requirement_id=item.scope_item_id,
        tender_id=item.tender_id,
        code=item.code,
        title=item.description,
        description=f"{item.description} (Unit: {item.unit}, Qty: {item.estimated_qty})",
        category_tier=MaterialityTier.PERFORMANCE,
        is_hard_gate=False,
    )


def _cite_row(
    documents: Sequence[ParsedDocument], doc_id: str, page_number: int, row_text: str
) -> tuple[int, int, str]:
    """Locate a bound table row in its source page: (char_start, char_end, quote)."""
    for doc in documents:
        if doc.document.doc_version_id != doc_id:
            continue
        page_text = next((p.text_content for p in doc.pages if p.page_number == page_number), "")
        for table in doc.tables:
            rows: dict[int, list[BoundTableCell]] = {}
            for cell in table.cells:
                if table.page_number == page_number:
                    rows.setdefault(cell.row_index, []).append(cell)
            for row in rows.values():
                cells = sorted(row, key=lambda c: c.col_index)
                text = " | ".join(f"{c.column_header}: {c.cell_value}" for c in cells if c.cell_value)
                if text == row_text:
                    return row_citation(page_text, [c.cell_value for c in cells], row_text)
    return 0, 0, row_text


def _find_table_row_match(
    item: ScopeItem,
    documents: Sequence[ParsedDocument],
    vendor_currency: str,
    all_codes: Sequence[str] = (),
) -> tuple[str, str, int, float | None, str | None, bool] | None:
    """Search non-superseded BoundTables for a row matching a ScopeItem.

    Returns (doc_version_id, row_text, page_number, quoted_amount, quoted_currency, is_unpriced)
    or None if no matching row is found.
    """
    other_codes = [c for c in all_codes if c.strip().lower() != item.code.strip().lower()]
    desc_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", item.description.lower())
        if len(tok) >= 3
    }

    # Pass 1: exact item code anywhere. Pass 2: similar wording, never another item's row.
    for by_code in (True, False):
        for parsed_doc in documents:
            if parsed_doc.document.is_superseded:
                continue
            doc_id = parsed_doc.document.doc_version_id
            for table in parsed_doc.tables:
                rows_by_idx: dict[int, list[BoundTableCell]] = {}
                for cell in table.cells:
                    rows_by_idx.setdefault(cell.row_index, []).append(cell)

                for row_idx in sorted(rows_by_idx):
                    cells = sorted(rows_by_idx[row_idx], key=lambda c: c.col_index)
                    row_text = " | ".join(
                        f"{c.column_header}: {c.cell_value}" for c in cells if c.cell_value
                    )
                    row_lower = row_text.lower()
                    row_tokens = set(re.findall(r"[a-z0-9]+", row_lower))

                    desc_hits = len(desc_tokens & row_tokens)
                    if by_code:
                        if not contains_code(row_text, item.code):
                            continue
                    elif desc_hits < min(2, max(1, len(desc_tokens))) or any(
                        contains_code(row_text, c) for c in other_codes
                    ):
                        continue

                    quoted_amount: float | None = None
                    quoted_currency: str | None = None
                    is_unpriced = False

                    for cell in cells:
                        col_l = cell.column_header
                        val = cell.cell_value.strip()
                        if _PRICE_COL_RE.search(col_l):
                            if _UNPRICED_CELL_RE.search(val):
                                is_unpriced = True
                            else:
                                amt, curr = _parse_amount_and_currency(
                                    val,
                                    unit_hint=cell.unit,
                                    default_currency=vendor_currency,
                                    header=col_l,
                                )
                                if amt is not None:
                                    quoted_amount = amt
                                    quoted_currency = curr
                        elif _STATUS_COL_RE.search(col_l) and _UNPRICED_CELL_RE.search(val):
                            is_unpriced = True

                    return (
                        doc_id,
                        row_text,
                        table.page_number,
                        quoted_amount,
                        quoted_currency,
                        is_unpriced,
                    )
    return None


def _resolve_fx_rate(
    from_currency: str,
    to_currency: str,
    rate_card: Mapping[str, Any],
) -> float | None:
    """Resolve an explicit FX rate from Tender.rate_card; never guess."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return 1.0

    direct_keys = [
        f"{src.lower()}_to_{dst.lower()}_rate",
        f"{src}_{dst}",
    ]
    for key in direct_keys:
        val = rate_card.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)

    fx_rates = rate_card.get("fx_rates")
    if isinstance(fx_rates, Mapping):
        for key in (f"{src}_{dst}", f"{src}/{dst}", f"{src}_to_{dst}", src):
            val = fx_rates.get(key)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)

    # Inverse if usd_to_inr_rate is configured and converting INR -> USD
    if src == "INR" and dst == "USD":
        usd_inr = rate_card.get("usd_to_inr_rate")
        if isinstance(usd_inr, (int, float)) and usd_inr > 0:
            return 1.0 / float(usd_inr)

    return None


def _resolve_explicit_item_cost(
    item: ScopeItem,
    rate_card: Mapping[str, Any],
) -> tuple[float | None, str]:
    """Return explicit tender-configured cost for a ScopeItem, or (None, '') if unconfigured."""
    item_rates = rate_card.get("scope_item_rates")
    if isinstance(item_rates, Mapping):
        entry = item_rates.get(item.code) or item_rates.get(item.scope_item_id)
        if isinstance(entry, (int, float)) and entry > 0:
            return round(float(entry) * item.estimated_qty, 2), (
                f"rate_card.scope_item_rates[{item.code}] * qty({item.estimated_qty})"
            )
        if isinstance(entry, Mapping):
            if isinstance(entry.get("amount"), (int, float)) and entry["amount"] > 0:
                return round(float(entry["amount"]), 2), (
                    f"rate_card.scope_item_rates[{item.code}].amount"
                )
            if isinstance(entry.get("rate"), (int, float)) and entry["rate"] > 0:
                return round(float(entry["rate"]) * item.estimated_qty, 2), (
                    f"rate_card.scope_item_rates[{item.code}].rate * qty({item.estimated_qty})"
                )

    if item.default_rate > 0:
        return round(item.default_rate * item.estimated_qty, 2), (
            f"ScopeItem.default_rate({item.default_rate}) * qty({item.estimated_qty})"
        )

    return None, ""


def _resolve_risk_bounds(
    item: ScopeItem,
    rate_card: Mapping[str, Any],
) -> tuple[tuple[float, float, float] | None, str]:
    """Return explicit (min, expected, max) risk bounds from rate_card or ScopeItem.default_rate."""
    risk_map = rate_card.get("risk_exposure")
    if isinstance(risk_map, Mapping):
        entry = risk_map.get(item.code) or risk_map.get(item.scope_item_id)
        if isinstance(entry, Mapping):
            lo = entry.get("min")
            mid = entry.get("expected")
            hi = entry.get("max")
            if all(isinstance(v, (int, float)) for v in (lo, mid, hi)):
                lo_f, mid_f, hi_f = float(lo), float(mid), float(hi)
                if 0.0 <= lo_f <= mid_f <= hi_f:
                    return (round(lo_f, 2), round(mid_f, 2), round(hi_f, 2)), (
                        f"rate_card.risk_exposure[{item.code}]"
                    )

    base_cost, source_desc = _resolve_explicit_item_cost(item, rate_card)
    if base_cost is not None and base_cost > 0:
        return (0.0, round(base_cost * 0.5, 2), round(base_cost, 2)), (
            f"0% / 50% / 100% of {source_desc}"
        )

    return None, ""


def _detect_vendor_delivery_term(
    vendor_id: str,
    documents: Sequence[ParsedDocument],
    rate_card: Mapping[str, Any],
) -> str | None:
    vendor_terms = rate_card.get("vendor_delivery_terms")
    if isinstance(vendor_terms, Mapping) and vendor_id in vendor_terms:
        return str(vendor_terms[vendor_id]).strip().upper()

    for doc in documents:
        if doc.document.is_superseded:
            continue
        for chunk in doc.chunks:
            if chunk.is_superseded:
                continue
            match = _DELIVERY_TERM_RE.search(chunk.text)
            if match:
                term = match.group(1).upper()
                return "EXW" if term == "EX-WORKS" else term
    return None


def _detect_vendor_tax_exclusive(documents: Sequence[ParsedDocument]) -> bool:
    for doc in documents:
        if doc.document.is_superseded:
            continue
        for chunk in doc.chunks:
            if chunk.is_superseded:
                continue
            if _TAX_EXCLUSIVE_RE.search(chunk.text):
                return True
    return False


class BidLeveler:
    """Evaluates every bidder's commercial scope onto the 9-state ontology and normalizes costs."""

    def __init__(
        self,
        classifier: NLIClassifier | None = None,
        verifier: EvidenceVerifier | None = None,
    ) -> None:
        self.classifier = classifier or NLIClassifier()
        self.verifier = verifier or EvidenceVerifier(classifier=self.classifier)

    def level_tender(
        self,
        tender: Tender,
        vendors: Sequence[Vendor],
        scope_items: Sequence[ScopeItem],
        documents_by_vendor: Mapping[str, Sequence[ParsedDocument]],
        *,
        other_codes: Sequence[str] = (),
        store: KnowledgeStore | None = None,
        top_k: int = 5,
    ) -> BidLevelingReport:
        """Evaluate every vendor in the tender without skipping."""
        results = [
            self.level_vendor(
                tender=tender,
                vendor=vendor,
                scope_items=scope_items,
                documents=documents_by_vendor.get(vendor.vendor_id, ()),
                other_codes=other_codes,
                store=store,
                top_k=top_k,
            )
            for vendor in vendors
        ]
        return BidLevelingReport(
            tender_id=tender.tender_id,
            currency=tender.currency.upper(),
            bidders_evaluated=len(results),
            results=results,
        )

    def level_vendor(
        self,
        tender: Tender,
        vendor: Vendor,
        scope_items: Sequence[ScopeItem],
        documents: Sequence[ParsedDocument],
        *,
        other_codes: Sequence[str] = (),
        store: KnowledgeStore | None = None,
        top_k: int = 5,
    ) -> LeveledBidResult:
        """Map a single vendor's bid onto ScopeItems and normalize commercial costs."""
        base_currency = vendor.currency.upper()
        norm_currency = tender.currency.upper()
        review_flags: list[str] = []
        reliable_total = True

        # 1. FX Normalization (only from explicit Tender.rate_card)
        fx_rate = _resolve_fx_rate(base_currency, norm_currency, tender.rate_card)
        if fx_rate is None:
            base_bid_normalized: float | None = None
            reliable_total = False
            review_flags.append(
                f"Missing explicit FX rate in tender.rate_card to convert "
                f"{base_currency} to {norm_currency}."
            )
        else:
            base_bid_normalized = round(vendor.base_bid_amount * fx_rate, 2)

        # 2. Bidder-isolated retrieval & 9-state scope mapping
        retriever = HybridRetriever(
            documents=documents,
            vendor_id=vendor.vendor_id,
            exclude_superseded=True,
        )

        scope_mappings: list[ScopeMappingResult] = []
        adjustments: list[CostAdjustment] = []
        all_evidence: list[Evidence] = []
        vendor_responses: list[VendorResponse] = []

        all_codes = [item.code for item in scope_items if item.code] + list(other_codes)
        for item in scope_items:
            mapping, item_evidences, resp, item_adjs, item_flags, item_unreliable = (
                self._evaluate_scope_item(
                    tender=tender,
                    vendor=vendor,
                    item=item,
                    all_codes=all_codes,
                    documents=documents,
                    retriever=retriever,
                    norm_currency=norm_currency,
                    top_k=top_k,
                )
            )
            scope_mappings.append(mapping)
            all_evidence.extend(item_evidences)
            vendor_responses.append(resp)
            adjustments.extend(item_adjs)
            review_flags.extend(item_flags)
            if item_unreliable:
                reliable_total = False

        # 3. Tender-level explicit rate card & tax/freight rules
        tf_adjs, tf_flags, tf_unreliable = self._apply_tender_commercial_rules(
            tender=tender,
            vendor=vendor,
            documents=documents,
            base_bid_normalized=base_bid_normalized,
            norm_currency=norm_currency,
        )
        adjustments.extend(tf_adjs)
        review_flags.extend(tf_flags)
        if tf_unreliable:
            reliable_total = False

        # 4. Aggregate cost components transparently
        known_adj = round(
            sum(
                a.amount_expected
                for a in adjustments
                if a.adjustment_kind == AdjustmentKind.KNOWN_SCOPE_ADJUSTMENT
            ),
            2,
        )
        tax_freight_adj = round(
            sum(
                a.amount_expected
                for a in adjustments
                if a.adjustment_kind == AdjustmentKind.TAX_FREIGHT
            ),
            2,
        )
        risk_min = round(
            sum(
                a.amount_min
                for a in adjustments
                if a.adjustment_kind == AdjustmentKind.UNCERTAIN_RISK_EXPOSURE
            ),
            2,
        )
        risk_expected = round(
            sum(
                a.amount_expected
                for a in adjustments
                if a.adjustment_kind == AdjustmentKind.UNCERTAIN_RISK_EXPOSURE
            ),
            2,
        )
        risk_max = round(
            sum(
                a.amount_max
                for a in adjustments
                if a.adjustment_kind == AdjustmentKind.UNCERTAIN_RISK_EXPOSURE
            ),
            2,
        )

        if base_bid_normalized is not None:
            fixed_total = base_bid_normalized + known_adj + tax_freight_adj
            eval_min: float | None = round(fixed_total + risk_min, 2)
            eval_expected: float | None = round(fixed_total + risk_expected, 2)
            eval_max: float | None = round(fixed_total + risk_max, 2)
        else:
            eval_min = None
            eval_expected = None
            eval_max = None

        # 5. Persist to KnowledgeStore when provided
        if store is not None:
            for ev in all_evidence:
                store.add_evidence(ev)
            for resp in vendor_responses:
                store.add_vendor_response(resp)
            for adj in adjustments:
                store.add_cost_adjustment(adj)

        deduped_flags = list(dict.fromkeys(review_flags))
        return LeveledBidResult(
            tender_id=tender.tender_id,
            vendor_id=vendor.vendor_id,
            vendor_name=vendor.name,
            base_bid_amount=vendor.base_bid_amount,
            base_currency=base_currency,
            normalized_currency=norm_currency,
            base_bid_normalized=base_bid_normalized,
            fx_rate_applied=fx_rate,
            known_scope_adjustments=known_adj,
            tax_freight_adjustments=tax_freight_adj,
            uncertain_risk_min=risk_min,
            uncertain_risk_expected=risk_expected,
            uncertain_risk_max=risk_max,
            evaluated_cost_min=eval_min,
            evaluated_cost_expected=eval_expected,
            evaluated_cost_max=eval_max,
            reliable_total=reliable_total,
            review_flags=deduped_flags,
            scope_mappings=scope_mappings,
            adjustments=adjustments,
            evidence_items=all_evidence,
            vendor_responses=vendor_responses,
        )

    def _evaluate_scope_item(
        self,
        *,
        tender: Tender,
        vendor: Vendor,
        item: ScopeItem,
        all_codes: Sequence[str],
        documents: Sequence[ParsedDocument],
        retriever: HybridRetriever,
        norm_currency: str,
        top_k: int,
    ) -> tuple[
        ScopeMappingResult,
        list[Evidence],
        VendorResponse,
        list[CostAdjustment],
        list[str],
        bool,
    ]:
        req = _scope_item_to_requirement(item)
        scoped_retriever = ScopedRetriever(retriever, item.code, all_codes)
        # Pass store=None to avoid FK error on synthetic requirement_id; BidLeveler persists directly.
        ver_result = self.verifier.verify_requirement(
            req,
            vendor.vendor_id,
            scoped_retriever,  # type: ignore[arg-type]
            scope_item_id=item.scope_item_id,
            store=None,
            top_k=top_k,
        )

        evidences = list(ver_result.evidence_items)
        scope_state = ver_result.scope_state
        escalated = ver_result.escalated
        notes_parts = list(ver_result.escalation_reasons)
        condition_text: str | None = None
        alternate_spec: str | None = None
        quoted_amount: float | None = None
        quoted_currency: str | None = None

        # Extract condition_text / alternate_spec from primary evidence if applicable
        if evidences:
            assessment = self.classifier.classify(
                req,
                RetrievedPassage(
                    chunk_id="ev_recheck",
                    doc_version_id=evidences[0].doc_version_id,
                    vendor_id=vendor.vendor_id,
                    page_number=evidences[0].page_number,
                    char_start=evidences[0].char_start,
                    char_end=evidences[0].char_end,
                    bbox=evidences[0].bbox,
                    text=evidences[0].quote_text,
                    bm25_score=1.0,
                    semantic_score=1.0,
                    hybrid_score=1.0,
                ),
            )
            condition_text = assessment.condition_text
            alternate_spec = assessment.alternate_spec

        # Check BOQ tables for priced line-item / unpriced / table-row evidence
        table_match = _find_table_row_match(
            item, documents, vendor.currency.upper(), all_codes
        )
        if table_match is not None:
            doc_id, row_text, page_no, q_amt, q_curr, is_unpriced = table_match
            quoted_amount = q_amt
            quoted_currency = q_curr

            guard = detect_prompt_injection(row_text)
            if not guard.injection_detected:
                table_passage = RetrievedPassage(
                    chunk_id=f"tbl_{item.scope_item_id}",
                    doc_version_id=doc_id,
                    vendor_id=vendor.vendor_id,
                    page_number=page_no,
                    char_start=0,
                    char_end=len(row_text),
                    text=row_text,
                    bm25_score=1.0,
                    semantic_score=1.0,
                    hybrid_score=1.0,
                )
                table_assess = self.classifier.classify(req, table_passage)
                row_start, row_end, row_quote = _cite_row(documents, doc_id, page_no, row_text)
                table_ev = Evidence(
                    evidence_id=f"ev_{uuid.uuid4().hex[:12]}",
                    doc_version_id=doc_id,
                    vendor_id=vendor.vendor_id,
                    page_number=page_no,
                    char_start=row_start,
                    char_end=row_end,
                    bbox=None,
                    quote_text=row_quote,
                    normalized_text_hash=normalized_text_hash(row_quote),
                    nli_label=table_assess.label,
                    confidence=table_assess.confidence,
                )
                if is_unpriced:
                    if scope_state in (ScopeState.NOT_ADDRESSED, ScopeState.INCLUDED):
                        scope_state = ScopeState.UNPRICED
                    elif scope_state != ScopeState.UNPRICED:
                        scope_state = ScopeState.CONFLICTING
                        escalated = True
                        notes_parts.append(
                            "Table row is unpriced while narrative text indicates a different state."
                        )
                    evidences.insert(0, table_ev)
                elif scope_state == ScopeState.NOT_ADDRESSED:
                    if table_assess.detected_scope_state != ScopeState.NOT_ADDRESSED:
                        scope_state = table_assess.detected_scope_state
                    elif quoted_amount is not None:
                        scope_state = ScopeState.INCLUDED
                    condition_text = condition_text or table_assess.condition_text
                    alternate_spec = alternate_spec or table_assess.alternate_spec
                    evidences.insert(0, table_ev)
                elif (
                    scope_state == ScopeState.INCLUDED
                    and table_assess.label == NLILabel.CONTRADICTED
                ):
                    scope_state = ScopeState.CONFLICTING
                    escalated = True
                    notes_parts.append(
                        "Conflict between narrative text (INCLUDED) and BOQ table row."
                    )
                    evidences.insert(0, table_ev)
                elif not evidences:
                    evidences.append(table_ev)

        primary_ev = evidences[0] if evidences else None
        primary_ev_id = primary_ev.evidence_id if primary_ev else None
        source_location = _build_source_location(primary_ev) if primary_ev else None

        # Cost & Review Flagging by ScopeState
        item_adjs: list[CostAdjustment] = []
        item_flags: list[str] = []
        item_unreliable = False

        if scope_state == ScopeState.INCLUDED:
            pass
        elif scope_state in (
            ScopeState.EXCLUDED,
            ScopeState.NOT_ADDRESSED,
            ScopeState.OWNER_RESPONSIBILITY,
        ):
            explicit_cost, source_desc = _resolve_explicit_item_cost(item, tender.rate_card)
            if explicit_cost is not None:
                item_adjs.append(
                    CostAdjustment(
                        adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                        tender_id=tender.tender_id,
                        vendor_id=vendor.vendor_id,
                        scope_item_id=item.scope_item_id,
                        adjustment_kind=AdjustmentKind.KNOWN_SCOPE_ADJUSTMENT,
                        amount_min=explicit_cost,
                        amount_expected=explicit_cost,
                        amount_max=explicit_cost,
                        currency=norm_currency,
                        assumption_text=(
                            f"[{scope_state.value}] {item.code} ({item.description}): "
                            f"added {explicit_cost:.2f} {norm_currency} via {source_desc}."
                        ),
                    )
                )
            else:
                item_unreliable = True
                item_flags.append(
                    f"Missing explicit rate for {item.code} ({scope_state.value}); "
                    "cannot compute known scope adjustment."
                )
        elif scope_state == ScopeState.UNPRICED:
            item_flags.append(f"Scope item {item.code} is UNPRICED in vendor bid.")
            explicit_cost, source_desc = _resolve_explicit_item_cost(item, tender.rate_card)
            if explicit_cost is not None:
                item_adjs.append(
                    CostAdjustment(
                        adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                        tender_id=tender.tender_id,
                        vendor_id=vendor.vendor_id,
                        scope_item_id=item.scope_item_id,
                        adjustment_kind=AdjustmentKind.KNOWN_SCOPE_ADJUSTMENT,
                        amount_min=explicit_cost,
                        amount_expected=explicit_cost,
                        amount_max=explicit_cost,
                        currency=norm_currency,
                        assumption_text=(
                            f"[UNPRICED] {item.code} ({item.description}): "
                            f"added {explicit_cost:.2f} {norm_currency} via {source_desc}."
                        ),
                    )
                )
            else:
                item_unreliable = True
                item_flags.append(
                    f"Unpriced item {item.code} has no configured rate in tender.rate_card "
                    "or ScopeItem.default_rate."
                )
        elif scope_state in (
            ScopeState.CONDITIONAL,
            ScopeState.ALLOWANCE,
            ScopeState.CONFLICTING,
        ):
            if scope_state == ScopeState.CONFLICTING:
                escalated = True
                item_flags.append(
                    f"Conflicting statements detected for {item.code}; human review required."
                )
            bounds, bound_src = _resolve_risk_bounds(item, tender.rate_card)
            if bounds is not None:
                lo, mid, hi = bounds
                item_adjs.append(
                    CostAdjustment(
                        adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                        tender_id=tender.tender_id,
                        vendor_id=vendor.vendor_id,
                        scope_item_id=item.scope_item_id,
                        adjustment_kind=AdjustmentKind.UNCERTAIN_RISK_EXPOSURE,
                        amount_min=lo,
                        amount_expected=mid,
                        amount_max=hi,
                        currency=norm_currency,
                        assumption_text=(
                            f"[{scope_state.value}] {item.code} ({item.description}): "
                            f"risk exposure min={lo:.2f}, expected={mid:.2f}, max={hi:.2f} "
                            f"{norm_currency} via {bound_src}."
                        ),
                    )
                )
            else:
                escalated = True
                item_unreliable = True
                item_flags.append(
                    f"Uncertain risk exposure for {item.code} ({scope_state.value}) "
                    "cannot be quantified without explicit rate or risk_exposure config."
                )
        elif scope_state == ScopeState.ALTERNATE:
            escalated = True
            item_flags.append(
                f"Scope item {item.code} proposes an ALTERNATE "
                f"({alternate_spec or 'see evidence'}); commercial/technical review required."
            )
            bounds, bound_src = _resolve_risk_bounds(item, tender.rate_card)
            if bounds is not None:
                lo, mid, hi = bounds
                item_adjs.append(
                    CostAdjustment(
                        adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                        tender_id=tender.tender_id,
                        vendor_id=vendor.vendor_id,
                        scope_item_id=item.scope_item_id,
                        adjustment_kind=AdjustmentKind.UNCERTAIN_RISK_EXPOSURE,
                        amount_min=lo,
                        amount_expected=mid,
                        amount_max=hi,
                        currency=norm_currency,
                        assumption_text=(
                            f"[ALTERNATE] {item.code} ({item.description}): "
                            f"exposure min={lo:.2f}, expected={mid:.2f}, max={hi:.2f} "
                            f"{norm_currency} via {bound_src}."
                        ),
                    )
                )
            else:
                item_unreliable = True

        notes_str = "; ".join(dict.fromkeys(notes_parts)) if notes_parts else None
        mapping = ScopeMappingResult(
            scope_item_id=item.scope_item_id,
            code=item.code,
            description=item.description,
            scope_state=scope_state,
            quoted_amount=quoted_amount,
            quoted_currency=quoted_currency,
            condition_text=condition_text,
            alternate_spec=alternate_spec,
            evidence_id=primary_ev_id,
            source_location=source_location,
            escalated=escalated,
            notes=notes_str,
        )
        vendor_resp = VendorResponse(
            response_id=f"resp_{uuid.uuid4().hex[:12]}",
            tender_id=tender.tender_id,
            vendor_id=vendor.vendor_id,
            scope_item_id=item.scope_item_id,
            requirement_id=None,
            scope_state=scope_state,
            condition_text=condition_text,
            alternate_spec=alternate_spec,
            evidence_id=primary_ev_id,
            escalated=escalated,
            notes=notes_str,
        )
        return mapping, evidences, vendor_resp, item_adjs, item_flags, item_unreliable

    def _apply_tender_commercial_rules(
        self,
        *,
        tender: Tender,
        vendor: Vendor,
        documents: Sequence[ParsedDocument],
        base_bid_normalized: float | None,
        norm_currency: str,
    ) -> tuple[list[CostAdjustment], list[str], bool]:
        """Apply ONLY explicitly configured tax, freight, commissioning, and testing rules."""
        adjs: list[CostAdjustment] = []
        flags: list[str] = []
        unreliable = False

        tax_cfg = tender.tax_config or {}
        rate_card = tender.rate_card or {}

        # 1. Explicit Tax Rule (never guess missing tax rate)
        tax_pct = tax_cfg.get("gst_pct")
        if tax_pct is None:
            tax_pct = tax_cfg.get("tax_rate_pct")
        tax_inclusive = bool(tax_cfg.get("tax_inclusive", False))
        vendor_tax_extra = _detect_vendor_tax_exclusive(documents)

        if isinstance(tax_pct, (int, float)) and tax_pct > 0:
            if not tax_inclusive or vendor_tax_extra:
                if base_bid_normalized is not None:
                    tax_amt = round(base_bid_normalized * (float(tax_pct) / 100.0), 2)
                    adjs.append(
                        CostAdjustment(
                            adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                            tender_id=tender.tender_id,
                            vendor_id=vendor.vendor_id,
                            scope_item_id=None,
                            adjustment_kind=AdjustmentKind.TAX_FREIGHT,
                            amount_min=tax_amt,
                            amount_expected=tax_amt,
                            amount_max=tax_amt,
                            currency=norm_currency,
                            assumption_text=(
                                f"Applied explicit tender tax_config ({float(tax_pct):.2f}% "
                                f"on normalized base bid {base_bid_normalized:.2f} {norm_currency})."
                            ),
                        )
                    )
        elif vendor_tax_extra or bool(tax_cfg.get("require_tax", False)):
            unreliable = True
            flags.append(
                "Taxes are excluded/required but no explicit gst_pct or tax_rate_pct "
                "is configured in tender.tax_config."
            )

        # 2. Explicit Freight & Delivery-Term Rule
        tender_term = (
            str(rate_card["delivery_term"]).strip().upper()
            if rate_card.get("delivery_term")
            else None
        )
        vendor_term = _detect_vendor_delivery_term(vendor.vendor_id, documents, rate_card)
        term_mismatch = bool(
            tender_term
            and vendor_term
            and vendor_term != tender_term
            and vendor_term in {"EXW", "FOB"}
            and tender_term in {"DDP", "DAP", "CIF", "CIP"}
        )

        freight_rate = rate_card.get("freight_rate_per_km_ton")
        distance_km = rate_card.get("distance_km")
        weight_tons = rate_card.get("weight_tons")
        freight_lump = rate_card.get("freight_lump_sum")
        apply_freight = bool(rate_card.get("apply_freight", False)) or term_mismatch

        if isinstance(freight_lump, (int, float)) and freight_lump > 0 and apply_freight:
            amt = round(float(freight_lump), 2)
            adjs.append(
                CostAdjustment(
                    adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                    tender_id=tender.tender_id,
                    vendor_id=vendor.vendor_id,
                    scope_item_id=None,
                    adjustment_kind=AdjustmentKind.TAX_FREIGHT,
                    amount_min=amt,
                    amount_expected=amt,
                    amount_max=amt,
                    currency=norm_currency,
                    assumption_text=(
                        f"Applied explicit rate_card.freight_lump_sum ({amt:.2f} {norm_currency})."
                    ),
                )
            )
        elif (
            apply_freight
            and all(isinstance(v, (int, float)) and v > 0 for v in (freight_rate, distance_km, weight_tons))
        ):
            amt = round(float(freight_rate) * float(distance_km) * float(weight_tons), 2)
            adjs.append(
                CostAdjustment(
                    adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                    tender_id=tender.tender_id,
                    vendor_id=vendor.vendor_id,
                    scope_item_id=None,
                    adjustment_kind=AdjustmentKind.TAX_FREIGHT,
                    amount_min=amt,
                    amount_expected=amt,
                    amount_max=amt,
                    currency=norm_currency,
                    assumption_text=(
                        f"Applied explicit freight rule: {freight_rate} * {distance_km} km * "
                        f"{weight_tons} tons = {amt:.2f} {norm_currency}."
                    ),
                )
            )
        elif term_mismatch:
            unreliable = True
            flags.append(
                f"Delivery term mismatch (vendor {vendor_term} vs tender {tender_term}) "
                "but explicit freight rates are missing from tender.rate_card."
            )

        # 3. Explicit Commissioning Days Rule
        comm_days = rate_card.get("commissioning_days")
        comm_rate = rate_card.get("commissioning_day_rate")
        if comm_rate is None:
            comm_rate = rate_card.get("commissioning_day_rate_inr")
        if isinstance(comm_days, (int, float)) and comm_days > 0:
            if isinstance(comm_rate, (int, float)) and comm_rate > 0:
                amt = round(float(comm_days) * float(comm_rate), 2)
                adjs.append(
                    CostAdjustment(
                        adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                        tender_id=tender.tender_id,
                        vendor_id=vendor.vendor_id,
                        scope_item_id=None,
                        adjustment_kind=AdjustmentKind.KNOWN_SCOPE_ADJUSTMENT,
                        amount_min=amt,
                        amount_expected=amt,
                        amount_max=amt,
                        currency=norm_currency,
                        assumption_text=(
                            f"Applied explicit commissioning rule: {comm_days} days * "
                            f"{comm_rate} = {amt:.2f} {norm_currency}."
                        ),
                    )
                )
            else:
                unreliable = True
                flags.append(
                    "commissioning_days is set in tender.rate_card without an explicit "
                    "commissioning_day_rate."
                )

        # 4. Explicit Factory Testing Fee Rule
        fat_fee = rate_card.get("factory_testing_fee")
        if isinstance(fat_fee, (int, float)) and fat_fee > 0:
            amt = round(float(fat_fee), 2)
            adjs.append(
                CostAdjustment(
                    adjustment_id=f"adj_{uuid.uuid4().hex[:12]}",
                    tender_id=tender.tender_id,
                    vendor_id=vendor.vendor_id,
                    scope_item_id=None,
                    adjustment_kind=AdjustmentKind.KNOWN_SCOPE_ADJUSTMENT,
                    amount_min=amt,
                    amount_expected=amt,
                    amount_max=amt,
                    currency=norm_currency,
                    assumption_text=(
                        f"Applied explicit rate_card.factory_testing_fee ({amt:.2f} {norm_currency})."
                    ),
                )
            )

        return adjs, flags, unreliable
