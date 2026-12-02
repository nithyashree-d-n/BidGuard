"""Evidence verification, deduplication, conflict detection, and escalation."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

from bidguard.core.exceptions import VerificationError
from bidguard.core.hashing import normalized_text_hash
from bidguard.knowledge.models import (
    Evidence,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeState,
    VendorResponse,
)
from bidguard.knowledge.store import KnowledgeStore
from bidguard.verification.nli import NLIAssessment, NLIClassifier
from bidguard.verification.retriever import HybridRetriever, RetrievedPassage

_QUALITY_ESCALATION_FLAGS = frozenset({"GARBLED_OCR_TEXT", "SCANNED_IMAGE_ONLY"})


class VerificationResult(BaseModel):
    """Aggregated verification result for a requirement against a single vendor's bid."""

    requirement_id: str
    vendor_id: str
    nli_label: NLILabel
    scope_state: ScopeState
    confidence: float
    escalated: bool
    escalation_reasons: list[str] = Field(default_factory=list)
    evidence_items: list[Evidence] = Field(default_factory=list)
    deduplicated_count: int = 0
    conflict_detected: bool = False


class EvidenceVerifier:
    """Orchestrates bidder-isolated retrieval, deduplication, NLI classification, and escalation."""

    def __init__(self, classifier: NLIClassifier | None = None) -> None:
        self.classifier = classifier or NLIClassifier()

    def verify_requirement(
        self,
        requirement: Requirement,
        vendor_id: str,
        retriever: HybridRetriever,
        *,
        scope_item_id: str | None = None,
        store: KnowledgeStore | None = None,
        top_k: int = 5,
    ) -> VerificationResult:
        """Verify a single requirement against a vendor's isolated HybridRetriever."""
        if retriever.vendor_id != vendor_id:
            raise VerificationError(
                f"Bidder isolation violation: retriever vendor_id={retriever.vendor_id!r} "
                f"does not match target vendor_id={vendor_id!r}."
            )

        query = f"{requirement.code} {requirement.title} {requirement.description}".strip()
        passages = retriever.retrieve(query, top_k=top_k)

        dedup_target_id = scope_item_id or requirement.requirement_id
        seen_hashes: dict[tuple[str, str], str] = {}
        deduplicated_count = 0

        unique_records: list[tuple[RetrievedPassage, NLIAssessment, Evidence]] = []
        duplicate_records: list[Evidence] = []

        for passage in passages:
            if passage.vendor_id is not None and passage.vendor_id != vendor_id:
                raise VerificationError(
                    f"Bidder isolation violation: retrieved passage from vendor_id={passage.vendor_id!r} "
                    f"during verification for vendor_id={vendor_id!r}."
                )

            text_hash = normalized_text_hash(passage.text)
            dedup_key = (text_hash, dedup_target_id)
            if dedup_key in seen_hashes:
                deduplicated_count += 1
                duplicate_records.append(
                    Evidence(
                        evidence_id=f"ev_{uuid.uuid4().hex[:12]}",
                        doc_version_id=passage.doc_version_id,
                        vendor_id=vendor_id,
                        page_number=passage.page_number,
                        char_start=passage.char_start,
                        char_end=passage.char_end,
                        bbox=passage.bbox,
                        quote_text=passage.text,
                        normalized_text_hash=text_hash,
                        nli_label=NLILabel.NOT_ESTABLISHED,
                        confidence=0.0,
                        deduplicated_from=seen_hashes[dedup_key],
                    )
                )
                continue

            assessment = self.classifier.classify(requirement, passage)
            ev = Evidence(
                evidence_id=f"ev_{uuid.uuid4().hex[:12]}",
                doc_version_id=passage.doc_version_id,
                vendor_id=vendor_id,
                page_number=passage.page_number,
                char_start=passage.char_start,
                char_end=passage.char_end,
                bbox=passage.bbox,
                quote_text=passage.text,
                normalized_text_hash=text_hash,
                nli_label=assessment.label,
                confidence=assessment.confidence,
                deduplicated_from=None,
            )
            seen_hashes[dedup_key] = ev.evidence_id
            unique_records.append((passage, assessment, ev))

        evidence_items = [ev for _, _, ev in unique_records]
        escalation_reasons: list[str] = []
        conflict_detected = False
        condition_text: str | None = None
        alternate_spec: str | None = None
        primary_ev_id: str | None = evidence_items[0].evidence_id if evidence_items else None

        if not unique_records:
            nli_label = NLILabel.NOT_ESTABLISHED
            scope_state = ScopeState.NOT_ADDRESSED
            confidence = 0.0
        else:
            supported = [
                (p, a, ev) for p, a, ev in unique_records if a.label == NLILabel.SUPPORTED
            ]
            contradicted = [
                (p, a, ev) for p, a, ev in unique_records if a.label == NLILabel.CONTRADICTED
            ]
            not_est = [
                (p, a, ev) for p, a, ev in unique_records if a.label == NLILabel.NOT_ESTABLISHED
            ]

            if supported and contradicted:
                conflict_detected = True
                nli_label = NLILabel.NOT_ESTABLISHED
                scope_state = ScopeState.CONFLICTING
                max_conf = max(a.confidence for _, a, _ in unique_records)
                confidence = round(min(0.45, max_conf * 0.5), 4)
                escalation_reasons.append(
                    "Conflicting statements detected across bid sections "
                    "(both SUPPORTED and CONTRADICTED evidence found)."
                )
            elif contradicted:
                _, best_a, best_ev = max(contradicted, key=lambda x: x[1].confidence)
                nli_label = NLILabel.CONTRADICTED
                scope_state = best_a.detected_scope_state
                confidence = best_a.confidence
                condition_text = best_a.condition_text
                alternate_spec = best_a.alternate_spec
                primary_ev_id = best_ev.evidence_id
            elif supported:
                _, best_a, best_ev = max(supported, key=lambda x: x[1].confidence)
                nli_label = NLILabel.SUPPORTED
                scope_state = best_a.detected_scope_state
                confidence = round(min(0.98, best_a.confidence + 0.03 * (len(supported) - 1)), 4)
                condition_text = best_a.condition_text
                alternate_spec = best_a.alternate_spec
                primary_ev_id = best_ev.evidence_id
            else:
                # Prefer specific non-NOT_ADDRESSED states (e.g., ALTERNATE, ALLOWANCE, UNPRICED)
                specific = [
                    item for item in not_est if item[1].detected_scope_state != ScopeState.NOT_ADDRESSED
                ]
                pool = specific if specific else not_est
                _, best_a, best_ev = max(pool, key=lambda x: x[1].confidence)
                nli_label = NLILabel.NOT_ESTABLISHED
                scope_state = best_a.detected_scope_state
                confidence = best_a.confidence
                condition_text = best_a.condition_text
                alternate_spec = best_a.alternate_spec
                primary_ev_id = best_ev.evidence_id

        # Mandatory escalation rules
        if requirement.category_tier == MaterialityTier.CRITICAL_SAFETY_STATUTORY:
            escalation_reasons.append(
                "Critical safety/statutory requirement requires mandatory human review."
            )

        if any(
            p.visual_review_required or any(f in _QUALITY_ESCALATION_FLAGS for f in p.quality_flags)
            for p, _, _ in unique_records
        ):
            escalation_reasons.append(
                "One or more retrieved pages require visual review or have OCR quality defects."
            )

        escalated = bool(escalation_reasons) or conflict_detected

        if store is not None:
            for ev in evidence_items:
                store.add_evidence(ev)
            for dup_ev in duplicate_records:
                store.add_evidence(dup_ev)
            store.add_vendor_response(
                VendorResponse(
                    response_id=f"resp_{uuid.uuid4().hex[:12]}",
                    tender_id=requirement.tender_id,
                    vendor_id=vendor_id,
                    scope_item_id=scope_item_id,
                    requirement_id=requirement.requirement_id,
                    scope_state=scope_state,
                    condition_text=condition_text,
                    alternate_spec=alternate_spec,
                    evidence_id=primary_ev_id,
                    escalated=escalated,
                    notes="; ".join(escalation_reasons) if escalation_reasons else None,
                )
            )

        return VerificationResult(
            requirement_id=requirement.requirement_id,
            vendor_id=vendor_id,
            nli_label=nli_label,
            scope_state=scope_state,
            confidence=confidence,
            escalated=escalated,
            escalation_reasons=escalation_reasons,
            evidence_items=evidence_items,
            deduplicated_count=deduplicated_count,
            conflict_detected=conflict_detected,
        )
