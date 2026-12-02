"""Mandatory Technical, Safety, and Corporate Gate Evaluator (BidGuard Layer 5)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from bidguard.agents.spec_guard import RequirementEvaluation, VendorSpecMatrix
from bidguard.decision.models import (
    GateEvaluationSummary,
    GateExclusionEvidence,
    HumanOverrideRecord,
    VendorGateEvaluation,
)
from bidguard.knowledge.models import (
    GateDecision,
    GateVerdict,
    MaterialityTier,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore

_DISQUALIFYING_VENDOR_STATUSES = frozenset(
    {"BLACKLISTED", "SUSPENDED", "DISQUALIFIED", "DEBARRED"}
)


def _new_gate_id() -> str:
    """Generate a unique gate decision identifier."""
    return f"gate-{uuid.uuid4().hex[:12]}"


def _classify_gate_category(
    eval_row: RequirementEvaluation,
) -> Literal["TECHNICAL", "SAFETY"]:
    """Classify a technical/statutory requirement into SAFETY or TECHNICAL."""
    if eval_row.category_tier == MaterialityTier.CRITICAL_SAFETY_STATUTORY:
        return "SAFETY"
    text = f"{eval_row.rule_triggered} {eval_row.title}".lower()
    if "safety" in text or "statutory" in text:
        return "SAFETY"
    return "TECHNICAL"


def _normalize_spec_matrices(
    spec_matrices: Mapping[str, VendorSpecMatrix]
    | Sequence[VendorSpecMatrix]
    | None,
) -> dict[str, VendorSpecMatrix]:
    """Normalize spec_matrices into a vendor_id -> VendorSpecMatrix mapping."""
    if spec_matrices is None:
        return {}
    if isinstance(spec_matrices, Mapping):
        return dict(spec_matrices)
    return {matrix.vendor_id: matrix for matrix in spec_matrices}


class GateEvaluator:
    """Evaluates mandatory Technical, Safety, and Corporate gates before MCDA ranking."""

    def __init__(self, store: KnowledgeStore | None = None) -> None:
        self.store = store

    def evaluate(
        self,
        tender: Tender,
        vendors: Sequence[Vendor],
        spec_matrices: Mapping[str, VendorSpecMatrix]
        | Sequence[VendorSpecMatrix]
        | None = None,
        corporate_checks: Mapping[str, Mapping[str, Any]] | None = None,
        human_overrides: Sequence[HumanOverrideRecord] | None = None,
        store: KnowledgeStore | None = None,
    ) -> GateEvaluationSummary:
        """Evaluate mandatory gates for every vendor in a tender."""
        matrix_by_vendor = _normalize_spec_matrices(spec_matrices)
        active_store = store if store is not None else self.store

        evaluations: list[VendorGateEvaluation] = []
        eligible_vendor_ids: list[str] = []
        excluded_vendor_ids: list[str] = []

        for vendor in vendors:
            vendor_eval = self.evaluate_vendor(
                tender=tender,
                vendor=vendor,
                spec_matrix=matrix_by_vendor.get(vendor.vendor_id),
                corporate_check=(corporate_checks or {}).get(vendor.vendor_id),
                human_overrides=human_overrides,
                store=active_store,
            )
            evaluations.append(vendor_eval)
            if vendor_eval.eligible_for_ranking:
                eligible_vendor_ids.append(vendor.vendor_id)
            else:
                excluded_vendor_ids.append(vendor.vendor_id)

        return GateEvaluationSummary(
            tender_id=tender.tender_id,
            evaluations=evaluations,
            eligible_vendor_ids=eligible_vendor_ids,
            excluded_vendor_ids=excluded_vendor_ids,
        )

    def evaluate_vendor(
        self,
        tender: Tender,
        vendor: Vendor,
        spec_matrix: VendorSpecMatrix | None = None,
        corporate_check: Mapping[str, Any] | None = None,
        human_overrides: Sequence[HumanOverrideRecord] | None = None,
        store: KnowledgeStore | None = None,
    ) -> VendorGateEvaluation:
        """Evaluate mandatory gates and apply any explicit human overrides for one vendor."""
        automated_decisions: list[GateDecision] = []
        exclusions: list[GateExclusionEvidence] = []

        # Map SpecGuard gate_id -> requirement_id so overrides referencing SpecGuard gate_ids also match.
        spec_gate_to_req: dict[str, str] = {}
        if spec_matrix is not None:
            for gd in spec_matrix.gate_decisions:
                if gd.requirement_id is not None:
                    spec_gate_to_req[gd.gate_id] = gd.requirement_id

            for eval_row in spec_matrix.evaluations:
                if eval_row.verdict == GateVerdict.FAIL_GATES:
                    gate_id = _new_gate_id()
                    evidence_id = (
                        eval_row.evidence_ids[0] if eval_row.evidence_ids else None
                    )
                    category = _classify_gate_category(eval_row)
                    exclusions.append(
                        GateExclusionEvidence(
                            gate_id=gate_id,
                            gate_category=category,
                            requirement_id=eval_row.requirement_id,
                            code=eval_row.code,
                            verdict=GateVerdict.FAIL_GATES,
                            rule_triggered=eval_row.rule_triggered,
                            evidence_id=evidence_id,
                            source_locations=list(eval_row.source_locations),
                            overridden=False,
                        )
                    )
                    automated_decisions.append(
                        GateDecision(
                            gate_id=gate_id,
                            tender_id=tender.tender_id,
                            vendor_id=vendor.vendor_id,
                            requirement_id=eval_row.requirement_id,
                            verdict=GateVerdict.FAIL_GATES,
                            rule_triggered=eval_row.rule_triggered,
                            evidence_id=evidence_id,
                        )
                    )
                elif eval_row.verdict == GateVerdict.CONDITIONAL:
                    gate_id = _new_gate_id()
                    evidence_id = (
                        eval_row.evidence_ids[0] if eval_row.evidence_ids else None
                    )
                    automated_decisions.append(
                        GateDecision(
                            gate_id=gate_id,
                            tender_id=tender.tender_id,
                            vendor_id=vendor.vendor_id,
                            requirement_id=eval_row.requirement_id,
                            verdict=GateVerdict.CONDITIONAL,
                            rule_triggered=eval_row.rule_triggered,
                            evidence_id=evidence_id,
                        )
                    )

        # Mandatory Corporate Gates
        self._evaluate_corporate_gates(
            tender=tender,
            vendor=vendor,
            corporate_check=corporate_check,
            decisions=automated_decisions,
            exclusions=exclusions,
        )

        # Determine automated_verdict before any human overrides.
        if any(d.verdict == GateVerdict.FAIL_GATES for d in automated_decisions):
            automated_verdict = GateVerdict.FAIL_GATES
        elif any(d.verdict == GateVerdict.CONDITIONAL for d in automated_decisions):
            automated_verdict = GateVerdict.CONDITIONAL
        else:
            automated_verdict = GateVerdict.PASS_GATES
            automated_decisions.append(
                GateDecision(
                    gate_id=_new_gate_id(),
                    tender_id=tender.tender_id,
                    vendor_id=vendor.vendor_id,
                    requirement_id=None,
                    verdict=GateVerdict.PASS_GATES,
                    rule_triggered="ALL_MANDATORY_GATES_PASSED",
                )
            )

        all_decisions = list(automated_decisions)
        overrides_applied: list[HumanOverrideRecord] = []

        # Track effective verdict per automated decision index so partial overrides work accurately.
        effective_decision_verdicts: list[GateVerdict] = [
            d.verdict for d in automated_decisions
        ]
        vendor_level_verdicts: list[GateVerdict] = []

        vendor_overrides = [
            ov for ov in (human_overrides or []) if ov.vendor_id == vendor.vendor_id
        ]
        for ov in vendor_overrides:
            is_vendor_level = ov.gate_id is None and ov.requirement_id is None
            resolved_req_id = ov.requirement_id
            if resolved_req_id is None and ov.gate_id in spec_gate_to_req:
                resolved_req_id = spec_gate_to_req[ov.gate_id]

            matched_evidence_id: str | None = None
            for excl in exclusions:
                if is_vendor_level or self._matches_override(
                    gate_id=excl.gate_id,
                    requirement_id=excl.requirement_id,
                    override=ov,
                    resolved_req_id=resolved_req_id,
                ):
                    excl.overridden = True
                    if matched_evidence_id is None:
                        matched_evidence_id = excl.evidence_id

            for idx, dec in enumerate(automated_decisions):
                if is_vendor_level or self._matches_override(
                    gate_id=dec.gate_id,
                    requirement_id=dec.requirement_id,
                    override=ov,
                    resolved_req_id=resolved_req_id,
                ):
                    effective_decision_verdicts[idx] = ov.new_verdict

            if is_vendor_level:
                vendor_level_verdicts.append(ov.new_verdict)

            overrides_applied.append(ov)
            all_decisions.append(
                GateDecision(
                    gate_id=_new_gate_id(),
                    tender_id=tender.tender_id,
                    vendor_id=vendor.vendor_id,
                    requirement_id=resolved_req_id,
                    verdict=ov.new_verdict,
                    rule_triggered="HUMAN_OVERRIDE",
                    evidence_id=matched_evidence_id,
                    human_override=True,
                    override_reason=f"[{ov.override_by} @ {ov.override_at}] {ov.reason}",
                    decided_at=ov.override_at,
                )
            )

        combined_verdicts = effective_decision_verdicts + vendor_level_verdicts
        if any(v == GateVerdict.FAIL_GATES for v in combined_verdicts):
            effective_verdict = GateVerdict.FAIL_GATES
        elif any(v == GateVerdict.CONDITIONAL for v in combined_verdicts):
            effective_verdict = GateVerdict.CONDITIONAL
        else:
            effective_verdict = GateVerdict.PASS_GATES

        active_store = store if store is not None else self.store
        if active_store is not None:
            for decision in all_decisions:
                active_store.add_gate_decision(decision)

        return VendorGateEvaluation(
            tender_id=tender.tender_id,
            vendor_id=vendor.vendor_id,
            vendor_name=vendor.name,
            automated_verdict=automated_verdict,
            effective_verdict=effective_verdict,
            eligible_for_ranking=effective_verdict != GateVerdict.FAIL_GATES,
            gate_decisions=all_decisions,
            exclusions=exclusions,
            overrides_applied=overrides_applied,
        )

    def _evaluate_corporate_gates(
        self,
        tender: Tender,
        vendor: Vendor,
        corporate_check: Mapping[str, Any] | None,
        decisions: list[GateDecision],
        exclusions: list[GateExclusionEvidence],
    ) -> None:
        """Evaluate mandatory corporate eligibility gates for a single vendor."""
        checks = corporate_check or {}
        raw_evidence_id = checks.get("evidence_id")
        evidence_id = raw_evidence_id if isinstance(raw_evidence_id, str) else None
        raw_locations = checks.get("source_locations")
        source_locations = (
            list(raw_locations) if isinstance(raw_locations, Sequence) else []
        )

        def _record_corporate_failure(code: str, rule_triggered: str) -> None:
            gate_id = _new_gate_id()
            exclusions.append(
                GateExclusionEvidence(
                    gate_id=gate_id,
                    gate_category="CORPORATE",
                    requirement_id=None,
                    code=code,
                    verdict=GateVerdict.FAIL_GATES,
                    rule_triggered=rule_triggered,
                    evidence_id=evidence_id,
                    source_locations=list(source_locations),
                    overridden=False,
                )
            )
            decisions.append(
                GateDecision(
                    gate_id=gate_id,
                    tender_id=tender.tender_id,
                    vendor_id=vendor.vendor_id,
                    requirement_id=None,
                    verdict=GateVerdict.FAIL_GATES,
                    rule_triggered=rule_triggered,
                    evidence_id=evidence_id,
                )
            )

        status_upper = (vendor.status or "").strip().upper()
        if status_upper in _DISQUALIFYING_VENDOR_STATUSES:
            _record_corporate_failure(
                code="VENDOR_STATUS",
                rule_triggered="CORPORATE_VENDOR_STATUS_FAILED",
            )

        if checks.get("blacklisted") is True:
            _record_corporate_failure(
                code="BLACKLISTED",
                rule_triggered="CORPORATE_BLACKLISTED",
            )

        if checks.get("tax_clearance") is False:
            _record_corporate_failure(
                code="TAX_CLEARANCE",
                rule_triggered="CORPORATE_TAX_CLEARANCE_FAILED",
            )

        if checks.get("registration_valid") is False:
            _record_corporate_failure(
                code="REGISTRATION_VALID",
                rule_triggered="CORPORATE_REGISTRATION_INVALID",
            )

        rate_card = tender.rate_card or {}
        require_gstin = bool(
            checks.get("require_gstin") or rate_card.get("require_gstin")
        )
        require_cin = bool(checks.get("require_cin") or rate_card.get("require_cin"))

        if require_gstin and not (vendor.gstin and vendor.gstin.strip()):
            _record_corporate_failure(
                code="GSTIN",
                rule_triggered="CORPORATE_GSTIN_MISSING",
            )

        if require_cin and not (vendor.cin and vendor.cin.strip()):
            _record_corporate_failure(
                code="CIN",
                rule_triggered="CORPORATE_CIN_MISSING",
            )

    @staticmethod
    def _matches_override(
        gate_id: str,
        requirement_id: str | None,
        override: HumanOverrideRecord,
        resolved_req_id: str | None,
    ) -> bool:
        """Check whether a targeted HumanOverrideRecord matches a gate/requirement."""
        if override.gate_id is not None and gate_id == override.gate_id:
            return True
        if resolved_req_id is not None and requirement_id == resolved_req_id:
            return True
        return False


def evaluate_gates(
    tender: Tender,
    vendors: Sequence[Vendor],
    spec_matrices: Mapping[str, VendorSpecMatrix]
    | Sequence[VendorSpecMatrix]
    | None = None,
    corporate_checks: Mapping[str, Mapping[str, Any]] | None = None,
    human_overrides: Sequence[HumanOverrideRecord] | None = None,
    store: KnowledgeStore | None = None,
) -> GateEvaluationSummary:
    """Convenience function to evaluate mandatory gates across all tender bidders."""
    return GateEvaluator(store=store).evaluate(
        tender=tender,
        vendors=vendors,
        spec_matrices=spec_matrices,
        corporate_checks=corporate_checks,
        human_overrides=human_overrides,
        store=store,
    )


__all__ = ["GateEvaluator", "evaluate_gates"]
