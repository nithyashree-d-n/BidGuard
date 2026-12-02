"""Multi-Criteria Decision Analysis (MCDA) scoring and ranking for BidGuard Layer 5."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bidguard.agents.bid_leveler import LeveledBidResult
from bidguard.agents.spec_guard import VendorSpecMatrix
from bidguard.decision.models import (
    BidderMCDAProfile,
    CriterionScore,
    GateEvaluationSummary,
    MCDARankingResult,
    VendorCriterionInput,
    VendorGateEvaluation,
    default_mcda_weights,
)
from bidguard.knowledge.models import GateVerdict

CRITERIA_ORDER: tuple[str, ...] = ("cost", "technical", "delivery", "vendor", "warranty")


def normalize_mcda_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    """Validate and normalize MCDA criterion weights so they sum to 1.0."""
    if weights is None:
        return default_mcda_weights()

    unknown_keys = set(weights.keys()) - set(CRITERIA_ORDER)
    if unknown_keys:
        raise ValueError(f"Unknown MCDA criteria in weights: {sorted(unknown_keys)}")

    normalized_raw: dict[str, float] = {}
    for criterion in CRITERIA_ORDER:
        val = float(weights.get(criterion, 0.0))
        if val < 0.0:
            raise ValueError(f"MCDA weight for '{criterion}' must be non-negative, got {val}")
        normalized_raw[criterion] = val

    total = sum(normalized_raw.values())
    if total <= 0.0:
        raise ValueError("Sum of MCDA weights must be greater than 0")

    return {criterion: normalized_raw[criterion] / total for criterion in CRITERIA_ORDER}


def _index_leveled_bids(
    leveled_bids: Mapping[str, LeveledBidResult] | Sequence[LeveledBidResult],
) -> dict[str, LeveledBidResult]:
    if isinstance(leveled_bids, Mapping):
        return dict(leveled_bids)
    return {bid.vendor_id: bid for bid in leveled_bids}


def _index_spec_matrices(
    spec_matrices: Mapping[str, VendorSpecMatrix] | Sequence[VendorSpecMatrix],
) -> dict[str, VendorSpecMatrix]:
    if isinstance(spec_matrices, Mapping):
        return dict(spec_matrices)
    return {matrix.vendor_id: matrix for matrix in spec_matrices}


def _clamp_score(value: float) -> float:
    return min(100.0, max(0.0, float(value)))


def _build_exclusion_reasons(evaluation: VendorGateEvaluation) -> list[str]:
    reasons = [
        f"{exc.gate_id} ({exc.gate_category}): {exc.rule_triggered}"
        for exc in evaluation.exclusions
    ]
    if not reasons:
        reasons.append(f"Excluded by mandatory gate verdict: {evaluation.effective_verdict.value}")
    return reasons


class MCDAScorer:
    """Transparent weighted MCDA scorer for gate-eligible bidders."""

    def __init__(self, weights: Mapping[str, float] | None = None) -> None:
        self.default_weights = normalize_mcda_weights(weights)

    def rank_bidders(
        self,
        tender_id: str,
        gate_summary: GateEvaluationSummary,
        leveled_bids: Mapping[str, LeveledBidResult] | Sequence[LeveledBidResult],
        spec_matrices: Mapping[str, VendorSpecMatrix] | Sequence[VendorSpecMatrix],
        criterion_inputs: Mapping[str, VendorCriterionInput] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> MCDARankingResult:
        """Score gate-eligible bidders on 0-100 criteria and return ranked/excluded profiles."""
        applied_weights = (
            normalize_mcda_weights(weights) if weights is not None else dict(self.default_weights)
        )
        bids_by_vendor = _index_leveled_bids(leveled_bids)
        specs_by_vendor = _index_spec_matrices(spec_matrices)
        inputs_by_vendor = dict(criterion_inputs) if criterion_inputs is not None else {}

        eligible_evals: list[VendorGateEvaluation] = []
        excluded_bidders: list[BidderMCDAProfile] = []

        for evaluation in gate_summary.evaluations:
            if evaluation.eligible_for_ranking:
                eligible_evals.append(evaluation)
            else:
                excluded_bidders.append(
                    BidderMCDAProfile(
                        vendor_id=evaluation.vendor_id,
                        vendor_name=evaluation.vendor_name,
                        eligible=False,
                        gate_verdict=evaluation.effective_verdict,
                        rank=None,
                        total_score=None,
                        criteria={},
                        is_complete=False,
                        exclusion_reasons=_build_exclusion_reasons(evaluation),
                    )
                )

        valid_costs = [
            bids_by_vendor[ev.vendor_id].evaluated_cost_expected
            for ev in eligible_evals
            if ev.vendor_id in bids_by_vendor
            and bids_by_vendor[ev.vendor_id].evaluated_cost_expected is not None
            and bids_by_vendor[ev.vendor_id].evaluated_cost_expected > 0.0
        ]
        min_cost = min(valid_costs) if valid_costs else None

        ranked_bidders: list[BidderMCDAProfile] = []
        for evaluation in eligible_evals:
            vendor_id = evaluation.vendor_id
            bid = bids_by_vendor.get(vendor_id)
            spec_matrix = specs_by_vendor.get(vendor_id)
            vendor_input = inputs_by_vendor.get(vendor_id)

            missing_inputs: list[str] = []
            unreliable_inputs: list[str] = []
            criteria: dict[str, CriterionScore] = {}

            # 1. Cost criterion
            cost_weight = applied_weights["cost"]
            if (
                bid is None
                or bid.evaluated_cost_expected is None
                or bid.evaluated_cost_expected <= 0.0
                or min_cost is None
            ):
                missing_inputs.append("cost")
                criteria["cost"] = CriterionScore(
                    criterion="cost",
                    weight=cost_weight,
                    raw_value=bid.evaluated_cost_expected if bid is not None else None,
                    normalized_score=0.0,
                    weighted_contribution=0.0,
                    status="MISSING",
                    notes="Evaluated expected cost is missing or non-positive.",
                )
            else:
                vendor_cost = float(bid.evaluated_cost_expected)
                norm_cost = _clamp_score((min_cost / vendor_cost) * 100.0)
                if not bid.reliable_total:
                    cost_status = "UNRELIABLE"
                    unreliable_inputs.append("cost")
                    cost_note = "Evaluated cost flagged as unreliable by BidLeveler."
                else:
                    cost_status = "VERIFIED"
                    cost_note = None
                criteria["cost"] = CriterionScore(
                    criterion="cost",
                    weight=cost_weight,
                    raw_value=vendor_cost,
                    normalized_score=norm_cost,
                    weighted_contribution=norm_cost * cost_weight,
                    status=cost_status,
                    notes=cost_note,
                )

            # 2. Technical criterion
            tech_weight = applied_weights["technical"]
            tech_override = vendor_input.technical_score_override if vendor_input else None
            tech_unreliable_flag = (
                (vendor_input is not None and not vendor_input.technical_reliable)
                or (
                    spec_matrix is not None
                    and (spec_matrix.requires_human_signoff or bool(spec_matrix.unreliable_requirements))
                )
            )
            if tech_override is not None:
                norm_tech = _clamp_score(tech_override)
                if tech_unreliable_flag:
                    tech_status = "UNRELIABLE"
                    unreliable_inputs.append("technical")
                else:
                    tech_status = "VERIFIED"
                criteria["technical"] = CriterionScore(
                    criterion="technical",
                    weight=tech_weight,
                    raw_value=float(tech_override),
                    normalized_score=norm_tech,
                    weighted_contribution=norm_tech * tech_weight,
                    status=tech_status,
                    notes="Technical score provided via override.",
                )
            elif spec_matrix is None or len(spec_matrix.evaluations) == 0:
                missing_inputs.append("technical")
                criteria["technical"] = CriterionScore(
                    criterion="technical",
                    weight=tech_weight,
                    raw_value=None,
                    normalized_score=0.0,
                    weighted_contribution=0.0,
                    status="MISSING",
                    notes="No evaluated technical requirements available.",
                )
            else:
                points = 0.0
                for req_eval in spec_matrix.evaluations:
                    if req_eval.verdict == GateVerdict.PASS_GATES:
                        points += 1.0
                    elif req_eval.verdict == GateVerdict.CONDITIONAL:
                        points += 0.5
                raw_tech = (points / len(spec_matrix.evaluations)) * 100.0
                norm_tech = _clamp_score(raw_tech)
                if tech_unreliable_flag:
                    tech_status = "UNRELIABLE"
                    unreliable_inputs.append("technical")
                    tech_note = "SpecGuard matrix has unreliable requirements or requires human sign-off."
                else:
                    tech_status = "VERIFIED"
                    tech_note = None
                criteria["technical"] = CriterionScore(
                    criterion="technical",
                    weight=tech_weight,
                    raw_value=raw_tech,
                    normalized_score=norm_tech,
                    weighted_contribution=norm_tech * tech_weight,
                    status=tech_status,
                    notes=tech_note,
                )

            # 3. Supplemental criteria: delivery, vendor, warranty
            for crit_name, score_attr, reliable_attr in (
                ("delivery", "delivery_score", "delivery_reliable"),
                ("vendor", "vendor_score", "vendor_reliable"),
                ("warranty", "warranty_score", "warranty_reliable"),
            ):
                crit_weight = applied_weights[crit_name]
                raw_val = getattr(vendor_input, score_attr) if vendor_input is not None else None
                if raw_val is None:
                    missing_inputs.append(crit_name)
                    criteria[crit_name] = CriterionScore(
                        criterion=crit_name,  # type: ignore[arg-type]
                        weight=crit_weight,
                        raw_value=None,
                        normalized_score=0.0,
                        weighted_contribution=0.0,
                        status="MISSING",
                        notes=f"Missing {crit_name} criterion input.",
                    )
                else:
                    norm_val = _clamp_score(raw_val)
                    is_rel = bool(getattr(vendor_input, reliable_attr))
                    if not is_rel:
                        crit_status = "UNRELIABLE"
                        unreliable_inputs.append(crit_name)
                        crit_note = f"{crit_name.capitalize()} input flagged as unreliable."
                    else:
                        crit_status = "VERIFIED"
                        crit_note = None
                    criteria[crit_name] = CriterionScore(
                        criterion=crit_name,  # type: ignore[arg-type]
                        weight=crit_weight,
                        raw_value=float(raw_val),
                        normalized_score=norm_val,
                        weighted_contribution=norm_val * crit_weight,
                        status=crit_status,
                        notes=crit_note,
                    )

            is_complete = len(missing_inputs) == 0 and len(unreliable_inputs) == 0
            total_score = sum(c.weighted_contribution for c in criteria.values())

            ranked_bidders.append(
                BidderMCDAProfile(
                    vendor_id=vendor_id,
                    vendor_name=evaluation.vendor_name,
                    eligible=True,
                    gate_verdict=evaluation.effective_verdict,
                    rank=None,
                    total_score=total_score,
                    criteria=criteria,
                    missing_inputs=missing_inputs,
                    unreliable_inputs=unreliable_inputs,
                    is_complete=is_complete,
                    exclusion_reasons=[],
                )
            )

        ranked_bidders.sort(
            key=lambda b: (-(b.total_score if b.total_score is not None else 0.0), b.vendor_id)
        )
        for idx, profile in enumerate(ranked_bidders, start=1):
            profile.rank = idx

        winner_vendor_id = ranked_bidders[0].vendor_id if ranked_bidders else None
        winner_vendor_name = ranked_bidders[0].vendor_name if ranked_bidders else None

        comparison_reliable = all(b.is_complete for b in ranked_bidders)
        reliability_warnings: list[str] = []
        if not ranked_bidders:
            reliability_warnings.append("No eligible bidders available for MCDA ranking.")
        for profile in ranked_bidders:
            if profile.missing_inputs:
                reliability_warnings.append(
                    f"Bidder {profile.vendor_id} ({profile.vendor_name}) is missing inputs for: "
                    f"{', '.join(profile.missing_inputs)}."
                )
            if profile.unreliable_inputs:
                reliability_warnings.append(
                    f"Bidder {profile.vendor_id} ({profile.vendor_name}) has unreliable inputs for: "
                    f"{', '.join(profile.unreliable_inputs)}."
                )

        return MCDARankingResult(
            tender_id=tender_id,
            applied_weights=applied_weights,
            winner_vendor_id=winner_vendor_id,
            winner_vendor_name=winner_vendor_name,
            ranked_bidders=ranked_bidders,
            excluded_bidders=excluded_bidders,
            comparison_reliable=comparison_reliable,
            reliability_warnings=reliability_warnings,
        )


def rank_bidders(
    tender_id: str,
    gate_summary: GateEvaluationSummary,
    leveled_bids: Mapping[str, LeveledBidResult] | Sequence[LeveledBidResult],
    spec_matrices: Mapping[str, VendorSpecMatrix] | Sequence[VendorSpecMatrix],
    criterion_inputs: Mapping[str, VendorCriterionInput] | None = None,
    weights: Mapping[str, float] | None = None,
) -> MCDARankingResult:
    """Convenience function to run MCDA ranking with optional custom weights."""
    return MCDAScorer(weights=weights).rank_bidders(
        tender_id=tender_id,
        gate_summary=gate_summary,
        leveled_bids=leveled_bids,
        spec_matrices=spec_matrices,
        criterion_inputs=criterion_inputs,
        weights=weights,
    )
