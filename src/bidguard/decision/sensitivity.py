"""Sensitivity analysis for MCDA cost assumptions and criterion weightings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bidguard.agents.bid_leveler import LeveledBidResult
from bidguard.agents.spec_guard import VendorSpecMatrix
from bidguard.decision.mcda import MCDAScorer, _index_leveled_bids
from bidguard.decision.models import (
    GateEvaluationSummary,
    MCDARankingResult,
    SensitivityAnalysisResult,
    SensitivityScenarioResult,
    VendorCriterionInput,
)


def default_alternative_weightings() -> dict[str, dict[str, float]]:
    """Return standard alternative MCDA weighting profiles for sensitivity testing."""
    return {
        "cost_focused": {
            "cost": 0.50,
            "technical": 0.25,
            "delivery": 0.10,
            "vendor": 0.10,
            "warranty": 0.05,
        },
        "technical_focused": {
            "cost": 0.20,
            "technical": 0.45,
            "delivery": 0.15,
            "vendor": 0.15,
            "warranty": 0.05,
        },
        "delivery_focused": {
            "cost": 0.25,
            "technical": 0.25,
            "delivery": 0.30,
            "vendor": 0.15,
            "warranty": 0.05,
        },
        "equal_weights": {
            "cost": 0.20,
            "technical": 0.20,
            "delivery": 0.20,
            "vendor": 0.20,
            "warranty": 0.20,
        },
    }


def _shift_bid_adjustments(
    bids_by_vendor: dict[str, LeveledBidResult],
    eligible_vendor_ids: set[str],
    shift_pct: float,
) -> dict[str, LeveledBidResult]:
    shifted: dict[str, LeveledBidResult] = {}
    for vendor_id, bid in bids_by_vendor.items():
        if vendor_id in eligible_vendor_ids and bid.evaluated_cost_expected is not None:
            adjustments_total = (
                bid.known_scope_adjustments
                + bid.tax_freight_adjustments
                + bid.uncertain_risk_expected
            )
            new_cost = max(bid.evaluated_cost_expected + adjustments_total * shift_pct, 1e-6)
            shifted[vendor_id] = bid.model_copy(update={"evaluated_cost_expected": new_cost})
        else:
            shifted[vendor_id] = bid
    return shifted


def _shift_bid_costs_by_vendor(
    bids_by_vendor: dict[str, LeveledBidResult],
    pct_by_vendor: dict[str, float],
) -> dict[str, LeveledBidResult]:
    shifted: dict[str, LeveledBidResult] = {}
    for vendor_id, bid in bids_by_vendor.items():
        pct = pct_by_vendor.get(vendor_id)
        if pct is not None and bid.evaluated_cost_expected is not None:
            new_cost = max(bid.evaluated_cost_expected * (1.0 + pct), 1e-6)
            shifted[vendor_id] = bid.model_copy(update={"evaluated_cost_expected": new_cost})
        else:
            shifted[vendor_id] = bid
    return shifted


def _to_scenario_result(
    scenario_name: str,
    scenario_type: str,
    parameters: dict[str, object],
    baseline_winner_id: str | None,
    ranking: MCDARankingResult,
) -> SensitivityScenarioResult:
    scenario_winner_id = ranking.winner_vendor_id
    return SensitivityScenarioResult(
        scenario_name=scenario_name,
        scenario_type=scenario_type,  # type: ignore[arg-type]
        parameters=parameters,
        baseline_winner_id=baseline_winner_id,
        scenario_winner_id=scenario_winner_id,
        winner_flipped=(
            baseline_winner_id is not None and scenario_winner_id != baseline_winner_id
        ),
        ranked_order=[b.vendor_id for b in ranking.ranked_bidders],
        top_scores={
            b.vendor_id: b.total_score
            for b in ranking.ranked_bidders
            if b.total_score is not None
        },
    )


class SensitivityAnalyzer:
    """Runs cost-assumption and weight-profile sensitivity analysis on MCDA rankings."""

    def __init__(self, scorer: MCDAScorer | None = None) -> None:
        self.scorer = scorer or MCDAScorer()

    def analyze(
        self,
        tender_id: str,
        gate_summary: GateEvaluationSummary,
        leveled_bids: Mapping[str, LeveledBidResult] | Sequence[LeveledBidResult],
        spec_matrices: Mapping[str, VendorSpecMatrix] | Sequence[VendorSpecMatrix],
        criterion_inputs: Mapping[str, VendorCriterionInput] | None = None,
        baseline_weights: Mapping[str, float] | None = None,
        alternative_weightings: Mapping[str, Mapping[str, float]] | None = None,
        cost_shift_pct: float = 0.10,
    ) -> SensitivityAnalysisResult:
        """Evaluate whether ±cost_shift_pct or alternative weightings flip the baseline winner."""
        bids_by_vendor = _index_leveled_bids(leveled_bids)
        baseline_ranking = self.scorer.rank_bidders(
            tender_id=tender_id,
            gate_summary=gate_summary,
            leveled_bids=bids_by_vendor,
            spec_matrices=spec_matrices,
            criterion_inputs=criterion_inputs,
            weights=baseline_weights,
        )
        baseline_winner_id = baseline_ranking.winner_vendor_id

        if baseline_winner_id is None:
            return SensitivityAnalysisResult(
                tender_id=tender_id,
                baseline_winner_id=None,
                any_flip_detected=False,
                flip_scenarios=[],
                all_scenarios=[],
            )

        eligible_ids = {b.vendor_id for b in baseline_ranking.ranked_bidders}
        all_scenarios: list[SensitivityScenarioResult] = []

        # 1. Uniform ±cost_shift_pct shifts on cost adjustments for all eligible bidders
        for label, shift in (
            (f"cost_adjustments_minus_{int(round(cost_shift_pct * 100))}pct", -cost_shift_pct),
            (f"cost_adjustments_plus_{int(round(cost_shift_pct * 100))}pct", cost_shift_pct),
        ):
            shifted_bids = _shift_bid_adjustments(bids_by_vendor, eligible_ids, shift)
            ranking = self.scorer.rank_bidders(
                tender_id=tender_id,
                gate_summary=gate_summary,
                leveled_bids=shifted_bids,
                spec_matrices=spec_matrices,
                criterion_inputs=criterion_inputs,
                weights=baseline_weights,
            )
            all_scenarios.append(
                _to_scenario_result(
                    scenario_name=label,
                    scenario_type="COST_SHIFT",
                    parameters={"mode": "uniform_adjustments", "shift_pct": shift},
                    baseline_winner_id=baseline_winner_id,
                    ranking=ranking,
                )
            )

        # 2. Asymmetric ±cost_shift_pct on baseline winner (+pct) and others (-pct)
        asymmetric_pcts = {
            vid: (cost_shift_pct if vid == baseline_winner_id else -cost_shift_pct)
            for vid in eligible_ids
        }
        asym_bids = _shift_bid_costs_by_vendor(bids_by_vendor, asymmetric_pcts)
        asym_ranking = self.scorer.rank_bidders(
            tender_id=tender_id,
            gate_summary=gate_summary,
            leveled_bids=asym_bids,
            spec_matrices=spec_matrices,
            criterion_inputs=criterion_inputs,
            weights=baseline_weights,
        )
        all_scenarios.append(
            _to_scenario_result(
                scenario_name="asymmetric_winner_plus_others_minus",
                scenario_type="COST_SHIFT",
                parameters={
                    "mode": "asymmetric_winner_vs_others",
                    "winner_shift_pct": cost_shift_pct,
                    "others_shift_pct": -cost_shift_pct,
                },
                baseline_winner_id=baseline_winner_id,
                ranking=asym_ranking,
            )
        )

        # 3. Runner-up -cost_shift_pct
        if len(baseline_ranking.ranked_bidders) >= 2:
            runner_up_id = baseline_ranking.ranked_bidders[1].vendor_id
            runner_bids = _shift_bid_costs_by_vendor(
                bids_by_vendor, {runner_up_id: -cost_shift_pct}
            )
            runner_ranking = self.scorer.rank_bidders(
                tender_id=tender_id,
                gate_summary=gate_summary,
                leveled_bids=runner_bids,
                spec_matrices=spec_matrices,
                criterion_inputs=criterion_inputs,
                weights=baseline_weights,
            )
            all_scenarios.append(
                _to_scenario_result(
                    scenario_name="runner_up_cost_minus",
                    scenario_type="COST_SHIFT",
                    parameters={
                        "mode": "runner_up_shift",
                        "runner_up_vendor_id": runner_up_id,
                        "shift_pct": -cost_shift_pct,
                    },
                    baseline_winner_id=baseline_winner_id,
                    ranking=runner_ranking,
                )
            )

        # 4. Alternative weightings
        weight_profiles = (
            dict(alternative_weightings)
            if alternative_weightings is not None
            else default_alternative_weightings()
        )
        for profile_name, weight_map in weight_profiles.items():
            weight_ranking = self.scorer.rank_bidders(
                tender_id=tender_id,
                gate_summary=gate_summary,
                leveled_bids=bids_by_vendor,
                spec_matrices=spec_matrices,
                criterion_inputs=criterion_inputs,
                weights=weight_map,
            )
            all_scenarios.append(
                _to_scenario_result(
                    scenario_name=profile_name,
                    scenario_type="WEIGHT_PROFILE",
                    parameters={"weights": dict(weight_ranking.applied_weights)},
                    baseline_winner_id=baseline_winner_id,
                    ranking=weight_ranking,
                )
            )

        flip_scenarios = [s for s in all_scenarios if s.winner_flipped]
        return SensitivityAnalysisResult(
            tender_id=tender_id,
            baseline_winner_id=baseline_winner_id,
            any_flip_detected=len(flip_scenarios) > 0,
            flip_scenarios=flip_scenarios,
            all_scenarios=all_scenarios,
        )


def run_sensitivity_analysis(
    tender_id: str,
    gate_summary: GateEvaluationSummary,
    leveled_bids: Mapping[str, LeveledBidResult] | Sequence[LeveledBidResult],
    spec_matrices: Mapping[str, VendorSpecMatrix] | Sequence[VendorSpecMatrix],
    criterion_inputs: Mapping[str, VendorCriterionInput] | None = None,
    baseline_weights: Mapping[str, float] | None = None,
    alternative_weightings: Mapping[str, Mapping[str, float]] | None = None,
    cost_shift_pct: float = 0.10,
) -> SensitivityAnalysisResult:
    """Convenience function to run MCDA cost and weighting sensitivity analysis."""
    return SensitivityAnalyzer().analyze(
        tender_id=tender_id,
        gate_summary=gate_summary,
        leveled_bids=leveled_bids,
        spec_matrices=spec_matrices,
        criterion_inputs=criterion_inputs,
        baseline_weights=baseline_weights,
        alternative_weightings=alternative_weightings,
        cost_shift_pct=cost_shift_pct,
    )
