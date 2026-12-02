"""Shared Pydantic v2 data contracts for BidGuard Layer 5 Decision Engine & Layer 6 Audit."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from bidguard.knowledge.models import GateDecision, GateVerdict


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def default_mcda_weights() -> dict[str, float]:
    """Return the BidGuard plan's default MCDA weights (sum = 1.0)."""
    return {
        "cost": 0.35,
        "technical": 0.30,
        "delivery": 0.15,
        "vendor": 0.15,
        "warranty": 0.05,
    }


class HumanOverrideRecord(BaseModel):
    """Explicit human override of an automated gate decision."""

    override_id: str
    vendor_id: str
    gate_id: str | None = None
    requirement_id: str | None = None
    previous_verdict: GateVerdict
    new_verdict: GateVerdict
    override_by: str
    override_at: str = Field(default_factory=utc_now_iso)
    reason: str


class GateExclusionEvidence(BaseModel):
    """Detailed exclusion or conditional evidence for a mandatory gate check."""

    gate_id: str
    gate_category: Literal["TECHNICAL", "SAFETY", "CORPORATE"]
    requirement_id: str | None = None
    code: str | None = None
    verdict: GateVerdict
    rule_triggered: str
    evidence_id: str | None = None
    source_locations: list[dict[str, Any]] = Field(default_factory=list)
    overridden: bool = False


class VendorGateEvaluation(BaseModel):
    """Complete mandatory gate evaluation for a single bidder."""

    tender_id: str
    vendor_id: str
    vendor_name: str
    automated_verdict: GateVerdict
    effective_verdict: GateVerdict
    eligible_for_ranking: bool
    gate_decisions: list[GateDecision] = Field(default_factory=list)
    exclusions: list[GateExclusionEvidence] = Field(default_factory=list)
    overrides_applied: list[HumanOverrideRecord] = Field(default_factory=list)


class GateEvaluationSummary(BaseModel):
    """Aggregated mandatory gate evaluation across all bidders in a tender."""

    tender_id: str
    evaluations: list[VendorGateEvaluation] = Field(default_factory=list)
    eligible_vendor_ids: list[str] = Field(default_factory=list)
    excluded_vendor_ids: list[str] = Field(default_factory=list)


class VendorCriterionInput(BaseModel):
    """Optional external or supplemental MCDA criterion inputs for a bidder."""

    delivery_score: float | None = None
    delivery_reliable: bool = True
    vendor_score: float | None = None
    vendor_reliable: bool = True
    warranty_score: float | None = None
    warranty_reliable: bool = True
    technical_score_override: float | None = None
    technical_reliable: bool = True
    notes: list[str] = Field(default_factory=list)


class CriterionScore(BaseModel):
    """Transparent per-criterion score and weight contribution."""

    criterion: Literal["cost", "technical", "delivery", "vendor", "warranty"]
    weight: float
    raw_value: float | None = None
    normalized_score: float | None = None
    weighted_contribution: float = 0.0
    status: Literal["VERIFIED", "UNRELIABLE", "MISSING"] = "VERIFIED"
    notes: str | None = None


class BidderMCDAProfile(BaseModel):
    """MCDA scoring profile for an eligible or gate-excluded bidder."""

    vendor_id: str
    vendor_name: str
    eligible: bool
    gate_verdict: GateVerdict
    rank: int | None = None
    total_score: float | None = None
    criteria: dict[str, CriterionScore] = Field(default_factory=dict)
    missing_inputs: list[str] = Field(default_factory=list)
    unreliable_inputs: list[str] = Field(default_factory=list)
    is_complete: bool = True
    exclusion_reasons: list[str] = Field(default_factory=list)


class MCDARankingResult(BaseModel):
    """Weighted MCDA ranking output across eligible bidders."""

    tender_id: str
    applied_weights: dict[str, float] = Field(default_factory=default_mcda_weights)
    winner_vendor_id: str | None = None
    winner_vendor_name: str | None = None
    ranked_bidders: list[BidderMCDAProfile] = Field(default_factory=list)
    excluded_bidders: list[BidderMCDAProfile] = Field(default_factory=list)
    comparison_reliable: bool = True
    reliability_warnings: list[str] = Field(default_factory=list)


class SensitivityScenarioResult(BaseModel):
    """Outcome of a single sensitivity perturbation scenario."""

    scenario_name: str
    scenario_type: Literal["COST_SHIFT", "WEIGHT_PROFILE"]
    parameters: dict[str, Any] = Field(default_factory=dict)
    baseline_winner_id: str | None = None
    scenario_winner_id: str | None = None
    winner_flipped: bool = False
    ranked_order: list[str] = Field(default_factory=list)
    top_scores: dict[str, float] = Field(default_factory=dict)


class SensitivityAnalysisResult(BaseModel):
    """Aggregated sensitivity analysis across cost shifts and alternative weightings."""

    tender_id: str
    baseline_winner_id: str | None = None
    any_flip_detected: bool = False
    flip_scenarios: list[SensitivityScenarioResult] = Field(default_factory=list)
    all_scenarios: list[SensitivityScenarioResult] = Field(default_factory=list)


class AuditMetadata(BaseModel):
    """Provenance metadata required for an immutable BidGuard decision audit."""

    tender_id: str
    doc_hashes: dict[str, str] = Field(default_factory=dict)
    parser_names: list[str] = Field(default_factory=list)
    model_names: list[str] = Field(default_factory=list)
    prompt_rule_version: str = "bidguard-rules-v1"
    retrieved_evidence_ids: list[str] = Field(default_factory=list)
    cost_assumptions: dict[str, Any] = Field(default_factory=dict)


class DecisionAuditBundle(BaseModel):
    """Complete auditable decision snapshot for JSON, Markdown, and HTML export."""

    tender_id: str
    tender_title: str | None = None
    generated_at: str = Field(default_factory=utc_now_iso)
    metadata: AuditMetadata
    gate_summary: GateEvaluationSummary
    mcda_ranking: MCDARankingResult
    sensitivity_analysis: SensitivityAnalysisResult
    human_overrides: list[HumanOverrideRecord] = Field(default_factory=list)
    audit_event_ids: list[str] = Field(default_factory=list)
