"""BidGuard Layer 5 Decision Engine & Layer 6 Audit package."""

from bidguard.decision.audit import (
    DecisionAuditLogger,
    build_audit_metadata,
    export_html,
    export_json,
    export_markdown,
    record_decision_bundle,
    write_reports,
)
from bidguard.decision.gates import GateEvaluator, evaluate_gates
from bidguard.decision.mcda import (
    CRITERIA_ORDER,
    MCDAScorer,
    normalize_mcda_weights,
    rank_bidders,
)
from bidguard.decision.models import (
    AuditMetadata,
    BidderMCDAProfile,
    CriterionScore,
    DecisionAuditBundle,
    GateEvaluationSummary,
    GateExclusionEvidence,
    HumanOverrideRecord,
    MCDARankingResult,
    SensitivityAnalysisResult,
    SensitivityScenarioResult,
    VendorCriterionInput,
    VendorGateEvaluation,
    default_mcda_weights,
)
from bidguard.decision.sensitivity import (
    SensitivityAnalyzer,
    default_alternative_weightings,
    run_sensitivity_analysis,
)

__all__ = [
    "AuditMetadata",
    "BidderMCDAProfile",
    "CRITERIA_ORDER",
    "CriterionScore",
    "DecisionAuditBundle",
    "DecisionAuditLogger",
    "GateEvaluationSummary",
    "GateEvaluator",
    "GateExclusionEvidence",
    "HumanOverrideRecord",
    "MCDARankingResult",
    "MCDAScorer",
    "SensitivityAnalysisResult",
    "SensitivityAnalyzer",
    "SensitivityScenarioResult",
    "VendorCriterionInput",
    "VendorGateEvaluation",
    "build_audit_metadata",
    "default_alternative_weightings",
    "default_mcda_weights",
    "evaluate_gates",
    "export_html",
    "export_json",
    "export_markdown",
    "normalize_mcda_weights",
    "rank_bidders",
    "record_decision_bundle",
    "run_sensitivity_analysis",
    "write_reports",
]
