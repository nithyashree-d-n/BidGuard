"""Pydantic v2 domain models and ontology enums for BidGuard Layer 2."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ScopeState(str, Enum):
    """9-state commercial and technical scope ontology."""

    INCLUDED = "INCLUDED"
    CONDITIONAL = "CONDITIONAL"
    EXCLUDED = "EXCLUDED"
    NOT_ADDRESSED = "NOT_ADDRESSED"
    ALLOWANCE = "ALLOWANCE"
    ALTERNATE = "ALTERNATE"
    OWNER_RESPONSIBILITY = "OWNER_RESPONSIBILITY"
    UNPRICED = "UNPRICED"
    CONFLICTING = "CONFLICTING"


class MaterialityTier(str, Enum):
    """5-tier requirement materiality classification."""

    CRITICAL_SAFETY_STATUTORY = "CRITICAL_SAFETY_STATUTORY"
    STRUCTURAL_ESSENTIAL = "STRUCTURAL_ESSENTIAL"
    PERFORMANCE = "PERFORMANCE"
    DOCUMENTATION = "DOCUMENTATION"
    COSMETIC_PREFERENCE = "COSMETIC_PREFERENCE"


class NLILabel(str, Enum):
    """3-way Natural Language Inference verification label."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_ESTABLISHED = "NOT_ESTABLISHED"


class GateVerdict(str, Enum):
    """Mandatory procurement gate outcome."""

    PASS_GATES = "PASS_GATES"
    CONDITIONAL = "CONDITIONAL"
    FAIL_GATES = "FAIL_GATES"


class AdjustmentKind(str, Enum):
    """Classification of commercial cost normalization adjustments."""

    KNOWN_SCOPE_ADJUSTMENT = "KNOWN_SCOPE_ADJUSTMENT"
    UNCERTAIN_RISK_EXPOSURE = "UNCERTAIN_RISK_EXPOSURE"
    TAX_FREIGHT = "TAX_FREIGHT"


class Tender(BaseModel):
    """Tender header, commercial rules, and rate-card configuration."""

    tender_id: str
    title: str
    currency: str = "INR"
    target_delivery_date: str | None = None
    tax_config: dict[str, Any] = Field(default_factory=dict)
    rate_card: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)


class Vendor(BaseModel):
    """Bidder/vendor participating in a tender."""

    vendor_id: str
    tender_id: str
    name: str
    gstin: str | None = None
    cin: str | None = None
    base_bid_amount: float = 0.0
    currency: str = "INR"
    status: str = "ACTIVE"


class DocumentRecord(BaseModel):
    """Immutable SHA-256 versioned document metadata."""

    doc_version_id: str
    tender_id: str
    vendor_id: str | None = None
    doc_role: str
    filename: str
    sha256: str
    parser_version: str = "1.0"
    ocr_engine: str | None = None
    revision_label: str | None = None
    issue_date: str | None = None
    is_superseded: bool = False
    created_at: str = Field(default_factory=_utc_now_iso)


class DocPage(BaseModel):
    """Per-page extracted text and quality gate metadata."""

    page_id: str
    doc_version_id: str
    page_number: int
    text_content: str = ""
    quality_score: float = 1.0
    quality_flags: list[str] = Field(default_factory=list)
    visual_review_required: bool = False
    char_count: int = 0


class Requirement(BaseModel):
    """Technical or statutory tender requirement with materiality tier."""

    requirement_id: str
    tender_id: str
    code: str
    title: str
    description: str = ""
    category_tier: MaterialityTier
    is_hard_gate: bool = False
    numeric_target: float | None = None
    numeric_unit: str | None = None
    min_val: float | None = None
    max_val: float | None = None


class ScopeItem(BaseModel):
    """Commercial bill-of-quantities or scope register line item."""

    scope_item_id: str
    tender_id: str
    code: str
    description: str
    unit: str = "LS"
    estimated_qty: float = 1.0
    default_rate: float = 0.0


class Evidence(BaseModel):
    """Exact document span and NLI verification record."""

    evidence_id: str
    doc_version_id: str
    vendor_id: str | None = None
    page_number: int
    char_start: int
    char_end: int
    bbox: list[float] | dict[str, Any] | None = None
    quote_text: str
    normalized_text_hash: str
    nli_label: NLILabel = NLILabel.NOT_ESTABLISHED
    confidence: float = 0.0
    deduplicated_from: str | None = None


class VendorResponse(BaseModel):
    """Mapped vendor response to a scope item or requirement."""

    response_id: str
    tender_id: str
    vendor_id: str
    scope_item_id: str | None = None
    requirement_id: str | None = None
    scope_state: ScopeState
    condition_text: str | None = None
    alternate_spec: str | None = None
    evidence_id: str | None = None
    escalated: bool = False
    notes: str | None = None


class CostAdjustment(BaseModel):
    """Transparent commercial cost adjustment or risk range."""

    adjustment_id: str
    tender_id: str
    vendor_id: str
    scope_item_id: str | None = None
    adjustment_kind: AdjustmentKind
    amount_min: float = 0.0
    amount_expected: float = 0.0
    amount_max: float = 0.0
    currency: str = "INR"
    assumption_text: str = ""


class GateDecision(BaseModel):
    """Mandatory gate evaluation outcome with optional human override."""

    gate_id: str
    tender_id: str
    vendor_id: str
    requirement_id: str | None = None
    verdict: GateVerdict
    rule_triggered: str
    evidence_id: str | None = None
    human_override: bool = False
    override_reason: str | None = None
    decided_at: str = Field(default_factory=_utc_now_iso)


class AuditEvent(BaseModel):
    """Immutable audit trail event for tender evaluation."""

    audit_event_id: str
    tender_id: str
    event_type: str
    actor: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)
