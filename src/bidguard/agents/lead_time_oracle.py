"""LeadTimeOracle Agent: Delivery Forecasting, Time-Split Validation & Industry Priors (Layer 3)."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator
from sklearn.ensemble import GradientBoostingRegressor

from bidguard.decision.models import VendorCriterionInput
from bidguard.knowledge.models import Tender, Vendor


class PredictionSourceLabel(str, Enum):
    """Provenance label distinguishing calibrated historical models from priors."""

    CALIBRATED_HISTORICAL_MODEL = "CALIBRATED_HISTORICAL_MODEL"
    INDUSTRY_PRIOR_ESTIMATE = "INDUSTRY_PRIOR_ESTIMATE"


class DeliveryRecord(BaseModel):
    """Structured historical or planned purchase-order delivery record."""

    po_date: date
    promised_date: date | None = None
    dispatch_date: date | None = None
    actual_delivery_date: date | None = None
    equipment_category: str
    quantity: float = 1.0
    origin: str | None = None
    destination: str | None = None
    vendor: str | None = None
    partial_shipment_flag: bool = False

    @field_validator("equipment_category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("equipment_category must be a non-empty string")
        return cleaned

    @field_validator("quantity")
    @classmethod
    def _validate_quantity(cls, value: float) -> float:
        if value <= 0:
            raise ValueError(f"quantity must be positive, got {value}")
        return float(value)

    @property
    def actual_lead_time_days(self) -> int | None:
        """Return observed PO-to-actual delivery days, or None if undelivered/invalid."""
        if self.actual_delivery_date is None:
            return None
        delta = (self.actual_delivery_date - self.po_date).days
        if delta < 0:
            return None
        return delta

    @property
    def promised_lead_time_days(self) -> int | None:
        """Return PO-to-promised delivery days if available and non-negative."""
        if self.promised_date is None:
            return None
        delta = (self.promised_date - self.po_date).days
        return delta if delta >= 0 else None


class IndustryPrior(BaseModel):
    """Documented industry prior for equipment categories lacking historical data."""

    equipment_category: str
    p10_days: float
    p50_days: float
    p90_days: float
    source_citation: str
    source_url: str | None = None
    notes: str | None = None


class TimeSplitValidationMetrics(BaseModel):
    """Leakage-free chronological train/test validation metrics."""

    equipment_category: str
    split_cutoff_po_date: date | None = None
    total_records: int = 0
    usable_records: int = 0
    excluded_records: int = 0
    train_size: int = 0
    test_size: int = 0
    mae_days: float | None = None
    pinball_loss_p10: float | None = None
    pinball_loss_p50: float | None = None
    pinball_loss_p90: float | None = None
    mean_pinball_loss: float | None = None
    empirical_p10_p90_coverage: float | None = None
    validation_passed: bool = False
    failure_reason: str | None = None


class DeliveryScoringRule(BaseModel):
    """Explicit, configurable rule to map LeadTimeForecast to MCDA delivery_score (0-100)."""

    ideal_lead_time_days: float = 90.0
    max_acceptable_lead_time_days: float = 240.0
    require_calibrated: bool = True
    p90_penalty_weight: float = 0.25

    @field_validator("max_acceptable_lead_time_days")
    @classmethod
    def _validate_bounds(cls, value: float, info: Any) -> float:
        ideal = info.data.get("ideal_lead_time_days", 90.0)
        if value <= ideal:
            raise ValueError("max_acceptable_lead_time_days must exceed ideal_lead_time_days")
        return float(value)

    def score(self, forecast: LeadTimeForecast) -> tuple[float | None, bool, str]:
        """Compute (delivery_score, delivery_reliable, note) under this explicit rule."""
        if self.require_calibrated and forecast.prediction_label != PredictionSourceLabel.CALIBRATED_HISTORICAL_MODEL:
            return (
                None,
                False,
                "Delivery scoring rule requires CALIBRATED_HISTORICAL_MODEL; leaving delivery_score=None.",
            )

        if forecast.target_buffer_p90_days is not None and forecast.target_buffer_p90_days < 0:
            # Explicit target date overrun penalty anchored to ideal/max window
            overrun = abs(float(forecast.target_buffer_p90_days))
            span = self.max_acceptable_lead_time_days - self.ideal_lead_time_days
            base_score = max(0.0, 100.0 * (1.0 - overrun / span))
        else:
            effective_days = (
                (1.0 - self.p90_penalty_weight) * forecast.p50_days
                + self.p90_penalty_weight * forecast.p90_days
            )
            if effective_days <= self.ideal_lead_time_days:
                base_score = 100.0
            elif effective_days >= self.max_acceptable_lead_time_days:
                base_score = 0.0
            else:
                span = self.max_acceptable_lead_time_days - self.ideal_lead_time_days
                base_score = 100.0 * (1.0 - (effective_days - self.ideal_lead_time_days) / span)

        is_calibrated = forecast.prediction_label == PredictionSourceLabel.CALIBRATED_HISTORICAL_MODEL
        note = (
            f"Scored via explicit DeliveryScoringRule "
            f"(ideal={self.ideal_lead_time_days}d, max={self.max_acceptable_lead_time_days}d, "
            f"label={forecast.prediction_label.value})."
        )
        return round(min(100.0, max(0.0, base_score)), 2), is_calibrated, note


class LeadTimeForecast(BaseModel):
    """P10/P50/P90 delivery forecast, schedule buffer, validation, and provenance."""

    tender_id: str | None = None
    vendor_id: str | None = None
    vendor_name: str | None = None
    equipment_category: str
    prediction_label: PredictionSourceLabel
    p10_days: float
    p50_days: float
    p90_days: float
    reference_po_date: date | None = None
    p10_date: date | None = None
    p50_date: date | None = None
    p90_date: date | None = None
    target_delivery_date: date | None = None
    contingency_buffer_days: float
    target_buffer_p50_days: int | None = None
    target_buffer_p90_days: int | None = None
    meets_target_at_p50: bool | None = None
    meets_target_at_p90: bool | None = None
    source_citation: str
    source_url: str | None = None
    validation_metrics: TimeSplitValidationMetrics | None = None
    drivers: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    delivery_score: float | None = None
    delivery_reliable: bool = False
    mcda_scoring_note: str = (
        "No explicit MCDA delivery scoring rule configured; leaving delivery_score=None and delivery_reliable=False."
    )

    def to_criterion_input(
        self,
        existing: VendorCriterionInput | None = None,
    ) -> VendorCriterionInput:
        """Convert forecast to MCDA VendorCriterionInput without fabricating reliability."""
        notes = list(existing.notes) if existing is not None else []
        notes.append(f"LeadTimeOracle [{self.prediction_label.value}]: {self.mcda_scoring_note}")
        for lim in self.limitations:
            notes.append(f"Delivery limitation: {lim}")

        if existing is not None:
            return existing.model_copy(
                update={
                    "delivery_score": self.delivery_score,
                    "delivery_reliable": self.delivery_reliable,
                    "notes": notes,
                }
            )
        return VendorCriterionInput(
            delivery_score=self.delivery_score,
            delivery_reliable=self.delivery_reliable,
            notes=notes,
        )


class LeadTimeReport(BaseModel):
    """Aggregated LeadTimeOracle forecasts across bidders in a tender."""

    tender_id: str
    equipment_category: str
    forecasts: list[LeadTimeForecast] = Field(default_factory=list)

    def to_criterion_inputs(
        self,
        existing_inputs: Mapping[str, VendorCriterionInput] | None = None,
    ) -> dict[str, VendorCriterionInput]:
        """Merge delivery criterion inputs into an optional existing vendor_id map."""
        merged: dict[str, VendorCriterionInput] = (
            dict(existing_inputs) if existing_inputs is not None else {}
        )
        for forecast in self.forecasts:
            if forecast.vendor_id is None:
                continue
            merged[forecast.vendor_id] = forecast.to_criterion_input(
                existing=merged.get(forecast.vendor_id)
            )
        return merged


DEFAULT_INDUSTRY_PRIORS: dict[str, IndustryPrior] = {
    "11kv_switchgear": IndustryPrior(
        equipment_category="11kv_switchgear",
        p10_days=112.0,
        p50_days=168.0,
        p90_days=252.0,
        source_citation=(
            "U.S. Department of Energy (DOE), Electric Grid Supply Chain Review: "
            "Large Power Transformers and High Voltage Equipment (2022)"
        ),
        source_url="https://www.energy.gov/sites/default/files/2022-02/Electric%20Grid%20Supply%20Chain%20Report%20-%20Final.pdf",
        notes="Medium-voltage switchgear engineered-to-order industry prior (16-36 weeks).",
    ),
    "distribution_transformer": IndustryPrior(
        equipment_category="distribution_transformer",
        p10_days=90.0,
        p50_days=180.0,
        p90_days=270.0,
        source_citation=(
            "NREL / U.S. Department of Energy (DOE), Distribution Transformer Supply Chain Assessment (2024)"
        ),
        source_url="https://www.energy.gov/oe/electric-grid-supply-chain",
        notes="Distribution transformer procurement prior (3-9 months).",
    ),
    "power_transformer": IndustryPrior(
        equipment_category="power_transformer",
        p10_days=180.0,
        p50_days=360.0,
        p90_days=540.0,
        source_citation=(
            "U.S. Department of Energy (DOE), Large Power Transformers and the U.S. Electric Grid (2022)"
        ),
        source_url="https://www.energy.gov/sites/default/files/2022-02/Electric%20Grid%20Supply%20Chain%20Report%20-%20Final.pdf",
        notes="Large power transformer engineered-to-order industry prior (6-18 months).",
    ),
    "diesel_generator": IndustryPrior(
        equipment_category="diesel_generator",
        p10_days=90.0,
        p50_days=135.0,
        p90_days=210.0,
        source_citation=(
            "U.S. Department of Energy (DOE) / EGSA Industrial Backup Power Procurement Benchmarks"
        ),
        source_url="https://www.energy.gov/eere/femp/federal-energy-management-program",
        notes="Industrial DG set procurement prior (13-30 weeks).",
    ),
    "hvac_chiller": IndustryPrior(
        equipment_category="hvac_chiller",
        p10_days=84.0,
        p50_days=126.0,
        p90_days=196.0,
        source_citation=(
            "U.S. Department of Energy (DOE) / ASHRAE Commercial HVAC Equipment Supply Chain Benchmarks"
        ),
        source_url="https://www.energy.gov/eere/buildings/commercial-buildings",
        notes="Commercial HVAC chiller procurement prior (12-28 weeks).",
    ),
}

GENERIC_FALLBACK_PRIOR = IndustryPrior(
    equipment_category="generic_engineered_equipment",
    p10_days=60.0,
    p50_days=120.0,
    p90_days=210.0,
    source_citation=(
        "World Bank Procurement Guidance: Standard Lead-Time Benchmarks for Manufactured Goods & Equipment"
    ),
    source_url="https://www.worldbank.org/en/projects-operations/products-and-services/brief/procurement-policies-and-guidance",
    notes="Generic manufactured-goods prior used only when category-specific priors and historical data are absent.",
)

_CATEGORY_ALIASES: dict[str, str] = {
    "switchgear": "11kv_switchgear",
    "11kv switchgear": "11kv_switchgear",
    "mv_switchgear": "11kv_switchgear",
    "mv switchgear": "11kv_switchgear",
    "transformer": "distribution_transformer",
    "dg_set": "diesel_generator",
    "dg set": "diesel_generator",
    "generator": "diesel_generator",
    "chiller": "hvac_chiller",
}


def _normalize_category(category: str) -> str:
    key = category.strip().lower().replace("-", "_")
    return _CATEGORY_ALIASES.get(key, key)


def _parse_optional_date(raw: Any) -> date | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return date.fromisoformat(text[:10])


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "y"}


def load_delivery_records_from_csv(path: str | Path) -> tuple[list[DeliveryRecord], list[str]]:
    """Load DeliveryRecord rows from CSV, returning (valid_records, parse_warnings)."""
    csv_path = Path(path)
    if not csv_path.is_file():
        return [], [f"Historical delivery CSV not found at '{csv_path}'."]

    records: list[DeliveryRecord] = []
    warnings: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=2):
            try:
                po_date = _parse_optional_date(row.get("po_date"))
                if po_date is None:
                    warnings.append(f"Row {idx}: missing po_date; skipped.")
                    continue
                qty_raw = row.get("quantity")
                quantity = float(qty_raw) if qty_raw not in (None, "") else 1.0
                destination = row.get("destination") or row.get("location")
                records.append(
                    DeliveryRecord(
                        po_date=po_date,
                        promised_date=_parse_optional_date(row.get("promised_date")),
                        dispatch_date=_parse_optional_date(row.get("dispatch_date")),
                        actual_delivery_date=_parse_optional_date(row.get("actual_delivery_date")),
                        equipment_category=str(row.get("equipment_category") or "").strip(),
                        quantity=quantity,
                        origin=(row.get("origin") or "").strip() or None,
                        destination=(destination or "").strip() or None,
                        vendor=(row.get("vendor") or "").strip() or None,
                        partial_shipment_flag=_parse_bool(row.get("partial_shipment_flag")),
                    )
                )
            except Exception as exc:
                warnings.append(f"Row {idx}: invalid record ({exc}); skipped.")
    return records, warnings


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def _encode_features(
    records: Sequence[DeliveryRecord],
    category_vocab: dict[str, int] | None = None,
    vendor_vocab: dict[str, int] | None = None,
) -> np.ndarray:
    rows: list[list[float]] = []
    for rec in records:
        qty = float(np.log1p(rec.quantity))
        partial = 1.0 if rec.partial_shipment_flag else 0.0
        promised = float(rec.promised_lead_time_days) if rec.promised_lead_time_days is not None else -1.0
        po_month = float(rec.po_date.month)
        vendor_key = (rec.vendor or "").strip().lower()
        vendor_idx = float(vendor_vocab.get(vendor_key, -1)) if vendor_vocab else -1.0
        cat_key = _normalize_category(rec.equipment_category)
        cat_idx = float(category_vocab.get(cat_key, -1)) if category_vocab else -1.0
        rows.append([qty, partial, promised, po_month, vendor_idx, cat_idx])
    return np.asarray(rows, dtype=float)


class _QuantileLeadTimeModel:
    """Deterministic quantile regressor with empirical fallback for small/constant targets."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.vendor_vocab: dict[str, int] = {}
        self.category_vocab: dict[str, int] = {}
        self._models: dict[float, GradientBoostingRegressor] = {}
        self._fallback_quantiles: dict[float, float] | None = None

    def fit(self, records: Sequence[DeliveryRecord]) -> None:
        targets = np.asarray(
            [float(r.actual_lead_time_days) for r in records if r.actual_lead_time_days is not None],
            dtype=float,
        )
        if len(targets) < 10 or float(np.std(targets)) < 1e-6:
            self._fallback_quantiles = {
                0.10: float(np.quantile(targets, 0.10)),
                0.50: float(np.quantile(targets, 0.50)),
                0.90: float(np.quantile(targets, 0.90)),
            }
            return

        vendors = sorted({(r.vendor or "").strip().lower() for r in records if r.vendor})
        cats = sorted({_normalize_category(r.equipment_category) for r in records})
        self.vendor_vocab = {v: i for i, v in enumerate(vendors)}
        self.category_vocab = {c: i for i, c in enumerate(cats)}

        x_train = _encode_features(records, self.category_vocab, self.vendor_vocab)
        self._models = {}
        for q in (0.10, 0.50, 0.90):
            reg = GradientBoostingRegressor(
                loss="quantile",
                alpha=q,
                n_estimators=40,
                max_depth=2,
                learning_rate=0.08,
                random_state=self.random_state,
            )
            reg.fit(x_train, targets)
            self._models[q] = reg

    def predict(self, records: Sequence[DeliveryRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._fallback_quantiles is not None:
            n = len(records)
            p10 = np.full(n, self._fallback_quantiles[0.10], dtype=float)
            p50 = np.full(n, self._fallback_quantiles[0.50], dtype=float)
            p90 = np.full(n, self._fallback_quantiles[0.90], dtype=float)
        else:
            x_eval = _encode_features(records, self.category_vocab, self.vendor_vocab)
            p10 = self._models[0.10].predict(x_eval)
            p50 = self._models[0.50].predict(x_eval)
            p90 = self._models[0.90].predict(x_eval)

        # Enforce non-negative lead times and monotonic quantiles P10 <= P50 <= P90
        p10 = np.maximum(0.0, p10)
        p50 = np.maximum(p10, p50)
        p90 = np.maximum(p50, p90)
        return p10, p50, p90


class LeadTimeOracle:
    """Layer 3 LeadTimeOracle agent for P10/P50/P90 forecasting and time-split validation."""

    def __init__(
        self,
        min_train_records: int = 10,
        min_test_records: int = 5,
        train_fraction: float = 0.70,
        min_empirical_coverage: float = 0.55,
        industry_priors: Mapping[str, IndustryPrior] | None = None,
        scoring_rule: DeliveryScoringRule | None = None,
    ) -> None:
        self.min_train_records = min_train_records
        self.min_test_records = min_test_records
        self.train_fraction = train_fraction
        self.min_empirical_coverage = min_empirical_coverage
        self.industry_priors = (
            {_normalize_category(k): v for k, v in industry_priors.items()}
            if industry_priors is not None
            else dict(DEFAULT_INDUSTRY_PRIORS)
        )
        self.scoring_rule = scoring_rule

    def validate_time_split(
        self,
        records: Sequence[DeliveryRecord],
        equipment_category: str,
    ) -> tuple[TimeSplitValidationMetrics, list[DeliveryRecord]]:
        """Run a leakage-free chronological train/test split on category records."""
        norm_cat = _normalize_category(equipment_category)
        cat_records = [
            r for r in records if _normalize_category(r.equipment_category) == norm_cat
        ]
        usable = [r for r in cat_records if r.actual_lead_time_days is not None]
        excluded_count = len(cat_records) - len(usable)

        if len(usable) < self.min_train_records + self.min_test_records:
            return (
                TimeSplitValidationMetrics(
                    equipment_category=equipment_category,
                    total_records=len(cat_records),
                    usable_records=len(usable),
                    excluded_records=excluded_count,
                    validation_passed=False,
                    failure_reason=(
                        f"Insufficient completed historical records for '{equipment_category}' "
                        f"({len(usable)} usable; need at least "
                        f"{self.min_train_records + self.min_test_records})."
                    ),
                ),
                usable,
            )

        sorted_records = sorted(usable, key=lambda r: (r.po_date, r.actual_delivery_date or r.po_date))
        split_idx = max(
            self.min_train_records,
            min(len(sorted_records) - self.min_test_records, int(len(sorted_records) * self.train_fraction)),
        )
        cutoff_po_date = sorted_records[split_idx].po_date

        # Strict zero-leakage split:
        # - Test contains POs on/after cutoff_po_date
        # - Train contains only POs strictly before cutoff_po_date whose actual_delivery_date <= cutoff_po_date
        test_records = [r for r in sorted_records if r.po_date >= cutoff_po_date]
        train_records = [
            r
            for r in sorted_records
            if r.po_date < cutoff_po_date
            and r.actual_delivery_date is not None
            and r.actual_delivery_date <= cutoff_po_date
        ]

        if len(train_records) < self.min_train_records or len(test_records) < self.min_test_records:
            return (
                TimeSplitValidationMetrics(
                    equipment_category=equipment_category,
                    split_cutoff_po_date=cutoff_po_date,
                    total_records=len(cat_records),
                    usable_records=len(usable),
                    excluded_records=excluded_count,
                    train_size=len(train_records),
                    test_size=len(test_records),
                    validation_passed=False,
                    failure_reason=(
                        f"Leakage-free time split at {cutoff_po_date.isoformat()} yielded "
                        f"train={len(train_records)}, test={len(test_records)} "
                        f"(need train>={self.min_train_records}, test>={self.min_test_records})."
                    ),
                ),
                usable,
            )

        model = _QuantileLeadTimeModel()
        model.fit(train_records)
        p10, p50, p90 = model.predict(test_records)
        y_true = np.asarray([float(r.actual_lead_time_days) for r in test_records], dtype=float)

        mae = float(np.mean(np.abs(y_true - p50)))
        loss_10 = _pinball_loss(y_true, p10, 0.10)
        loss_50 = _pinball_loss(y_true, p50, 0.50)
        loss_90 = _pinball_loss(y_true, p90, 0.90)
        mean_loss = (loss_10 + loss_50 + loss_90) / 3.0
        coverage = float(np.mean((y_true >= p10) & (y_true <= p90)))

        passed = coverage >= self.min_empirical_coverage
        failure_reason = (
            None
            if passed
            else (
                f"Empirical P10-P90 coverage {coverage:.2%} is below minimum threshold "
                f"{self.min_empirical_coverage:.2%}."
            )
        )

        return (
            TimeSplitValidationMetrics(
                equipment_category=equipment_category,
                split_cutoff_po_date=cutoff_po_date,
                total_records=len(cat_records),
                usable_records=len(usable),
                excluded_records=excluded_count,
                train_size=len(train_records),
                test_size=len(test_records),
                mae_days=round(mae, 3),
                pinball_loss_p10=round(loss_10, 3),
                pinball_loss_p50=round(loss_50, 3),
                pinball_loss_p90=round(loss_90, 3),
                mean_pinball_loss=round(mean_loss, 3),
                empirical_p10_p90_coverage=round(coverage, 4),
                validation_passed=passed,
                failure_reason=failure_reason,
            ),
            usable,
        )

    def predict(
        self,
        equipment_category: str,
        historical_records: Sequence[DeliveryRecord] | None = None,
        *,
        tender_id: str | None = None,
        vendor_id: str | None = None,
        vendor_name: str | None = None,
        reference_po_date: date | None = None,
        target_delivery_date: date | str | None = None,
        quantity: float = 1.0,
        origin: str | None = None,
        destination: str | None = None,
        partial_shipment_flag: bool = False,
        promised_date: date | None = None,
        scoring_rule: DeliveryScoringRule | None = None,
    ) -> LeadTimeForecast:
        """Predict P10/P50/P90 delivery lead time and schedule buffer with honest provenance."""
        records = list(historical_records) if historical_records is not None else []
        parsed_target = _parse_optional_date(target_delivery_date)
        limitations: list[str] = []
        drivers: list[str] = []

        validation, usable_records = self.validate_time_split(records, equipment_category)
        if validation.excluded_records > 0:
            limitations.append(
                f"{validation.excluded_records} historical record(s) for '{equipment_category}' "
                "excluded due to missing or inverted actual_delivery_date."
            )

        if validation.validation_passed and usable_records:
            model = _QuantileLeadTimeModel()
            model.fit(usable_records)
            query_po = reference_po_date or date.today()
            query_record = DeliveryRecord(
                po_date=query_po,
                promised_date=promised_date,
                equipment_category=equipment_category,
                quantity=quantity,
                origin=origin,
                destination=destination,
                vendor=vendor_name or vendor_id,
                partial_shipment_flag=partial_shipment_flag,
            )
            p10_arr, p50_arr, p90_arr = model.predict([query_record])
            p10_days = round(float(p10_arr[0]), 2)
            p50_days = round(float(p50_arr[0]), 2)
            p90_days = round(float(p90_arr[0]), 2)
            prediction_label = PredictionSourceLabel.CALIBRATED_HISTORICAL_MODEL
            source_citation = (
                f"Calibrated historical PO-to-delivery quantile model "
                f"(n={validation.usable_records} completed '{equipment_category}' records; "
                f"time-split test n={validation.test_size}, coverage={validation.empirical_p10_p90_coverage:.0%})."
            )
            source_url = None
            drivers.append(f"Historical category sample size: {validation.usable_records} completed records")
            if quantity > 1.0:
                drivers.append(f"Order quantity factor: {quantity}")
            if partial_shipment_flag:
                drivers.append("Partial shipment flag: True")
        else:
            norm_cat = _normalize_category(equipment_category)
            prior = self.industry_priors.get(norm_cat)
            if prior is None:
                prior = GENERIC_FALLBACK_PRIOR
                limitations.append(
                    f"No category-specific industry prior or historical data exists for '{equipment_category}'; "
                    "using generic manufactured-equipment prior."
                )
            if validation.failure_reason:
                limitations.append(validation.failure_reason)
            p10_days = prior.p10_days
            p50_days = prior.p50_days
            p90_days = prior.p90_days
            prediction_label = PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE
            source_citation = prior.source_citation
            source_url = prior.source_url
            drivers.append(f"Industry prior baseline for '{prior.equipment_category}'")

        if reference_po_date is None:
            p10_date = None
            p50_date = None
            p90_date = None
            limitations.append(
                "No reference_po_date provided; calendar delivery dates (P10/P50/P90) left as None."
            )
        else:
            p10_date = reference_po_date + timedelta(days=round(p10_days))
            p50_date = reference_po_date + timedelta(days=round(p50_days))
            p90_date = reference_po_date + timedelta(days=round(p90_days))

        contingency_buffer_days = round(max(0.0, p90_days - p50_days), 2)

        target_buffer_p50_days: int | None = None
        target_buffer_p90_days: int | None = None
        meets_target_at_p50: bool | None = None
        meets_target_at_p90: bool | None = None
        if parsed_target is None:
            limitations.append("No target_delivery_date provided; target schedule buffers left as None.")
        elif p50_date is not None and p90_date is not None:
            target_buffer_p50_days = (parsed_target - p50_date).days
            target_buffer_p90_days = (parsed_target - p90_date).days
            meets_target_at_p50 = target_buffer_p50_days >= 0
            meets_target_at_p90 = target_buffer_p90_days >= 0

        forecast = LeadTimeForecast(
            tender_id=tender_id,
            vendor_id=vendor_id,
            vendor_name=vendor_name,
            equipment_category=equipment_category,
            prediction_label=prediction_label,
            p10_days=p10_days,
            p50_days=p50_days,
            p90_days=p90_days,
            reference_po_date=reference_po_date,
            p10_date=p10_date,
            p50_date=p50_date,
            p90_date=p90_date,
            target_delivery_date=parsed_target,
            contingency_buffer_days=contingency_buffer_days,
            target_buffer_p50_days=target_buffer_p50_days,
            target_buffer_p90_days=target_buffer_p90_days,
            meets_target_at_p50=meets_target_at_p50,
            meets_target_at_p90=meets_target_at_p90,
            source_citation=source_citation,
            source_url=source_url,
            validation_metrics=validation,
            drivers=drivers,
            limitations=limitations,
        )

        active_rule = scoring_rule if scoring_rule is not None else self.scoring_rule
        if active_rule is not None:
            score, reliable, note = active_rule.score(forecast)
            forecast = forecast.model_copy(
                update={
                    "delivery_score": score,
                    "delivery_reliable": reliable,
                    "mcda_scoring_note": note,
                }
            )
        return forecast

    def predict_for_tender(
        self,
        tender: Tender,
        vendors: Sequence[Vendor],
        equipment_category: str,
        historical_records: Sequence[DeliveryRecord] | None = None,
        *,
        reference_po_date: date | None = None,
        quantity: float = 1.0,
        origin: str | None = None,
        destination: str | None = None,
        partial_shipment_flag: bool = False,
        scoring_rule: DeliveryScoringRule | None = None,
    ) -> LeadTimeReport:
        """Generate LeadTimeForecasts for every bidder in a tender."""
        forecasts = [
            self.predict(
                equipment_category=equipment_category,
                historical_records=historical_records,
                tender_id=tender.tender_id,
                vendor_id=vendor.vendor_id,
                vendor_name=vendor.name,
                reference_po_date=reference_po_date,
                target_delivery_date=tender.target_delivery_date,
                quantity=quantity,
                origin=origin,
                destination=destination,
                partial_shipment_flag=partial_shipment_flag,
                scoring_rule=scoring_rule,
            )
            for vendor in vendors
        ]
        return LeadTimeReport(
            tender_id=tender.tender_id,
            equipment_category=equipment_category,
            forecasts=forecasts,
        )
