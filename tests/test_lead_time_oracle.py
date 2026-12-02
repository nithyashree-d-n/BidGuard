"""Tests for BidGuard Task 8: LeadTimeOracle Delivery Forecasting & Validation."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from bidguard.agents.bid_leveler import LeveledBidResult
from bidguard.agents.lead_time_oracle import (
    DeliveryRecord,
    DeliveryScoringRule,
    LeadTimeOracle,
    PredictionSourceLabel,
    load_delivery_records_from_csv,
)
from bidguard.agents.spec_guard import RequirementEvaluation, VendorSpecMatrix
from bidguard.decision import MCDAScorer, evaluate_gates
from bidguard.decision.models import VendorCriterionInput
from bidguard.knowledge.models import (
    GateVerdict,
    MaterialityTier,
    NLILabel,
    ScopeState,
    Tender,
    Vendor,
)


def _make_historical_switchgear_records(count: int = 30) -> list[DeliveryRecord]:
    """Generate deterministic historical 11kV switchgear delivery records."""
    base_po = date(2024, 1, 1)
    records: list[DeliveryRecord] = []
    for idx in range(count):
        po_dt = base_po + timedelta(days=idx * 10)
        # Deterministic lead time between 110 and 165 days depending on qty & partial flag
        qty = 2.0 + (idx % 4)
        partial = (idx % 5) == 0
        lead_days = 115 + int(qty * 5) + (15 if partial else 0) + ((idx % 3) * 4)
        records.append(
            DeliveryRecord(
                po_date=po_dt,
                promised_date=po_dt + timedelta(days=130),
                dispatch_date=po_dt + timedelta(days=lead_days - 5),
                actual_delivery_date=po_dt + timedelta(days=lead_days),
                equipment_category="11kv_switchgear",
                quantity=qty,
                origin="Pune",
                destination="Mumbai",
                vendor="Alpha Switchgear Pvt Ltd" if idx % 2 == 0 else "Beta Electricals",
                partial_shipment_flag=partial,
            )
        )
    return records


def test_delivery_record_schema_and_csv_loading(tmp_path: Path) -> None:
    """All 10 delivery schema fields are supported and invalid/missing dates are flagged."""
    csv_file = tmp_path / "historical_deliveries.csv"
    csv_file.write_text(
        "\n".join(
            [
                "po_date,promised_date,dispatch_date,actual_delivery_date,equipment_category,quantity,origin,destination,vendor,partial_shipment_flag",
                "2024-01-10,2024-05-10,2024-05-05,2024-05-12,11kv_switchgear,4,Pune,Mumbai,Alpha,false",
                "2024-02-01,2024-06-01,,,11kv_switchgear,2,Pune,Delhi,Beta,true",
                ",2024-06-01,,2024-06-15,11kv_switchgear,1,Pune,Delhi,Beta,false",
            ]
        ),
        encoding="utf-8",
    )
    records, warnings = load_delivery_records_from_csv(csv_file)
    assert len(records) == 2
    assert len(warnings) == 1
    assert records[0].actual_lead_time_days == (date(2024, 5, 12) - date(2024, 1, 10)).days
    assert records[0].origin == "Pune"
    assert records[0].destination == "Mumbai"
    assert records[0].partial_shipment_flag is False
    assert records[1].actual_delivery_date is None
    assert records[1].actual_lead_time_days is None
    assert records[1].partial_shipment_flag is True


def test_industry_prior_fallback_with_cited_source_and_no_fabricated_dates() -> None:
    """Absent historical data produces INDUSTRY_PRIOR_ESTIMATE with cited source and no fake dates."""
    oracle = LeadTimeOracle()
    forecast = oracle.predict(
        equipment_category="11kv_switchgear",
        historical_records=[],
    )
    assert forecast.prediction_label == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE
    assert forecast.p10_days <= forecast.p50_days <= forecast.p90_days
    assert forecast.p10_date is None
    assert forecast.p50_date is None
    assert forecast.p90_date is None
    assert forecast.target_buffer_p50_days is None
    assert forecast.target_buffer_p90_days is None
    assert "Department of Energy" in forecast.source_citation
    assert forecast.source_url is not None
    assert forecast.delivery_score is None
    assert forecast.delivery_reliable is False
    assert any("Insufficient completed historical records" in lim for lim in forecast.limitations)
    assert any("reference_po_date" in lim for lim in forecast.limitations)


def test_unmapped_category_exposes_category_limitation() -> None:
    """Unknown equipment categories explicitly report the category data/prior gap."""
    oracle = LeadTimeOracle()
    forecast = oracle.predict(
        equipment_category="cryogenic_valve_assembly",
        historical_records=[],
        reference_po_date=date(2025, 1, 1),
        target_delivery_date="2025-07-01",
    )
    assert forecast.prediction_label == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE
    assert any("cryogenic_valve_assembly" in lim for lim in forecast.limitations)
    assert forecast.p50_date == date(2025, 1, 1) + timedelta(days=round(forecast.p50_days))
    assert forecast.target_buffer_p50_days is not None
    assert forecast.target_buffer_p90_days is not None


def test_leakage_free_time_split_and_calibrated_historical_model() -> None:
    """Time-based split prevents future outcome leakage and reports MAE, pinball loss, and coverage."""
    records = _make_historical_switchgear_records(count=36)
    # Add an early PO whose actual delivery occurred very late (after the split cutoff)
    # to verify it is excluded from training rather than leaking future outcomes.
    leaky_record = DeliveryRecord(
        po_date=date(2024, 1, 15),
        promised_date=date(2024, 5, 15),
        actual_delivery_date=date(2025, 6, 1),
        equipment_category="11kv_switchgear",
        quantity=2.0,
        vendor="Alpha Switchgear Pvt Ltd",
    )
    records.append(leaky_record)

    oracle = LeadTimeOracle(min_train_records=10, min_test_records=5, min_empirical_coverage=0.50)
    forecast = oracle.predict(
        equipment_category="11kv_switchgear",
        historical_records=records,
        reference_po_date=date(2025, 2, 1),
        target_delivery_date=date(2025, 9, 1),
        quantity=3.0,
    )
    val = forecast.validation_metrics
    assert val is not None
    assert val.validation_passed is True
    assert val.split_cutoff_po_date is not None
    assert val.train_size >= 10
    assert val.test_size >= 5
    # Verify the late-delivering early PO was NOT counted in train_size
    in_window_before_cutoff = [
        r
        for r in records
        if r.po_date < val.split_cutoff_po_date
        and r.actual_delivery_date is not None
        and r.actual_delivery_date <= val.split_cutoff_po_date
    ]
    assert val.train_size == len(in_window_before_cutoff)
    assert val.mae_days is not None and val.mae_days >= 0.0
    assert val.pinball_loss_p10 is not None and val.pinball_loss_p10 >= 0.0
    assert val.pinball_loss_p50 is not None and val.pinball_loss_p50 >= 0.0
    assert val.pinball_loss_p90 is not None and val.pinball_loss_p90 >= 0.0
    assert val.mean_pinball_loss is not None
    assert val.empirical_p10_p90_coverage is not None
    assert 0.0 <= val.empirical_p10_p90_coverage <= 1.0

    assert forecast.prediction_label == PredictionSourceLabel.CALIBRATED_HISTORICAL_MODEL
    assert forecast.p10_days <= forecast.p50_days <= forecast.p90_days
    assert forecast.contingency_buffer_days == pytest.approx(forecast.p90_days - forecast.p50_days, abs=0.02)
    assert forecast.p10_date is not None
    assert forecast.p50_date is not None
    assert forecast.p90_date is not None
    assert forecast.target_buffer_p50_days == (date(2025, 9, 1) - forecast.p50_date).days
    assert forecast.target_buffer_p90_days == (date(2025, 9, 1) - forecast.p90_date).days
    assert forecast.meets_target_at_p50 is (forecast.target_buffer_p50_days >= 0)
    assert forecast.meets_target_at_p90 is (forecast.target_buffer_p90_days >= 0)
    # Without an explicit scoring rule, delivery_score remains None and delivery_reliable=False
    assert forecast.delivery_score is None
    assert forecast.delivery_reliable is False


def test_validation_failure_prevents_calibrated_label() -> None:
    """If time-split empirical coverage fails threshold, output falls back to INDUSTRY_PRIOR_ESTIMATE."""
    records = _make_historical_switchgear_records(count=40)
    oracle = LeadTimeOracle(
        min_train_records=8,
        min_test_records=5,
        min_empirical_coverage=1.01,  # Impossible coverage threshold
    )
    forecast = oracle.predict(
        equipment_category="11kv_switchgear",
        historical_records=records,
    )
    assert forecast.validation_metrics is not None
    assert forecast.validation_metrics.validation_passed is False
    assert forecast.prediction_label == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE
    assert any("coverage" in lim.lower() for lim in forecast.limitations)


def test_mcda_integration_respects_explicit_rule_and_preserves_vendor_inputs() -> None:
    """MCDA leaves delivery MISSING without explicit rule, and scores when rule + calibrated data exist."""
    tender = Tender(
        tender_id="tnd-lt-01",
        title="11kV Switchgear Supply",
        currency="INR",
        target_delivery_date="2025-09-01",
    )
    vendor = Vendor(
        vendor_id="v-alpha",
        tender_id="tnd-lt-01",
        name="Alpha Switchgear Pvt Ltd",
        base_bid_amount=1_000_000.0,
    )
    records = _make_historical_switchgear_records(count=36)

    # 1. No scoring rule -> delivery_score=None, delivery_reliable=False; preserves vendor/warranty
    oracle_no_rule = LeadTimeOracle(min_empirical_coverage=0.50)
    report_no_rule = oracle_no_rule.predict_for_tender(
        tender=tender,
        vendors=[vendor],
        equipment_category="11kv_switchgear",
        historical_records=records,
        reference_po_date=date(2025, 2, 1),
    )
    existing = {
        "v-alpha": VendorCriterionInput(
            delivery_score=None,
            delivery_reliable=False,
            vendor_score=80.0,
            vendor_reliable=True,
            warranty_score=90.0,
            warranty_reliable=True,
        )
    }
    merged_no_rule = report_no_rule.to_criterion_inputs(existing_inputs=existing)
    assert merged_no_rule["v-alpha"].delivery_score is None
    assert merged_no_rule["v-alpha"].delivery_reliable is False
    assert merged_no_rule["v-alpha"].vendor_score == 80.0
    assert merged_no_rule["v-alpha"].warranty_score == 90.0

    # 2. Explicit rule + calibrated model -> delivery_score populated and reliable=True
    rule = DeliveryScoringRule(
        ideal_lead_time_days=90.0,
        max_acceptable_lead_time_days=240.0,
        require_calibrated=True,
    )
    oracle_with_rule = LeadTimeOracle(min_empirical_coverage=0.50, scoring_rule=rule)
    report_with_rule = oracle_with_rule.predict_for_tender(
        tender=tender,
        vendors=[vendor],
        equipment_category="11kv_switchgear",
        historical_records=records,
        reference_po_date=date(2025, 2, 1),
    )
    merged_with_rule = report_with_rule.to_criterion_inputs(existing_inputs=existing)
    assert merged_with_rule["v-alpha"].delivery_score is not None
    assert 0.0 <= merged_with_rule["v-alpha"].delivery_score <= 100.0
    assert merged_with_rule["v-alpha"].delivery_reliable is True

    spec_matrix = VendorSpecMatrix(
        tender_id=tender.tender_id,
        vendor_id=vendor.vendor_id,
        vendor_name=vendor.name,
        overall_verdict=GateVerdict.PASS_GATES,
        evaluations=[
            RequirementEvaluation(
                requirement_id="req-1",
                code="REQ-1",
                title="Safety",
                category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
                is_hard_gate=True,
                vendor_id=vendor.vendor_id,
                nli_label=NLILabel.SUPPORTED,
                scope_state=ScopeState.INCLUDED,
                verdict=GateVerdict.PASS_GATES,
                rule_triggered="PASS",
                confidence=0.95,
            )
        ],
    )
    leveled = LeveledBidResult(
        tender_id=tender.tender_id,
        vendor_id=vendor.vendor_id,
        vendor_name=vendor.name,
        base_bid_amount=1_000_000.0,
        base_currency="INR",
        normalized_currency="INR",
        base_bid_normalized=1_000_000.0,
        evaluated_cost_min=1_000_000.0,
        evaluated_cost_expected=1_000_000.0,
        evaluated_cost_max=1_000_000.0,
    )
    gate_summary = evaluate_gates(tender=tender, vendors=[vendor], spec_matrices=[spec_matrix])
    ranking = MCDAScorer().rank_bidders(
        tender_id=tender.tender_id,
        gate_summary=gate_summary,
        leveled_bids=[leveled],
        spec_matrices=[spec_matrix],
        criterion_inputs=merged_with_rule,
    )
    assert ranking.comparison_reliable is True
    assert ranking.ranked_bidders[0].criteria["delivery"].status == "VERIFIED"

    # 3. Explicit rule requiring calibration still leaves prior as delivery_score=None
    prior_report = oracle_with_rule.predict_for_tender(
        tender=tender,
        vendors=[vendor],
        equipment_category="11kv_switchgear",
        historical_records=[],
        reference_po_date=date(2025, 2, 1),
    )
    assert prior_report.forecasts[0].delivery_score is None
    assert prior_report.forecasts[0].delivery_reliable is False
