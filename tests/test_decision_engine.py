"""Tests for BidGuard Task 6: Gates, MCDA, Sensitivity Analysis, and Audit Trail."""

from __future__ import annotations

import json
from pathlib import Path

from bidguard.agents.bid_leveler import LeveledBidResult
from bidguard.agents.spec_guard import RequirementEvaluation, VendorSpecMatrix
from bidguard.decision import (
    DecisionAuditLogger,
    GateEvaluator,
    HumanOverrideRecord,
    MCDAScorer,
    SensitivityAnalyzer,
    VendorCriterionInput,
    build_audit_metadata,
    default_mcda_weights,
    evaluate_gates,
    export_html,
    export_json,
    export_markdown,
    rank_bidders,
    record_decision_bundle,
    run_sensitivity_analysis,
    write_reports,
)
from bidguard.knowledge.models import (
    DocumentRecord,
    Evidence,
    GateVerdict,
    MaterialityTier,
    NLILabel,
    ScopeState,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore


def _make_tender() -> Tender:
    return Tender(
        tender_id="tnd-11kv",
        title="11kV Switchgear Supply & Commissioning",
        currency="INR",
        rate_card={"require_gstin": True, "require_cin": True},
    )


def _make_vendors() -> list[Vendor]:
    return [
        Vendor(
            vendor_id="v-cheap-fail",
            tender_id="tnd-11kv",
            name="CheapUnsafe Co",
            gstin="27AABCU9603R1ZM",
            cin="U31909MH2015PTC123456",
            base_bid_amount=750_000.0,
        ),
        Vendor(
            vendor_id="v-alpha",
            tender_id="tnd-11kv",
            name="Alpha Power Systems",
            gstin="27AABCA1234R1Z5",
            cin="U31909MH2010PTC654321",
            base_bid_amount=1_000_000.0,
        ),
        Vendor(
            vendor_id="v-beta",
            tender_id="tnd-11kv",
            name="Beta Switchgear Ltd",
            gstin="27AABCB5678R1Z9",
            cin="U31909MH2012PTC999999",
            base_bid_amount=1_050_000.0,
        ),
    ]


def _make_spec_matrix(
    vendor_id: str,
    vendor_name: str,
    safety_verdict: GateVerdict = GateVerdict.PASS_GATES,
    perf_verdict: GateVerdict = GateVerdict.PASS_GATES,
    requires_human_signoff: bool = False,
    unreliable_reqs: list[str] | None = None,
) -> VendorSpecMatrix:
    evals = [
        RequirementEvaluation(
            requirement_id="req-safety-1",
            code="REQ-SAF-01",
            title="IEC 62271-200 Arc Flash Safety Compliance",
            category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
            is_hard_gate=True,
            vendor_id=vendor_id,
            nli_label=(
                NLILabel.CONTRADICTED
                if safety_verdict == GateVerdict.FAIL_GATES
                else NLILabel.SUPPORTED
            ),
            scope_state=(
                ScopeState.EXCLUDED
                if safety_verdict == GateVerdict.FAIL_GATES
                else ScopeState.INCLUDED
            ),
            verdict=safety_verdict,
            rule_triggered=(
                "CRITICAL_SAFETY_STATUTORY_FAILED"
                if safety_verdict == GateVerdict.FAIL_GATES
                else "CRITICAL_SAFETY_STATUTORY_SUPPORTED"
            ),
            confidence=0.95,
            evidence_ids=[f"ev-{vendor_id}-saf"],
            source_locations=[{"page_number": 4, "char_start": 100, "char_end": 180}],
        ),
        RequirementEvaluation(
            requirement_id="req-perf-1",
            code="REQ-PERF-01",
            title="Rated Short-Time Withstand Current 25kA",
            category_tier=MaterialityTier.PERFORMANCE,
            is_hard_gate=False,
            vendor_id=vendor_id,
            nli_label=(
                NLILabel.SUPPORTED
                if perf_verdict == GateVerdict.PASS_GATES
                else NLILabel.NOT_ESTABLISHED
            ),
            scope_state=(
                ScopeState.INCLUDED
                if perf_verdict == GateVerdict.PASS_GATES
                else ScopeState.CONDITIONAL
            ),
            verdict=perf_verdict,
            rule_triggered=(
                "PERFORMANCE_SUPPORTED"
                if perf_verdict == GateVerdict.PASS_GATES
                else "PERFORMANCE_CONDITIONAL"
            ),
            confidence=0.88,
            evidence_ids=[f"ev-{vendor_id}-perf"],
        ),
    ]
    overall = GateVerdict.PASS_GATES
    if any(e.verdict == GateVerdict.FAIL_GATES for e in evals):
        overall = GateVerdict.FAIL_GATES
    elif any(e.verdict == GateVerdict.CONDITIONAL for e in evals):
        overall = GateVerdict.CONDITIONAL

    return VendorSpecMatrix(
        tender_id="tnd-11kv",
        vendor_id=vendor_id,
        vendor_name=vendor_name,
        overall_verdict=overall,
        requires_human_signoff=requires_human_signoff,
        evaluations=evals,
        unreliable_requirements=unreliable_reqs or [],
    )


def _make_leveled_bid(
    vendor_id: str,
    vendor_name: str,
    base: float,
    adjustments: float,
    reliable_total: bool = True,
) -> LeveledBidResult:
    return LeveledBidResult(
        tender_id="tnd-11kv",
        vendor_id=vendor_id,
        vendor_name=vendor_name,
        base_bid_amount=base,
        base_currency="INR",
        normalized_currency="INR",
        base_bid_normalized=base,
        known_scope_adjustments=adjustments,
        tax_freight_adjustments=0.0,
        uncertain_risk_min=0.0,
        uncertain_risk_expected=0.0,
        uncertain_risk_max=0.0,
        evaluated_cost_min=base + adjustments,
        evaluated_cost_expected=base + adjustments,
        evaluated_cost_max=base + adjustments,
        reliable_total=reliable_total,
    )


def test_low_cost_gate_failing_bidder_cannot_rank_first() -> None:
    """A low-cost bidder failing a mandatory safety gate is excluded and cannot win."""
    tender = _make_tender()
    vendors = _make_vendors()
    matrices = [
        _make_spec_matrix("v-cheap-fail", "CheapUnsafe Co", safety_verdict=GateVerdict.FAIL_GATES),
        _make_spec_matrix("v-alpha", "Alpha Power Systems"),
        _make_spec_matrix("v-beta", "Beta Switchgear Ltd", perf_verdict=GateVerdict.CONDITIONAL),
    ]
    leveled_bids = [
        _make_leveled_bid("v-cheap-fail", "CheapUnsafe Co", 750_000.0, 10_000.0),
        _make_leveled_bid("v-alpha", "Alpha Power Systems", 1_000_000.0, 50_000.0),
        _make_leveled_bid("v-beta", "Beta Switchgear Ltd", 1_050_000.0, 60_000.0),
    ]
    criterion_inputs = {
        "v-cheap-fail": VendorCriterionInput(delivery_score=95.0, vendor_score=95.0, warranty_score=95.0),
        "v-alpha": VendorCriterionInput(delivery_score=85.0, vendor_score=85.0, warranty_score=80.0),
        "v-beta": VendorCriterionInput(delivery_score=75.0, vendor_score=75.0, warranty_score=70.0),
    }

    gate_summary = evaluate_gates(tender=tender, vendors=vendors, spec_matrices=matrices)
    assert gate_summary.eligible_vendor_ids == ["v-alpha", "v-beta"]
    assert gate_summary.excluded_vendor_ids == ["v-cheap-fail"]

    cheap_eval = next(e for e in gate_summary.evaluations if e.vendor_id == "v-cheap-fail")
    assert cheap_eval.automated_verdict == GateVerdict.FAIL_GATES
    assert cheap_eval.effective_verdict == GateVerdict.FAIL_GATES
    assert cheap_eval.eligible_for_ranking is False
    assert len(cheap_eval.exclusions) == 1
    assert cheap_eval.exclusions[0].gate_category == "SAFETY"
    assert cheap_eval.exclusions[0].evidence_id == "ev-v-cheap-fail-saf"

    ranking = rank_bidders(
        tender_id=tender.tender_id,
        gate_summary=gate_summary,
        leveled_bids=leveled_bids,
        spec_matrices=matrices,
        criterion_inputs=criterion_inputs,
    )
    assert ranking.applied_weights == default_mcda_weights()
    assert ranking.applied_weights == {
        "cost": 0.35,
        "technical": 0.30,
        "delivery": 0.15,
        "vendor": 0.15,
        "warranty": 0.05,
    }
    assert ranking.winner_vendor_id == "v-alpha"
    assert [b.vendor_id for b in ranking.ranked_bidders] == ["v-alpha", "v-beta"]
    assert len(ranking.excluded_bidders) == 1
    excluded = ranking.excluded_bidders[0]
    assert excluded.vendor_id == "v-cheap-fail"
    assert excluded.eligible is False
    assert excluded.rank is None
    assert excluded.total_score is None
    assert "CRITICAL_SAFETY_STATUTORY_FAILED" in excluded.exclusion_reasons[0]


def test_corporate_gates_and_human_override_distinguishability() -> None:
    """Corporate gate failures exclude bidders; human overrides preserve automated verdicts."""
    tender = _make_tender()
    v_corp = Vendor(
        vendor_id="v-corp-fail",
        tender_id="tnd-11kv",
        name="NoTax Corp",
        gstin=None,
        cin="U31909MH2018PTC111111",
        base_bid_amount=900_000.0,
    )
    v_tech = Vendor(
        vendor_id="v-tech-override",
        tender_id="tnd-11kv",
        name="OverrideTech Ltd",
        gstin="27AABCO1234R1Z1",
        cin="U31909MH2018PTC222222",
        base_bid_amount=950_000.0,
    )
    matrices = [
        _make_spec_matrix("v-corp-fail", "NoTax Corp"),
        _make_spec_matrix("v-tech-override", "OverrideTech Ltd", safety_verdict=GateVerdict.FAIL_GATES),
    ]
    override = HumanOverrideRecord(
        override_id="ovr-001",
        vendor_id="v-tech-override",
        requirement_id="req-safety-1",
        previous_verdict=GateVerdict.FAIL_GATES,
        new_verdict=GateVerdict.CONDITIONAL,
        override_by="chief.engineer@bidguard.local",
        override_at="2026-12-02T12:00:00+00:00",
        reason="Type-test certificate addendum verified by engineering board",
    )

    summary = evaluate_gates(
        tender=tender,
        vendors=[v_corp, v_tech],
        spec_matrices=matrices,
        corporate_checks={"v-corp-fail": {"tax_clearance": False, "evidence_id": "ev-tax-01"}},
        human_overrides=[override],
    )

    corp_eval = next(e for e in summary.evaluations if e.vendor_id == "v-corp-fail")
    assert corp_eval.eligible_for_ranking is False
    corp_rules = {exc.rule_triggered for exc in corp_eval.exclusions}
    assert "CORPORATE_GSTIN_MISSING" in corp_rules
    assert "CORPORATE_TAX_CLEARANCE_FAILED" in corp_rules
    assert all(exc.gate_category == "CORPORATE" for exc in corp_eval.exclusions)

    tech_eval = next(e for e in summary.evaluations if e.vendor_id == "v-tech-override")
    assert tech_eval.automated_verdict == GateVerdict.FAIL_GATES
    assert tech_eval.effective_verdict == GateVerdict.CONDITIONAL
    assert tech_eval.eligible_for_ranking is True
    assert tech_eval.exclusions[0].overridden is True
    assert len(tech_eval.overrides_applied) == 1
    assert any(gd.human_override for gd in tech_eval.gate_decisions)
    override_gd = next(gd for gd in tech_eval.gate_decisions if gd.human_override)
    assert "chief.engineer@bidguard.local" in (override_gd.override_reason or "")


def test_mcda_surfaces_missing_and_unreliable_inputs_without_fabrication() -> None:
    """Missing or unreliable MCDA inputs are flagged explicitly and comparison_reliable=False."""
    tender = _make_tender()
    vendor = Vendor(
        vendor_id="v-partial",
        tender_id="tnd-11kv",
        name="Partial Data Vendor",
        gstin="27AABCP1234R1Z2",
        cin="U31909MH2019PTC333333",
        base_bid_amount=1_000_000.0,
    )
    matrix = _make_spec_matrix(
        "v-partial",
        "Partial Data Vendor",
        requires_human_signoff=True,
        unreliable_reqs=["req-perf-1"],
    )
    leveled = _make_leveled_bid("v-partial", "Partial Data Vendor", 1_000_000.0, 25_000.0, reliable_total=False)
    gate_summary = evaluate_gates(tender=tender, vendors=[vendor], spec_matrices=[matrix])

    ranking = MCDAScorer().rank_bidders(
        tender_id=tender.tender_id,
        gate_summary=gate_summary,
        leveled_bids=[leveled],
        spec_matrices=[matrix],
        criterion_inputs=None,  # delivery, vendor, warranty missing
    )

    assert ranking.comparison_reliable is False
    assert len(ranking.reliability_warnings) >= 1
    profile = ranking.ranked_bidders[0]
    assert profile.is_complete is False
    assert set(profile.missing_inputs) == {"delivery", "vendor", "warranty"}
    assert set(profile.unreliable_inputs) == {"cost", "technical"}
    assert profile.criteria["delivery"].raw_value is None
    assert profile.criteria["delivery"].status == "MISSING"
    assert profile.criteria["cost"].status == "UNRELIABLE"
    assert profile.criteria["technical"].status == "UNRELIABLE"


def test_sensitivity_analysis_detects_cost_and_weight_flips() -> None:
    """Sensitivity analysis detects ranking flips under ±10% cost shifts and alternative weights."""
    tender = _make_tender()
    v1 = Vendor(
        vendor_id="v-lowcost",
        tender_id="tnd-11kv",
        name="LowCost Corp",
        gstin="27AABCL1111R1Z1",
        cin="U31909MH2020PTC111111",
        base_bid_amount=900_000.0,
    )
    v2 = Vendor(
        vendor_id="v-highspec",
        tender_id="tnd-11kv",
        name="HighSpec Corp",
        gstin="27AABCH2222R1Z2",
        cin="U31909MH2020PTC222222",
        base_bid_amount=950_000.0,
    )
    matrices = [
        _make_spec_matrix("v-lowcost", "LowCost Corp", perf_verdict=GateVerdict.CONDITIONAL),
        _make_spec_matrix("v-highspec", "HighSpec Corp", perf_verdict=GateVerdict.PASS_GATES),
    ]
    leveled_bids = [
        _make_leveled_bid("v-lowcost", "LowCost Corp", 700_000.0, 150_000.0),  # total 850k
        _make_leveled_bid("v-highspec", "HighSpec Corp", 950_000.0, 200_000.0),  # total 1.15M
    ]
    criterion_inputs = {
        "v-lowcost": VendorCriterionInput(delivery_score=88.0, vendor_score=85.0, warranty_score=80.0),
        "v-highspec": VendorCriterionInput(delivery_score=90.0, vendor_score=86.0, warranty_score=82.0),
    }

    gate_summary = evaluate_gates(tender=tender, vendors=[v1, v2], spec_matrices=matrices)
    sensitivity = run_sensitivity_analysis(
        tender_id=tender.tender_id,
        gate_summary=gate_summary,
        leveled_bids=leveled_bids,
        spec_matrices=matrices,
        criterion_inputs=criterion_inputs,
    )

    assert sensitivity.baseline_winner_id == "v-lowcost"
    assert sensitivity.any_flip_detected is True
    assert len(sensitivity.flip_scenarios) >= 1
    assert any(s.winner_flipped and s.scenario_winner_id == "v-highspec" for s in sensitivity.flip_scenarios)
    assert any(s.scenario_type == "COST_SHIFT" for s in sensitivity.all_scenarios)
    assert any(s.scenario_type == "WEIGHT_PROFILE" for s in sensitivity.all_scenarios)


def test_audit_trail_persistence_and_report_exports(tmp_path: Path) -> None:
    """Audit logger records full provenance, human overrides, SQLite events, and exports JSON/MD/HTML."""
    store = KnowledgeStore(":memory:")
    store.init_schema()
    try:
        from bidguard.knowledge.models import Requirement

        tender = _make_tender()
        store.create_tender(tender)
        store.add_requirement(
            Requirement(
                requirement_id="req-safety-1",
                tender_id=tender.tender_id,
                code="REQ-SAF-01",
                title="IEC 62271-200 Arc Flash Safety Compliance",
                category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
                is_hard_gate=True,
            )
        )
        store.add_requirement(
            Requirement(
                requirement_id="req-perf-1",
                tender_id=tender.tender_id,
                code="REQ-PERF-01",
                title="Rated Short-Time Withstand Current 25kA",
                category_tier=MaterialityTier.PERFORMANCE,
                is_hard_gate=False,
            )
        )
        vendors = _make_vendors()[:2]
        for v in vendors:
            store.add_vendor(v)

        doc = DocumentRecord(
            doc_version_id="doc-001",
            tender_id=tender.tender_id,
            vendor_id="v-alpha",
            doc_role="VENDOR_BID",
            filename="alpha_bid.pdf",
            sha256="a" * 64,
            parser_version="pdfplumber-0.11",
        )
        store.add_document(doc)
        store.add_evidence(
            Evidence(
                evidence_id="ev-v-cheap-fail-saf",
                doc_version_id="doc-001",
                vendor_id="v-alpha",
                page_number=4,
                char_start=100,
                char_end=180,
                quote_text="Arc flash compliance excluded from base scope.",
                normalized_text_hash="b" * 64,
                nli_label=NLILabel.CONTRADICTED,
                confidence=0.95,
            )
        )

        matrices = [
            _make_spec_matrix("v-cheap-fail", "CheapUnsafe Co", safety_verdict=GateVerdict.FAIL_GATES),
            _make_spec_matrix("v-alpha", "Alpha Power Systems"),
        ]
        override = HumanOverrideRecord(
            override_id="ovr-audit-1",
            vendor_id="v-cheap-fail",
            requirement_id="req-safety-1",
            previous_verdict=GateVerdict.FAIL_GATES,
            new_verdict=GateVerdict.CONDITIONAL,
            override_by="qa.lead@bidguard.local",
            override_at="2026-12-02T14:30:00+00:00",
            reason="Conditional acceptance pending witness test",
        )
        gate_summary = GateEvaluator(store=store).evaluate(
            tender=tender,
            vendors=vendors,
            spec_matrices=matrices,
            human_overrides=[override],
        )
        leveled_bids = [
            _make_leveled_bid("v-cheap-fail", "CheapUnsafe Co", 750_000.0, 20_000.0),
            _make_leveled_bid("v-alpha", "Alpha Power Systems", 1_000_000.0, 50_000.0),
        ]
        criterion_inputs = {
            "v-cheap-fail": VendorCriterionInput(delivery_score=80.0, vendor_score=80.0, warranty_score=80.0),
            "v-alpha": VendorCriterionInput(delivery_score=90.0, vendor_score=90.0, warranty_score=90.0),
        }
        ranking = MCDAScorer().rank_bidders(
            tender_id=tender.tender_id,
            gate_summary=gate_summary,
            leveled_bids=leveled_bids,
            spec_matrices=matrices,
            criterion_inputs=criterion_inputs,
        )
        sensitivity = SensitivityAnalyzer().analyze(
            tender_id=tender.tender_id,
            gate_summary=gate_summary,
            leveled_bids=leveled_bids,
            spec_matrices=matrices,
            criterion_inputs=criterion_inputs,
        )

        metadata = build_audit_metadata(
            tender_id=tender.tender_id,
            documents=[doc],
            model_names=["heuristic-nli-v1"],
            prompt_rule_version="bidguard-rules-2026.12",
            retrieved_evidence_ids=["ev-v-cheap-fail-saf"],
            cost_assumptions={"tax_rate_pct": 18.0, "freight_mode": "DDP"},
        )
        bundle = record_decision_bundle(
            tender_id=tender.tender_id,
            tender_title=tender.title,
            gate_summary=gate_summary,
            mcda_ranking=ranking,
            sensitivity_analysis=sensitivity,
            metadata=metadata,
            store=store,
        )

        # Verify SQLite persistence
        stored_gates = store.list_gate_decisions(tender.tender_id)
        assert len(stored_gates) >= 3
        assert any(g.human_override for g in stored_gates)

        events = store.list_audit_events(tender.tender_id)
        event_types = [e.event_type for e in events]
        assert "GATE_EVALUATION_COMPLETED" in event_types
        assert "HUMAN_OVERRIDE_RECORDED" in event_types
        assert "MCDA_RANKING_COMPLETED" in event_types
        assert "SENSITIVITY_ANALYSIS_COMPLETED" in event_types
        assert "DECISION_AUDIT_FINALIZED" in event_types
        assert len(bundle.audit_event_ids) == len(events)

        # Verify provenance fields
        assert bundle.metadata.doc_hashes == {"doc-001": "a" * 64}
        assert "pdfplumber-0.11" in bundle.metadata.parser_names
        assert bundle.metadata.model_names == ["heuristic-nli-v1"]
        assert bundle.metadata.prompt_rule_version == "bidguard-rules-2026.12"
        assert bundle.metadata.retrieved_evidence_ids == ["ev-v-cheap-fail-saf"]
        assert bundle.metadata.cost_assumptions == {"tax_rate_pct": 18.0, "freight_mode": "DDP"}
        assert len(bundle.human_overrides) == 1

        # Verify JSON, Markdown, and HTML exports
        json_text = export_json(bundle)
        parsed_json = json.loads(json_text)
        assert parsed_json["tender_id"] == tender.tender_id
        assert parsed_json["human_overrides"][0]["override_by"] == "qa.lead@bidguard.local"

        md_text = export_markdown(bundle)
        assert "BidGuard Decision Audit Report" in md_text
        assert "qa.lead@bidguard.local" in md_text
        assert "bidguard-rules-2026.12" in md_text

        html_text = export_html(bundle)
        assert "<!DOCTYPE html>" in html_text
        assert "qa.lead@bidguard.local" in html_text

        written = write_reports(bundle, tmp_path)
        assert written["json"].is_file()
        assert written["markdown"].is_file()
        assert written["html"].is_file()
    finally:
        store.close()
