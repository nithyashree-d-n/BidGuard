"""BidGuard Layer 6 Decision Audit logger and report exporters (JSON, Markdown, HTML)."""

from __future__ import annotations

import html
import json
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bidguard.decision.models import (
    AuditMetadata,
    BidderMCDAProfile,
    DecisionAuditBundle,
    GateEvaluationSummary,
    HumanOverrideRecord,
    MCDARankingResult,
    SensitivityAnalysisResult,
    utc_now_iso,
)
from bidguard.knowledge.models import AuditEvent, DocumentRecord
from bidguard.knowledge.store import KnowledgeStore


def _dedupe_preserve_order(items: Sequence[str] | None) -> list[str]:
    if not items:
        return []
    return list(dict.fromkeys(str(item) for item in items if item))


def _dedupe_overrides(
    gate_summary: GateEvaluationSummary,
    explicit_overrides: Sequence[HumanOverrideRecord] | None = None,
) -> list[HumanOverrideRecord]:
    by_id: dict[str, HumanOverrideRecord] = {}
    for evaluation in gate_summary.evaluations:
        for override in evaluation.overrides_applied:
            by_id[override.override_id] = override
    if explicit_overrides:
        for override in explicit_overrides:
            by_id[override.override_id] = override
    return list(by_id.values())


def _new_audit_event_id() -> str:
    return f"evt-{uuid.uuid4().hex[:16]}"


def _format_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def _format_json_inline(value: Any) -> str:
    if not value:
        return "None"
    return json.dumps(value, sort_keys=True)


def build_audit_metadata(
    tender_id: str,
    documents: Sequence[DocumentRecord] | None = None,
    parser_names: Sequence[str] | None = None,
    model_names: Sequence[str] | None = None,
    prompt_rule_version: str = "bidguard-rules-v1",
    retrieved_evidence_ids: Sequence[str] | None = None,
    cost_assumptions: Mapping[str, Any] | None = None,
) -> AuditMetadata:
    """Build provenance metadata from tender documents, parsers, models, and assumptions."""
    doc_hashes: dict[str, str] = {}
    extracted_parsers: list[str] = list(parser_names or [])

    if documents:
        for doc in documents:
            doc_hashes[doc.doc_version_id] = doc.sha256
            if doc.parser_version:
                extracted_parsers.append(doc.parser_version)
            if doc.ocr_engine:
                extracted_parsers.append(f"ocr:{doc.ocr_engine}")

    return AuditMetadata(
        tender_id=tender_id,
        doc_hashes=dict(sorted(doc_hashes.items())),
        parser_names=_dedupe_preserve_order(extracted_parsers),
        model_names=_dedupe_preserve_order(model_names),
        prompt_rule_version=prompt_rule_version,
        retrieved_evidence_ids=_dedupe_preserve_order(retrieved_evidence_ids),
        cost_assumptions=dict(cost_assumptions) if cost_assumptions else {},
    )


def record_decision_bundle(
    tender_id: str,
    gate_summary: GateEvaluationSummary,
    mcda_ranking: MCDARankingResult,
    sensitivity_analysis: SensitivityAnalysisResult,
    metadata: AuditMetadata | None = None,
    tender_title: str | None = None,
    human_overrides: Sequence[HumanOverrideRecord] | None = None,
    store: KnowledgeStore | None = None,
    actor: str = "bidguard-decision-engine",
) -> DecisionAuditBundle:
    """Assemble a DecisionAuditBundle and optionally persist immutable AuditEvents."""
    resolved_metadata = metadata or AuditMetadata(tender_id=tender_id)
    collected_overrides = _dedupe_overrides(gate_summary, human_overrides)
    audit_event_ids: list[str] = []

    if store is not None:
        gate_decisions_payload = [
            gd.model_dump(mode="json")
            for evaluation in gate_summary.evaluations
            for gd in evaluation.gate_decisions
        ]
        overrides_payload = [ov.model_dump(mode="json") for ov in collected_overrides]

        events: list[AuditEvent] = [
            AuditEvent(
                audit_event_id=_new_audit_event_id(),
                tender_id=tender_id,
                event_type="GATE_EVALUATION_COMPLETED",
                actor=actor,
                payload={
                    "tender_id": tender_id,
                    "eligible_vendor_ids": list(gate_summary.eligible_vendor_ids),
                    "excluded_vendor_ids": list(gate_summary.excluded_vendor_ids),
                    "evaluation_count": len(gate_summary.evaluations),
                    "gate_decisions": gate_decisions_payload,
                },
            ),
            *(
                AuditEvent(
                    audit_event_id=_new_audit_event_id(),
                    tender_id=tender_id,
                    event_type="HUMAN_OVERRIDE_RECORDED",
                    actor=ov.override_by,
                    payload=ov.model_dump(mode="json"),
                )
                for ov in collected_overrides
            ),
            AuditEvent(
                audit_event_id=_new_audit_event_id(),
                tender_id=tender_id,
                event_type="MCDA_RANKING_COMPLETED",
                actor=actor,
                payload={
                    "tender_id": tender_id,
                    "winner_vendor_id": mcda_ranking.winner_vendor_id,
                    "winner_vendor_name": mcda_ranking.winner_vendor_name,
                    "applied_weights": dict(mcda_ranking.applied_weights),
                    "comparison_reliable": mcda_ranking.comparison_reliable,
                    "reliability_warnings": list(mcda_ranking.reliability_warnings),
                    "ranked_vendor_ids": [b.vendor_id for b in mcda_ranking.ranked_bidders],
                    "excluded_vendor_ids": [b.vendor_id for b in mcda_ranking.excluded_bidders],
                },
            ),
            AuditEvent(
                audit_event_id=_new_audit_event_id(),
                tender_id=tender_id,
                event_type="SENSITIVITY_ANALYSIS_COMPLETED",
                actor=actor,
                payload={
                    "tender_id": tender_id,
                    "baseline_winner_id": sensitivity_analysis.baseline_winner_id,
                    "any_flip_detected": sensitivity_analysis.any_flip_detected,
                    "flip_scenarios": [
                        s.scenario_name for s in sensitivity_analysis.flip_scenarios
                    ],
                    "scenario_count": len(sensitivity_analysis.all_scenarios),
                },
            ),
            AuditEvent(
                audit_event_id=_new_audit_event_id(),
                tender_id=tender_id,
                event_type="DECISION_AUDIT_FINALIZED",
                actor=actor,
                payload={
                    "tender_id": tender_id,
                    "tender_title": tender_title,
                    "doc_hashes": dict(resolved_metadata.doc_hashes),
                    "parser_names": list(resolved_metadata.parser_names),
                    "model_names": list(resolved_metadata.model_names),
                    "prompt_rule_version": resolved_metadata.prompt_rule_version,
                    "retrieved_evidence_ids": list(resolved_metadata.retrieved_evidence_ids),
                    "cost_assumptions": dict(resolved_metadata.cost_assumptions),
                    "gate_decisions": gate_decisions_payload,
                    "human_overrides": overrides_payload,
                    "winner_vendor_id": mcda_ranking.winner_vendor_id,
                    "any_flip_detected": sensitivity_analysis.any_flip_detected,
                },
            ),
        ]

        for event in events:
            store.log_audit_event(event)
            audit_event_ids.append(event.audit_event_id)

    return DecisionAuditBundle(
        tender_id=tender_id,
        tender_title=tender_title,
        generated_at=utc_now_iso(),
        metadata=resolved_metadata,
        gate_summary=gate_summary,
        mcda_ranking=mcda_ranking,
        sensitivity_analysis=sensitivity_analysis,
        human_overrides=collected_overrides,
        audit_event_ids=audit_event_ids,
    )


def export_json(bundle: DecisionAuditBundle) -> str:
    """Export a DecisionAuditBundle as pretty-printed deterministic JSON."""
    return bundle.model_dump_json(indent=2)


def _format_bidder_warnings_md(bidder: BidderMCDAProfile) -> str:
    parts: list[str] = []
    if bidder.missing_inputs:
        parts.append(f"missing={', '.join(bidder.missing_inputs)}")
    if bidder.unreliable_inputs:
        parts.append(f"unreliable={', '.join(bidder.unreliable_inputs)}")
    return "; ".join(parts) if parts else "None"


def export_markdown(bundle: DecisionAuditBundle) -> str:
    """Export a DecisionAuditBundle as a structured Markdown report."""
    lines: list[str] = []
    title_suffix = f" — {bundle.tender_title}" if bundle.tender_title else ""
    lines.append(f"# BidGuard Decision Audit Report: {bundle.tender_id}{title_suffix}")
    lines.append("")
    lines.append(f"- **Generated At:** `{bundle.generated_at}`")
    lines.append(f"- **Tender ID:** `{bundle.tender_id}`")
    if bundle.tender_title:
        lines.append(f"- **Tender Title:** {bundle.tender_title}")
    lines.append("")

    # 1. Tender & Provenance Metadata
    meta = bundle.metadata
    lines.append("## 1. Tender & Provenance Metadata")
    lines.append("")
    lines.append(f"- **Prompt Rule Version:** `{meta.prompt_rule_version}`")
    lines.append(
        f"- **Parsers:** {', '.join(f'`{p}`' for p in meta.parser_names) or 'None'}"
    )
    lines.append(
        f"- **Models:** {', '.join(f'`{m}`' for m in meta.model_names) or 'None'}"
    )
    lines.append(
        f"- **Retrieved Evidence IDs:** {', '.join(f'`{e}`' for e in meta.retrieved_evidence_ids) or 'None'}"
    )
    lines.append(
        f"- **Audit Event IDs:** {', '.join(f'`{eid}`' for eid in bundle.audit_event_ids) or 'None'}"
    )
    lines.append(f"- **Cost Assumptions:** `{_format_json_inline(meta.cost_assumptions)}`")
    lines.append("")
    lines.append("### Document Hashes (SHA-256)")
    lines.append("")
    if meta.doc_hashes:
        lines.append("| Document ID | SHA-256 |")
        lines.append("|---|---|")
        for doc_id, sha in meta.doc_hashes.items():
            lines.append(f"| `{doc_id}` | `{sha}` |")
    else:
        lines.append("_No document hashes recorded._")
    lines.append("")

    # 2. Mandatory Gate Decisions & Human Overrides
    lines.append("## 2. Mandatory Gate Decisions & Human Overrides")
    lines.append("")
    lines.append(
        f"- **Eligible Vendors:** {', '.join(f'`{v}`' for v in bundle.gate_summary.eligible_vendor_ids) or 'None'}"
    )
    lines.append(
        f"- **Excluded Vendors:** {', '.join(f'`{v}`' for v in bundle.gate_summary.excluded_vendor_ids) or 'None'}"
    )
    lines.append("")
    if bundle.gate_summary.evaluations:
        lines.append("| Vendor | Automated Verdict | Effective Verdict | Eligible | Exclusions | Overrides |")
        lines.append("|---|---|---|---|---|---|")
        for ev in bundle.gate_summary.evaluations:
            excl_summary = (
                "; ".join(
                    f"{ex.gate_category}:{ex.rule_triggered} ({ex.verdict.value})"
                    for ex in ev.exclusions
                )
                or "None"
            )
            ov_count = len(ev.overrides_applied)
            lines.append(
                f"| {ev.vendor_name} (`{ev.vendor_id}`) | `{ev.automated_verdict.value}` | "
                f"`{ev.effective_verdict.value}` | `{ev.eligible_for_ranking}` | {excl_summary} | {ov_count} |"
            )
    else:
        lines.append("_No gate evaluations recorded._")
    lines.append("")

    lines.append("### Human Overrides")
    lines.append("")
    if bundle.human_overrides:
        lines.append("| Override ID | Vendor ID | Gate / Req | Previous | New | Actor | Timestamp | Reason |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for ov in bundle.human_overrides:
            target = ov.gate_id or ov.requirement_id or "VENDOR_LEVEL"
            lines.append(
                f"| `{ov.override_id}` | `{ov.vendor_id}` | `{target}` | "
                f"`{ov.previous_verdict.value}` | `{ov.new_verdict.value}` | "
                f"{ov.override_by} | `{ov.override_at}` | {ov.reason} |"
            )
    else:
        lines.append("_No human overrides recorded._")
    lines.append("")

    # 3. MCDA Ranking
    mcda = bundle.mcda_ranking
    lines.append("## 3. MCDA Ranking")
    lines.append("")
    lines.append(
        f"- **Winner:** {mcda.winner_vendor_name or 'None'} (`{mcda.winner_vendor_id or 'N/A'}`)"
    )
    lines.append(f"- **Applied Weights:** `{_format_json_inline(mcda.applied_weights)}`")
    lines.append(f"- **Comparison Reliable:** `{mcda.comparison_reliable}`")
    if mcda.reliability_warnings:
        lines.append("- **Reliability Warnings:**")
        for warning in mcda.reliability_warnings:
            lines.append(f"  - {warning}")
    lines.append("")

    lines.append("### Ranked Eligible Bidders")
    lines.append("")
    if mcda.ranked_bidders:
        lines.append("| Rank | Vendor | Total Score | Complete | Warnings | Criteria Breakdown |")
        lines.append("|---|---|---|---|---|---|")
        for bidder in mcda.ranked_bidders:
            criteria_str = (
                ", ".join(
                    f"{name}={_format_score(score.normalized_score)} (w={score.weight:.2f}, {score.status})"
                    for name, score in bidder.criteria.items()
                )
                or "None"
            )
            lines.append(
                f"| {bidder.rank if bidder.rank is not None else '-'} | "
                f"{bidder.vendor_name} (`{bidder.vendor_id}`) | "
                f"{_format_score(bidder.total_score)} | `{bidder.is_complete}` | "
                f"{_format_bidder_warnings_md(bidder)} | {criteria_str} |"
            )
    else:
        lines.append("_No eligible bidders ranked._")
    lines.append("")

    lines.append("### Gate-Excluded Bidders")
    lines.append("")
    if mcda.excluded_bidders:
        lines.append("| Vendor | Gate Verdict | Exclusion Reasons |")
        lines.append("|---|---|---|")
        for bidder in mcda.excluded_bidders:
            reasons = "; ".join(bidder.exclusion_reasons) or "Mandatory gate failure"
            lines.append(
                f"| {bidder.vendor_name} (`{bidder.vendor_id}`) | `{bidder.gate_verdict.value}` | {reasons} |"
            )
    else:
        lines.append("_No bidders excluded by mandatory gates._")
    lines.append("")

    # 4. Sensitivity Analysis
    sens = bundle.sensitivity_analysis
    lines.append("## 4. Sensitivity Analysis")
    lines.append("")
    lines.append(f"- **Baseline Winner:** `{sens.baseline_winner_id or 'N/A'}`")
    lines.append(f"- **Any Winner Flip Detected:** `{sens.any_flip_detected}`")
    lines.append(f"- **Scenarios Tested:** {len(sens.all_scenarios)}")
    lines.append(f"- **Flip Scenarios Count:** {len(sens.flip_scenarios)}")
    lines.append("")
    if sens.all_scenarios:
        lines.append("| Scenario | Type | Baseline Winner | Scenario Winner | Flipped | Ranked Order |")
        lines.append("|---|---|---|---|---|---|")
        for sc in sens.all_scenarios:
            order = ", ".join(f"`{v}`" for v in sc.ranked_order) or "N/A"
            lines.append(
                f"| `{sc.scenario_name}` | `{sc.scenario_type}` | "
                f"`{sc.baseline_winner_id or 'N/A'}` | `{sc.scenario_winner_id or 'N/A'}` | "
                f"`{sc.winner_flipped}` | {order} |"
            )
    else:
        lines.append("_No sensitivity scenarios executed._")
    lines.append("")
    return "\n".join(lines)


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _render_html_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head_cells = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body_rows = "".join(
        f"<tr>{''.join(f'<td>{cell}</td>' for cell in row)}</tr>" for row in rows
    )
    return f"<table><thead><tr>{head_cells}</tr></thead><tbody>{body_rows}</tbody></table>"


def export_html(bundle: DecisionAuditBundle) -> str:
    """Export a DecisionAuditBundle as a self-contained HTML report with escaped values."""
    meta = bundle.metadata
    mcda = bundle.mcda_ranking
    sens = bundle.sensitivity_analysis

    title_text = f"BidGuard Decision Audit Report: {bundle.tender_id}"
    if bundle.tender_title:
        title_text = f"{title_text} — {bundle.tender_title}"

    # Section 1: Metadata
    doc_hash_section = (
        _render_html_table(
            ["Document ID", "SHA-256"],
            [[f"<code>{_esc(k)}</code>", f"<code>{_esc(v)}</code>"] for k, v in meta.doc_hashes.items()],
        )
        if meta.doc_hashes
        else "<p><em>No document hashes recorded.</em></p>"
    )

    # Section 2: Gates & Overrides
    gate_rows = [
        [
            f"{_esc(ev.vendor_name)} (<code>{_esc(ev.vendor_id)}</code>)",
            f"<code>{_esc(ev.automated_verdict.value)}</code>",
            f"<code>{_esc(ev.effective_verdict.value)}</code>",
            f"<code>{_esc(ev.eligible_for_ranking)}</code>",
            _esc(
                "; ".join(
                    f"{ex.gate_category}:{ex.rule_triggered} ({ex.verdict.value})"
                    for ex in ev.exclusions
                )
                or "None"
            ),
            _esc(len(ev.overrides_applied)),
        ]
        for ev in bundle.gate_summary.evaluations
    ]
    gate_section = (
        _render_html_table(
            ["Vendor", "Automated Verdict", "Effective Verdict", "Eligible", "Exclusions", "Overrides"],
            gate_rows,
        )
        if gate_rows
        else "<p><em>No gate evaluations recorded.</em></p>"
    )

    override_rows = [
        [
            f"<code>{_esc(ov.override_id)}</code>",
            f"<code>{_esc(ov.vendor_id)}</code>",
            f"<code>{_esc(ov.gate_id or ov.requirement_id or 'VENDOR_LEVEL')}</code>",
            f"<code>{_esc(ov.previous_verdict.value)}</code>",
            f"<code>{_esc(ov.new_verdict.value)}</code>",
            _esc(ov.override_by),
            f"<code>{_esc(ov.override_at)}</code>",
            _esc(ov.reason),
        ]
        for ov in bundle.human_overrides
    ]
    override_section = (
        _render_html_table(
            ["Override ID", "Vendor ID", "Gate / Req", "Previous", "New", "Actor", "Timestamp", "Reason"],
            override_rows,
        )
        if override_rows
        else "<p><em>No human overrides recorded.</em></p>"
    )

    # Section 3: MCDA Ranking
    warnings_html = ""
    if mcda.reliability_warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in mcda.reliability_warnings)
        warnings_html = f"<div><strong>Reliability Warnings:</strong><ul>{items}</ul></div>"

    ranked_rows = [
        [
            _esc(bidder.rank if bidder.rank is not None else "-"),
            f"{_esc(bidder.vendor_name)} (<code>{_esc(bidder.vendor_id)}</code>)",
            _esc(_format_score(bidder.total_score)),
            f"<code>{_esc(bidder.is_complete)}</code>",
            _esc(_format_bidder_warnings_md(bidder)),
            _esc(
                ", ".join(
                    f"{name}={_format_score(score.normalized_score)} (w={score.weight:.2f}, {score.status})"
                    for name, score in bidder.criteria.items()
                )
                or "None"
            ),
        ]
        for bidder in mcda.ranked_bidders
    ]
    ranked_section = (
        _render_html_table(
            ["Rank", "Vendor", "Total Score", "Complete", "Warnings", "Criteria Breakdown"],
            ranked_rows,
        )
        if ranked_rows
        else "<p><em>No eligible bidders ranked.</em></p>"
    )

    excluded_rows = [
        [
            f"{_esc(bidder.vendor_name)} (<code>{_esc(bidder.vendor_id)}</code>)",
            f"<code>{_esc(bidder.gate_verdict.value)}</code>",
            _esc("; ".join(bidder.exclusion_reasons) or "Mandatory gate failure"),
        ]
        for bidder in mcda.excluded_bidders
    ]
    excluded_section = (
        _render_html_table(
            ["Vendor", "Gate Verdict", "Exclusion Reasons"],
            excluded_rows,
        )
        if excluded_rows
        else "<p><em>No bidders excluded by mandatory gates.</em></p>"
    )

    # Section 4: Sensitivity Analysis
    sens_rows = [
        [
            f"<code>{_esc(sc.scenario_name)}</code>",
            f"<code>{_esc(sc.scenario_type)}</code>",
            f"<code>{_esc(sc.baseline_winner_id or 'N/A')}</code>",
            f"<code>{_esc(sc.scenario_winner_id or 'N/A')}</code>",
            f"<code>{_esc(sc.winner_flipped)}</code>",
            ", ".join(f"<code>{_esc(v)}</code>" for v in sc.ranked_order) or "N/A",
        ]
        for sc in sens.all_scenarios
    ]
    sens_section = (
        _render_html_table(
            ["Scenario", "Type", "Baseline Winner", "Scenario Winner", "Flipped", "Ranked Order"],
            sens_rows,
        )
        if sens_rows
        else "<p><em>No sensitivity scenarios executed.</em></p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{_esc(title_text)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem; color: #1f2937; line-height: 1.5; }}
    h1, h2, h3 {{ color: #111827; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.5rem 0.75rem; text-align: left; vertical-align: top; }}
    th {{ background-color: #f3f4f6; font-weight: 600; }}
    code {{ background-color: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 3px; font-size: 0.88em; }}
    ul {{ margin: 0.5rem 0 1rem 1.25rem; }}
  </style>
</head>
<body>
  <h1>{_esc(title_text)}</h1>
  <ul>
    <li><strong>Generated At:</strong> <code>{_esc(bundle.generated_at)}</code></li>
    <li><strong>Tender ID:</strong> <code>{_esc(bundle.tender_id)}</code></li>
    <li><strong>Tender Title:</strong> {_esc(bundle.tender_title or 'N/A')}</li>
  </ul>

  <h2>1. Tender &amp; Provenance Metadata</h2>
  <ul>
    <li><strong>Prompt Rule Version:</strong> <code>{_esc(meta.prompt_rule_version)}</code></li>
    <li><strong>Parsers:</strong> {_esc(', '.join(meta.parser_names) or 'None')}</li>
    <li><strong>Models:</strong> {_esc(', '.join(meta.model_names) or 'None')}</li>
    <li><strong>Retrieved Evidence IDs:</strong> {_esc(', '.join(meta.retrieved_evidence_ids) or 'None')}</li>
    <li><strong>Audit Event IDs:</strong> {_esc(', '.join(bundle.audit_event_ids) or 'None')}</li>
    <li><strong>Cost Assumptions:</strong> <code>{_esc(_format_json_inline(meta.cost_assumptions))}</code></li>
  </ul>
  <h3>Document Hashes (SHA-256)</h3>
  {doc_hash_section}

  <h2>2. Mandatory Gate Decisions &amp; Human Overrides</h2>
  <ul>
    <li><strong>Eligible Vendors:</strong> {_esc(', '.join(bundle.gate_summary.eligible_vendor_ids) or 'None')}</li>
    <li><strong>Excluded Vendors:</strong> {_esc(', '.join(bundle.gate_summary.excluded_vendor_ids) or 'None')}</li>
  </ul>
  {gate_section}
  <h3>Human Overrides</h3>
  {override_section}

  <h2>3. MCDA Ranking</h2>
  <ul>
    <li><strong>Winner:</strong> {_esc(mcda.winner_vendor_name or 'None')} (<code>{_esc(mcda.winner_vendor_id or 'N/A')}</code>)</li>
    <li><strong>Applied Weights:</strong> <code>{_esc(_format_json_inline(mcda.applied_weights))}</code></li>
    <li><strong>Comparison Reliable:</strong> <code>{_esc(mcda.comparison_reliable)}</code></li>
  </ul>
  {warnings_html}
  <h3>Ranked Eligible Bidders</h3>
  {ranked_section}
  <h3>Gate-Excluded Bidders</h3>
  {excluded_section}

  <h2>4. Sensitivity Analysis</h2>
  <ul>
    <li><strong>Baseline Winner:</strong> <code>{_esc(sens.baseline_winner_id or 'N/A')}</code></li>
    <li><strong>Any Winner Flip Detected:</strong> <code>{_esc(sens.any_flip_detected)}</code></li>
    <li><strong>Scenarios Tested:</strong> {_esc(len(sens.all_scenarios))}</li>
    <li><strong>Flip Scenarios Count:</strong> {_esc(len(sens.flip_scenarios))}</li>
  </ul>
  {sens_section}
</body>
</html>
"""


def write_reports(
    bundle: DecisionAuditBundle,
    output_dir: Path | str,
    stem: str = "decision_audit",
) -> dict[str, Path]:
    """Write JSON, Markdown, and HTML audit reports to output_dir."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"{stem}.json"
    md_path = target_dir / f"{stem}.md"
    html_path = target_dir / f"{stem}.html"

    json_path.write_text(export_json(bundle), encoding="utf-8")
    md_path.write_text(export_markdown(bundle), encoding="utf-8")
    html_path.write_text(export_html(bundle), encoding="utf-8")

    return {
        "json": json_path,
        "markdown": md_path,
        "html": html_path,
    }


class DecisionAuditLogger:
    """Facade for building audit metadata, logging immutable events, and exporting reports."""

    def __init__(
        self,
        store: KnowledgeStore | None = None,
        default_actor: str = "bidguard-decision-engine",
    ) -> None:
        self.store = store
        self.default_actor = default_actor

    @staticmethod
    def build_audit_metadata(
        tender_id: str,
        documents: Sequence[DocumentRecord] | None = None,
        parser_names: Sequence[str] | None = None,
        model_names: Sequence[str] | None = None,
        prompt_rule_version: str = "bidguard-rules-v1",
        retrieved_evidence_ids: Sequence[str] | None = None,
        cost_assumptions: Mapping[str, Any] | None = None,
    ) -> AuditMetadata:
        return build_audit_metadata(
            tender_id=tender_id,
            documents=documents,
            parser_names=parser_names,
            model_names=model_names,
            prompt_rule_version=prompt_rule_version,
            retrieved_evidence_ids=retrieved_evidence_ids,
            cost_assumptions=cost_assumptions,
        )

    def record_decision_bundle(
        self,
        tender_id: str,
        gate_summary: GateEvaluationSummary,
        mcda_ranking: MCDARankingResult,
        sensitivity_analysis: SensitivityAnalysisResult,
        metadata: AuditMetadata | None = None,
        tender_title: str | None = None,
        human_overrides: Sequence[HumanOverrideRecord] | None = None,
        store: KnowledgeStore | None = None,
        actor: str | None = None,
    ) -> DecisionAuditBundle:
        return record_decision_bundle(
            tender_id=tender_id,
            gate_summary=gate_summary,
            mcda_ranking=mcda_ranking,
            sensitivity_analysis=sensitivity_analysis,
            metadata=metadata,
            tender_title=tender_title,
            human_overrides=human_overrides,
            store=store if store is not None else self.store,
            actor=actor or self.default_actor,
        )

    @staticmethod
    def export_json(bundle: DecisionAuditBundle) -> str:
        return export_json(bundle)

    @staticmethod
    def export_markdown(bundle: DecisionAuditBundle) -> str:
        return export_markdown(bundle)

    @staticmethod
    def export_html(bundle: DecisionAuditBundle) -> str:
        return export_html(bundle)

    @staticmethod
    def write_reports(
        bundle: DecisionAuditBundle,
        output_dir: Path | str,
        stem: str = "decision_audit",
    ) -> dict[str, Path]:
        return write_reports(bundle=bundle, output_dir=output_dir, stem=stem)
