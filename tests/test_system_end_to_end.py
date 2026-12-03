"""System tests: bundled sample PDFs, Streamlit UI, real MCP clients, packaging data."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import bidguard.ui.app as ui
from bidguard.agents.lead_time_oracle import load_delivery_records_from_csv
from bidguard.core.config import BidGuardSettings
from bidguard.core.hashing import sha256_file
from bidguard.decision.audit import export_html, export_json, export_markdown
from bidguard.decision.models import HumanOverrideRecord
from bidguard.knowledge.models import GateVerdict

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_tender"
MODULE = "bidguard.mcp_server.server"


def _run_sample(overrides=()):
    tender, vendors, reqs, items, files, category, source = ui._discover_folder_package(SAMPLE)
    assert source == "manifest"
    records, warnings = load_delivery_records_from_csv(ROOT / "data" / "historical_deliveries.csv")
    assert records and not warnings
    return ui._run_pipeline_bundle(
        tender, vendors, reqs, items, files, category, records,
        BidGuardSettings(), 0.10, list(overrides),
    )


@pytest.fixture(scope="module")
def sample():
    return _run_sample()


def test_sample_documents_are_read_and_hashed(sample):
    ingested, _ = sample
    assert len(ingested.parsed_documents) == 5
    for doc in ingested.parsed_documents:
        assert doc.document.sha256 == sha256_file(SAMPLE / doc.document.filename)
        assert any(p.text_content.strip() for p in doc.pages)


def test_sample_scanned_page_is_flagged(sample):
    assert any("crest" in w and "SCANNED_IMAGE_ONLY" in w for w in sample[0].quality_warnings)


def test_sample_winner_and_unsafe_bidder(sample):
    ranking = sample[1].mcda_ranking
    assert ranking.winner_vendor_id == "V-APEX"
    assert "V-CREST" in {b.vendor_id for b in ranking.excluded_bidders}


def test_sample_missing_delivery_score_is_not_hidden(sample):
    assert sample[1].mcda_ranking.comparison_reliable is False
    assert "delivery" in sample[1].mcda_ranking.ranked_bidders[0].missing_inputs


def test_sample_score_is_sum_of_parts(sample):
    for bidder in sample[1].mcda_ranking.ranked_bidders:
        parts = sum(c.normalized_score * c.weight for c in bidder.criteria.values())
        assert bidder.total_score == pytest.approx(parts)


def test_sample_cost_is_sum_of_parts(sample):
    for bid in sample[1].bid_leveling.results:
        assert bid.evaluated_cost_expected == pytest.approx(
            bid.base_bid_normalized + bid.known_scope_adjustments
            + bid.tax_freight_adjustments + bid.uncertain_risk_expected
        )
        assert bid.evaluated_cost_min <= bid.evaluated_cost_expected <= bid.evaluated_cost_max


def test_sample_lead_times_are_ordered(sample):
    for f in sample[1].lead_times.forecasts:
        assert 0 < f.p10_days <= f.p50_days <= f.p90_days


def test_sample_result_is_repeatable(sample):
    again = _run_sample()[1].mcda_ranking
    first = sample[1].mcda_ranking
    assert [(b.vendor_id, b.total_score) for b in again.ranked_bidders] == [
        (b.vendor_id, b.total_score) for b in first.ranked_bidders
    ]


def test_sample_evidence_never_crosses_bidders(sample):
    owner = {d.document.doc_version_id: d.document.vendor_id for d in sample[0].parsed_documents}
    assert sample[1].citations
    for c in sample[1].citations:
        assert c.vendor_id == owner[c.doc_version_id]


def test_sample_reports_export(sample):
    bundle = sample[1].audit_bundle
    assert json.loads(export_json(bundle))["mcda_ranking"]["winner_vendor_id"] == "V-APEX"
    assert "Apex" in export_markdown(bundle)
    assert "<html" in export_html(bundle)


def test_html_report_escapes_script(sample):
    bundle = sample[1].audit_bundle.model_copy(update={"tender_title": "<script>x</script>"})
    assert "<script>" not in export_html(bundle)


def test_human_override_readmits_bidder_and_is_recorded():
    _, result = _run_sample([HumanOverrideRecord(
        override_id="ov-1", vendor_id="V-CREST",
        previous_verdict=GateVerdict.FAIL_GATES, new_verdict=GateVerdict.CONDITIONAL,
        override_by="tester", reason="test",
    )])
    assert "V-CREST" in result.gate_summary.eligible_vendor_ids
    assert result.audit_bundle.human_overrides[0].override_by == "tester"
    crest = next(e for e in result.gate_summary.evaluations if e.vendor_id == "V-CREST")
    assert crest.automated_verdict == GateVerdict.FAIL_GATES


# --- Streamlit UI -----------------------------------------------------------

def _app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    return AppTest.from_file(str(ROOT / "src/bidguard/ui/app.py"), default_timeout=180).run()


def test_ui_loads_and_reruns_without_errors(monkeypatch):
    at = _app(monkeypatch)
    assert not at.exception and not at.error
    assert len(at.tabs) >= 5
    next(b for b in at.button if "Run" in b.label).click().run()
    assert not at.exception and not at.error
    assert any("Apex" in str(m.value) for m in at.markdown)


def test_ui_override_form_submits(monkeypatch):
    at = _app(monkeypatch)
    next(i for i in at.text_input if "Reviewer" in i.label).set_value("ui-tester")
    for area in at.text_area:
        area.set_value("Reason entered by an automated UI test")
    next(b for b in at.button if "Apply Override" in b.label).click().run()
    assert not at.exception
    assert any("ui-tester" in str(m.value) for m in at.markdown)


def test_ui_every_source_mode_opens(monkeypatch):
    at = _app(monkeypatch)
    radio = at.radio[0]
    for option in radio.options:
        at.radio[0].set_value(option).run()
        assert not at.exception, option


# --- Real MCP client ---------------------------------------------------------

EXPECTED_TOOLS = {
    "ingest_tender_package", "level_bids", "check_compliance",
    "score_vendor", "predict_lead_time", "evaluate_tender_package",
}


async def _exercise(client):
    async with client:
        assert {t.name for t in await client.list_tools()} == EXPECTED_TOOLS
        manifest = json.loads((SAMPLE / "manifest.json").read_text(encoding="utf-8"))
        by_vendor = {
            d["vendor_id"]: [str(SAMPLE / d["filename"])]
            for d in manifest["documents"] if d["vendor_id"]
        }
        res = await client.call_tool("evaluate_tender_package", {
            "tender": manifest["tender"], "vendors": manifest["vendors"],
            "requirements": manifest["requirements"], "scope_items": manifest["scope_items"],
            "files_by_vendor": by_vendor,
        })
        assert res.structured_content["mcda_ranking"]["winner_vendor_id"] == "V-APEX"
        lead = await client.call_tool("predict_lead_time", {
            "equipment_category": "11kv_switchgear",
            "historical_csv_path": str(ROOT / "data" / "historical_deliveries.csv"),
        })
        assert lead.structured_content["prediction_label"] == "CALIBRATED_HISTORICAL_MODEL"


def test_mcp_real_stdio_client():
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    transport = StdioTransport(sys.executable, ["-m", MODULE, "--transport", "stdio"], env=env)
    asyncio.run(_exercise(Client(transport)))


def test_mcp_real_http_client():
    from fastmcp import Client

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen(
        [sys.executable, "-m", MODULE, "--transport", "streamable-http", "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(120):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert proc.poll() is None, "server exited early"
                time.sleep(0.5)
        else:
            pytest.fail("server never opened its port")
        asyncio.run(_exercise(Client(f"http://127.0.0.1:{port}/mcp")))
    finally:
        proc.kill()
        proc.wait()
