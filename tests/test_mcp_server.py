"""End-to-end tests for BidGuard MCP Server (`src/bidguard/mcp_server/server.py`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from bidguard.agents.lead_time_oracle import PredictionSourceLabel

from bidguard.mcp_server.server import (
    TOOL_NAMES,
    call_tool,
    create_streamable_http_app,
    get_tool_registry,
)


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _build_fixture_payload(tmp_path: Path) -> dict[str, object]:
    spec = _write_text(
        tmp_path / "spec.txt",
        "Tender Spec: 11kV Switchgear per IEC 62271-200 at 31.5 kA, IP4X enclosure.\n",
    )
    alpha_bid = _write_text(
        tmp_path / "alpha_bid.txt",
        "Alpha Power Systems Proposal\n"
        "REQ-IEC: Fully compliant with IEC 62271-200 type test at 31.5 kA.\n"
        "11kV VCB Switchgear Panels: Included.\n"
        "Site Testing and Commissioning: Included.\n",
    )
    beta_bid = _write_text(
        tmp_path / "beta_bid.txt",
        "Beta Electricals Proposal\n"
        "REQ-IEC: Exception taken; we do NOT comply with IEC 62271-200 type test.\n"
        "11kV VCB Switchgear Panels: Included.\n"
        "Site Testing and Commissioning: Excluded.\n",
    )

    tender = {
        "tender_id": "T-MCP-001",
        "title": "11kV Switchgear MCP Test",
        "currency": "INR",
        "target_delivery_date": "2026-09-01",
        "tax_config": {"tax_rate_pct": 18.0},
        "rate_card": {"freight_per_km_ton": 12.0, "commissioning_day_rate_inr": 25000.0},
    }
    vendors = [
        {
            "vendor_id": "V-ALPHA",
            "tender_id": "T-MCP-001",
            "name": "Alpha Power Systems",
            "gstin": "27AABCA1234F1Z5",
            "base_bid_amount": 1_000_000.0,
            "currency": "INR",
        },
        {
            "vendor_id": "V-BETA",
            "tender_id": "T-MCP-001",
            "name": "Beta Electricals",
            "gstin": "27AABCB9876F1Z2",
            "base_bid_amount": 850_000.0,
            "currency": "INR",
        },
    ]
    requirements = [
        {
            "requirement_id": "REQ-1",
            "tender_id": "T-MCP-001",
            "code": "REQ-IEC",
            "title": "IEC 62271 Type Test Compliance",
            "description": "Switchgear shall be type tested per IEC 62271-200 at 31.5 kA.",
            "category_tier": "CRITICAL_SAFETY_STATUTORY",
            "is_hard_gate": True,
        }
    ]
    scope_items = [
        {
            "scope_item_id": "SC-1",
            "tender_id": "T-MCP-001",
            "code": "SC-PANEL",
            "description": "11kV VCB Switchgear Panels",
            "unit": "LOT",
            "estimated_qty": 1.0,
            "default_rate": 1_000_000.0,
        },
        {
            "scope_item_id": "SC-2",
            "tender_id": "T-MCP-001",
            "code": "SC-COMM",
            "description": "Site Testing and Commissioning",
            "unit": "LOT",
            "estimated_qty": 1.0,
            "default_rate": 120_000.0,
        },
    ]
    files = [
        {"path": str(spec), "doc_role": "tender_spec"},
        {"path": str(alpha_bid), "doc_role": "vendor_bid", "vendor_id": "V-ALPHA"},
        {"path": str(beta_bid), "doc_role": "vendor_bid", "vendor_id": "V-BETA"},
    ]
    return {
        "tender": tender,
        "vendors": vendors,
        "requirements": requirements,
        "scope_items": scope_items,
        "files": files,
        "db_path": str(tmp_path / "mcp_test.db"),
    }


def test_tool_registry_has_all_six_tools() -> None:
    expected = (
        "ingest_tender_package",
        "level_bids",
        "check_compliance",
        "score_vendor",
        "predict_lead_time",
        "evaluate_tender_package",
    )
    assert TOOL_NAMES == expected
    registry = get_tool_registry()
    assert tuple(registry.keys()) == expected


def test_all_six_mcp_tools_end_to_end(tmp_path: Path) -> None:
    fx = _build_fixture_payload(tmp_path)

    # 1. ingest_tender_package
    ingested = call_tool("ingest_tender_package", fx)
    assert ingested["status"] == "ok"
    assert len(ingested["documents"]) == 3
    assert "citations" in ingested

    # 2. level_bids
    leveled = call_tool(
        "level_bids",
        {
            "tender": fx["tender"],
            "vendors": fx["vendors"],
            "scope_items": fx["scope_items"],
            "files": fx["files"],
            "db_path": fx["db_path"],
        },
    )
    assert leveled["bidders_evaluated"] == 2
    assert len(leveled["results"]) == 2
    assert len(leveled["citations"]) > 0

    # 3. check_compliance
    compliance = call_tool(
        "check_compliance",
        {
            "tender": fx["tender"],
            "vendors": fx["vendors"],
            "requirements": fx["requirements"],
            "files": fx["files"],
            "db_path": fx["db_path"],
        },
    )
    assert compliance["bidders_evaluated"] == 2
    assert len(compliance["vendor_matrices"]) == 2
    assert len(compliance["citations"]) > 0

    # 4. score_vendor (preserves NOT_VERIFIED & limitations without inventing external facts)
    scored = call_tool(
        "score_vendor",
        {
            "tender": fx["tender"],
            "vendors": fx["vendors"],
            "files": fx["files"],
            "db_path": fx["db_path"],
        },
    )
    assert scored["bidders_assessed"] == 2
    assert len(scored["profiles"]) == 2
    assert len(scored["limitations"]) > 0
    assert "citations" in scored

    # 5. predict_lead_time (preserves industry_prior_estimate & delivery_score=None without scoring_rule)
    forecast = call_tool(
        "predict_lead_time",
        {
            "equipment_category": "switchgear",
            "tender": fx["tender"],
            "vendors": fx["vendors"],
        },
    )
    assert len(forecast["forecasts"]) == 2
    for item in forecast["forecasts"]:
        assert item["prediction_label"] == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE.value
        assert item["delivery_score"] is None
    assert "citations" in forecast

    # 6. evaluate_tender_package (gate-failing bidder Beta excluded from ranked_bidders)
    evaluated = call_tool("evaluate_tender_package", fx)
    assert evaluated["tender_id"] == "T-MCP-001"
    ranking = evaluated["mcda_ranking"]
    ranked_ids = [b["vendor_id"] for b in ranking["ranked_bidders"]]
    excluded_ids = [b["vendor_id"] for b in ranking["excluded_bidders"]]
    assert "V-ALPHA" in ranked_ids
    assert "V-BETA" not in ranked_ids
    assert "V-BETA" in excluded_ids
    assert len(evaluated["citations"]) > 0
    assert len(evaluated["limitations"]) > 0


def _call_asgi_sync(
    app: Any,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    sent: list[dict[str, Any]] = []
    done = False

    async def receive() -> dict[str, Any]:
        nonlocal done
        if not done:
            done = True
            return {"type": "http.request", "body": payload, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "scheme": "http",
        "server": ("testserver", 80),
    }
    coro = app(scope, receive, send)
    try:
        while True:
            coro.send(None)
    except StopIteration:
        pass
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    raw = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(raw.decode("utf-8"))


def test_streamable_http_transport_jsonrpc() -> None:
    app = create_streamable_http_app()

    health_status, health_body = _call_asgi_sync(app, "GET", "/health")
    assert health_status == 200
    assert health_body["status"] == "ok"

    init_status, init_body = _call_asgi_sync(
        app,
        "POST",
        "/mcp",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        },
    )
    assert init_status == 200
    assert init_body["result"]["serverInfo"]["name"] == "bidguard-mcp"

    list_status, list_body = _call_asgi_sync(
        app,
        "POST",
        "/mcp",
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert list_status == 200
    tools = list_body["result"]["tools"]
    assert tuple(t["name"] for t in tools) == TOOL_NAMES

    call_status, call_body = _call_asgi_sync(
        app,
        "POST",
        "/mcp",
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "predict_lead_time",
                "arguments": {"equipment_category": "switchgear"},
            },
        },
    )
    assert call_status == 200
    assert call_body["result"]["isError"] is False
    payload = call_body["result"]["structuredContent"]
    assert payload["equipment_category"] == "switchgear"
    assert payload["prediction_label"] == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE.value
    assert payload["delivery_score"] is None


def test_stdio_transport_subprocess() -> None:
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "predict_lead_time",
                "arguments": {"equipment_category": "transformer"},
            },
        },
    ]
    stdin_data = "\n".join(json.dumps(req) for req in requests) + "\n"
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    )
    proc = subprocess.run(
        [sys.executable, "-m", "bidguard.mcp_server.server", "--transport", "stdio"],
        input=stdin_data,
        text=True,
        capture_output=True,
        env=env,
        timeout=20,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 3
    responses = [json.loads(line) for line in lines]
    assert responses[0]["id"] == 1
    assert responses[1]["id"] == 2
    assert len(responses[1]["result"]["tools"]) == 6
    assert responses[2]["id"] == 3
    assert responses[2]["result"]["structuredContent"]["equipment_category"] == "transformer"
    assert (
        responses[2]["result"]["structuredContent"]["prediction_label"]
        == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE.value
    )
