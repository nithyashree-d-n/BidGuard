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


def _parse_mcp_http_payload(response: Any) -> dict[str, Any]:
    """Parse either application/json or text/event-stream SSE MCP HTTP response."""
    content_type = response.headers.get("content-type", "")
    if "text/event-stream" in content_type:
        for line in response.text.splitlines():
            if line.startswith("data:"):
                raw = line[len("data:") :].strip()
                if raw:
                    return json.loads(raw)
        raise AssertionError(f"No JSON-RPC data line found in SSE response: {response.text!r}")
    return response.json()


def test_streamable_http_transport_jsonrpc() -> None:
    import asyncio
    from contextlib import nullcontext
    import httpx

    app = create_streamable_http_app()

    async def _run_http_checks() -> None:
        lifespan_ctx = app.lifespan(app) if hasattr(app, "lifespan") else nullcontext()
        async with lifespan_ctx:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
                timeout=15.0,
            ) as client:
                health_resp = await client.get("/health")
                assert health_resp.status_code == 200
                health_body = health_resp.json()
                assert health_body["status"] == "ok"

                headers = {"Accept": "application/json, text/event-stream"}
                init_resp = await client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "bidguard-test", "version": "1.0"},
                        },
                    },
                    headers=headers,
                )
                assert init_resp.status_code == 200
                init_body = _parse_mcp_http_payload(init_resp)
                assert init_body["result"]["serverInfo"]["name"] == "bidguard-mcp"

                session_id = init_resp.headers.get("mcp-session-id")
                if session_id:
                    headers["mcp-session-id"] = session_id

                notif_resp = await client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "method": "notifications/initialized",
                        "params": {},
                    },
                    headers=headers,
                )
                assert notif_resp.status_code in (200, 202, 204)

                list_resp = await client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                    headers=headers,
                )
                assert list_resp.status_code == 200
                list_body = _parse_mcp_http_payload(list_resp)
                tools = list_body["result"]["tools"]
                assert tuple(t["name"] for t in tools) == TOOL_NAMES

                call_resp = await client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "predict_lead_time",
                            "arguments": {"equipment_category": "switchgear"},
                        },
                    },
                    headers=headers,
                )
                assert call_resp.status_code == 200
                call_body = _parse_mcp_http_payload(call_resp)
                assert call_body["result"]["isError"] is False
                payload = call_body["result"]["structuredContent"]
                assert payload["equipment_category"] == "switchgear"
                assert payload["prediction_label"] == PredictionSourceLabel.INDUSTRY_PRIOR_ESTIMATE.value
                assert payload["delivery_score"] is None

    asyncio.run(_run_http_checks())


def test_stdio_transport_subprocess() -> None:
    import threading

    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "bidguard-test", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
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
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    )
    # Keep stdin open until all 3 JSON-RPC responses arrive so FastMCP's anyio
    # stdio loop does not cancel in-flight tools/call on premature stdin EOF.
    proc = subprocess.Popen(
        [sys.executable, "-m", "bidguard.mcp_server.server", "--transport", "stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None
    lines: list[str] = []
    timed_out = False

    def _kill_on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        proc.kill()

    timer = threading.Timer(20.0, _kill_on_timeout)
    timer.start()
    try:
        for req in requests:
            proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()

        while len(lines) < 3:
            line = proc.stdout.readline()
            if not line:
                break
            stripped = line.strip()
            if stripped:
                lines.append(stripped)

        proc.stdin.close()
        proc.wait(timeout=15)
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()

    assert timed_out is False, "stdio MCP server subprocess timed out"
    assert proc.returncode == 0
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
