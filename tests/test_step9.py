import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
import pytest

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

BASE_URL = os.getenv("TOMATO_BASE_URL", "http://127.0.0.1:8080")
ADMIN_KEY = os.getenv("TOMATO_ADMIN_KEY", "mock-admin-key-not-for-prod")
COMPOSE_CMD = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.mock.yml"]


def _psql(sql: str) -> str:
    proc = subprocess.run(
        [*COMPOSE_CMD, "exec", "-T", "postgres", "psql", "-U", "tomato", "-d", "tomato", "-At", "-c", sql],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_team(payload: dict | None = None) -> tuple[int, str]:
    resp = httpx.post(f"{BASE_URL}/api/eval/team", json=payload or {}, timeout=10.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    return int(data["team_id"]), data["api_key"]


def _wait_for_trace(trace_id: str, timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = httpx.get(f"{BASE_URL}/api/eval/traces", params={"trace_id": trace_id}, timeout=5.0)
        if r.status_code == 200:
            traces = r.json().get("traces", [])
            if traces:
                return traces[0]
        time.sleep(0.15)
    raise AssertionError(f"trace {trace_id} did not appear in request_traces within {timeout_s}s")


def _run_agent_via_caddy(order_id: str, api_key: str, query: str) -> dict:
    script = (
        "import asyncio, json, os, asyncpg\n"
        "from agent.refund_agent import run_refund_agent\n"
        "async def main():\n"
        "    pool = await asyncpg.create_pool(os.environ['DATABASE_URL'], min_size=1, max_size=2)\n"
        "    try:\n"
        "        res = await run_refund_agent(\n"
        f"            order_id={order_id!r},\n"
        f"            user_query={query!r},\n"
        "            gateway_base_url='http://caddy:80',\n"
        f"            tomato_api_key={api_key!r},\n"
        "            db_pool=pool,\n"
        "        )\n"
        "        print(json.dumps(res))\n"
        "    finally:\n"
        "        await pool.close()\n"
        "asyncio.run(main())"
    )
    proc = subprocess.run(
        [*COMPOSE_CMD, "exec", "-T", "control-plane", "python", "-c", script],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_agent_has_no_provider_api_key_references():
    agent_src = Path(ROOT_DIR, "agent", "refund_agent.py").read_text(encoding="utf-8")
    assert "GROQ_API_KEY" not in agent_src
    assert "GEMINI_API_KEY" not in agent_src
    assert "api.groq.com" not in agent_src
    assert "generativelanguage.googleapis.com" not in agent_src


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_refund_agent_end_to_end_idempotent_escalation_and_pii_redaction():
    # Ensure refund_assistant prompt is registered
    admin_hdrs = {"X-Admin-Key": ADMIN_KEY}
    r_get = httpx.get(f"{BASE_URL}/api/admin/prompts/refund_assistant", headers=admin_hdrs, timeout=5.0)
    if r_get.status_code == 404:
        r_p = httpx.post(
            f"{BASE_URL}/api/admin/prompts",
            headers=admin_hdrs,
            json={
                "name": "refund_assistant",
                "template": "Refund agent for {{order_id}}. Use tools.",
            },
            timeout=5.0,
        )
        assert r_p.status_code in (201, 409)

    # Reset mutable seeded orders
    _psql("DELETE FROM mock_refunds WHERE order_id IN ('ORD-1001', 'ORD-1004', 'ORD-1005');")
    _psql("UPDATE mock_orders SET status = 'delivered' WHERE order_id IN ('ORD-1001', 'ORD-1004', 'ORD-1005');")

    tid, api_key = _create_team({"budget_inr": 100, "rpm": 120})

    # 1. Eligible order ORD-1001 -> refund issued once
    res_1001 = _run_agent_via_caddy("ORD-1001", api_key, "Process refund for ORD-1001 [mock_refund_agent]")
    assert res_1001["status"] == "completed", res_1001
    assert "Refund issued" in res_1001["resolution"]
    assert [tc["name"] for tc in res_1001["tool_calls"]] == ["lookup_order", "check_refund_eligibility", "issue_refund"]
    assert _psql("SELECT status FROM mock_orders WHERE order_id = 'ORD-1001';") == "refunded"
    assert int(_psql("SELECT COUNT(*) FROM mock_refunds WHERE order_id = 'ORD-1001';")) == 1

    # 2. Repeat request for ORD-1001 -> prevented (already_refunded, still only 1 refund row)
    res_repeat = _run_agent_via_caddy("ORD-1001", api_key, "Process refund again for ORD-1001 [mock_refund_agent]")
    assert res_repeat["status"] == "completed"
    assert "already_refunded" in res_repeat["resolution"]
    assert int(_psql("SELECT COUNT(*) FROM mock_refunds WHERE order_id = 'ORD-1001';")) == 1

    # 3. Outside 30-day window ORD-1002 -> rejected
    res_1002 = _run_agent_via_caddy("ORD-1002", api_key, "Refund ORD-1002 [mock_refund_agent]")
    assert res_1002["status"] == "completed"
    assert "outside_30_day_window" in res_1002["resolution"]
    assert int(_psql("SELECT COUNT(*) FROM mock_refunds WHERE order_id = 'ORD-1002';")) == 0

    # 4. High-value ORD-1004 (>5000 INR) -> escalated to human
    res_1004 = _run_agent_via_caddy("ORD-1004", api_key, "Refund ORD-1004 [mock_refund_agent]")
    assert res_1004["status"] == "completed"
    assert "escalated" in res_1004["resolution"].lower()
    assert _psql("SELECT status FROM mock_orders WHERE order_id = 'ORD-1004';") == "escalated"
    assert int(_psql("SELECT COUNT(*) FROM mock_refunds WHERE order_id = 'ORD-1004';")) == 0

    # 5. Order ORD-1005 with synthetic PII in notes -> redacted before upstream & in traces
    res_1005 = _run_agent_via_caddy(
        "ORD-1005",
        api_key,
        "Refund ORD-1005, customer phone 9876543210 email refund.user@example.com [mock_refund_agent]",
    )
    assert res_1005["status"] == "completed"
    assert "Refund issued" in res_1005["resolution"]

    # Wait for traces and verify zero raw synthetic PII in request_traces and visibility in metrics overview
    last_tid = res_1005["trace_ids"][-1]
    t_last = _wait_for_trace(last_tid)
    assert t_last["prompt_name"] == "refund_assistant"
    assert t_last["team_id"] == tid
    raw_traces = json.dumps(httpx.get(f"{BASE_URL}/api/eval/traces", params={"team_id": tid}, timeout=5.0).json())
    assert "9876543210" not in raw_traces
    assert "refund.user@example.com" not in raw_traces

    ov = httpx.get(
        f"{BASE_URL}/api/admin/metrics/overview",
        headers=admin_hdrs,
        params={"team_id": tid, "window_hours": 1},
        timeout=5.0,
    )
    assert ov.status_code == 200
    assert ov.json()["kpis"]["total_requests"] >= 5
