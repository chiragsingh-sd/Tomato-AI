import asyncio
import json
import os
import subprocess
import uuid

import httpx
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamablehttp_client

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


def test_mcp_http_requires_token():
    r_no_tok = httpx.post(f"{BASE_URL}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=5.0)
    assert r_no_tok.status_code == 401
    r_bad_tok = httpx.post(
        f"{BASE_URL}/mcp",
        headers={"Authorization": "Bearer wrong-token"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        timeout=5.0,
    )
    assert r_bad_tok.status_code == 401


def test_mcp_official_sdk_all_six_readonly_tools():
    # Seed yesterday's spend + a sanitized trace so top_spending_team_yesterday & explain_trace return real rows
    tid = int(
        _psql(
            "INSERT INTO teams (rpm, budget_inr, spent_inr, is_eval, blocked_topics, routing_policy) "
            "VALUES (60, 100.00, 12.34, true, '{}', 'default') RETURNING id;"
        ).splitlines()[0]
    )
    trace_id = f"mcp-trace-{uuid.uuid4().hex[:8]}"
    seeded_phone = "9" + "87654" + "3210"
    seeded_email = "mcp.preview" + "@example.com"
    try:
        _psql(
            f"""
            INSERT INTO request_traces (
                trace_id, team_id, status_code, outcome, requested_model, policy_name,
                provider, model_id, cache_status, fallback_used, attempts, is_stream,
                latency_ms, prompt_tokens, billable_output_tokens, cost_inr,
                prompt_preview, response_preview, redacted_counts, created_at
            ) VALUES (
                '{trace_id}', {tid}, 200, 'ok', 'auto', 'cheapest',
                'mock-a', 'mock-a-cheap', 'MISS', false, 'mock-a:200', false,
                42, 10, 20, 99.500000,
                'Call {seeded_phone} please', 'Emailed {seeded_email} ok', '{{"phone": 1, "email": 1}}'::jsonb,
                NOW() - INTERVAL '1 day'
            );
            """
        )

        async def _run():
            async with streamablehttp_client(
                f"{BASE_URL}/mcp",
                headers={"Authorization": f"Bearer {ADMIN_KEY}"},
            ) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_res = await session.list_tools()
                    names = {t.name for t in tools_res.tools}
                    assert names == {
                        "top_spending_team_yesterday",
                        "team_spend",
                        "provider_health",
                        "cache_stats",
                        "slowest_routes",
                        "explain_trace",
                    }

                    top = await session.call_tool("top_spending_team_yesterday", {})
                    top_data = json.loads(top.content[0].text)
                    assert top_data["top_team"]["team_id"] == tid

                    ts = await session.call_tool("team_spend", {"team_id": tid, "window_hours": 48})
                    ts_data = json.loads(ts.content[0].text)
                    assert ts_data["team_id"] == tid

                    ph = await session.call_tool("provider_health", {})
                    ph_data = json.loads(ph.content[0].text)
                    assert "mock-a" in ph_data["providers"]

                    cs = await session.call_tool("cache_stats", {"window_hours": 24})
                    cs_data = json.loads(cs.content[0].text)
                    assert "hit_rate" in cs_data

                    sr = await session.call_tool("slowest_routes", {"window_hours": 48, "limit": 5})
                    sr_data = json.loads(sr.content[0].text)
                    assert "slowest_provider_models" in sr_data

                    ex = await session.call_tool("explain_trace", {"trace_id": trace_id})
                    ex_text = ex.content[0].text
                    assert seeded_phone not in ex_text
                    assert seeded_email not in ex_text
                    ex_data = json.loads(ex_text)
                    assert "[REDACTED_PHONE]" in ex_data["trace"]["prompt_preview"]
                    assert "[REDACTED_EMAIL]" in ex_data["trace"]["response_preview"]
                    assert ex_data["trace"]["trace_id"] == trace_id
                    assert "provider=mock-a/mock-a-cheap" in ex_data["explanation"]

        asyncio.run(_run())
    finally:
        _psql(f"DELETE FROM request_traces WHERE trace_id = '{trace_id}';")
        _psql(f"DELETE FROM teams WHERE id = {tid};")
