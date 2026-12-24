from decimal import Decimal
import os
from pathlib import Path
import subprocess
import uuid

import httpx
import pytest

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


def test_dashboard_html_offline_and_safe():
    r = httpx.get(f"{BASE_URL}/dashboard", timeout=10.0)
    assert r.status_code == 200
    html = r.text
    assert "text/html" in r.headers.get("content-type", "")
    assert "sessionStorage" in html
    assert "hits_exact" in html and "hits_semantic" in html
    assert "innerHTML" not in html
    html_no_svg_ns = html.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in html_no_svg_ns and "https://" not in html_no_svg_ns
    assert ADMIN_KEY not in html


def test_admin_metrics_overview_auth_and_empty_window():
    assert httpx.get(f"{BASE_URL}/api/admin/metrics/overview", timeout=5.0).status_code == 401
    assert httpx.get(f"{BASE_URL}/api/admin/metrics/overview", headers={"X-Admin-Key": "wrong"}, timeout=5.0).status_code == 401

    r_empty = httpx.get(
        f"{BASE_URL}/api/admin/metrics/overview",
        headers={"X-Admin-Key": ADMIN_KEY},
        params={"team_id": 999999999, "window_hours": 1},
        timeout=10.0,
    )
    assert r_empty.status_code == 200, r_empty.text
    data = r_empty.json()
    k = data["kpis"]
    assert k["total_requests"] == 0
    assert k["error_count"] == 0
    assert k["error_rate"] == 0.0
    assert k["p50_ms"] == 0.0
    assert k["p95_ms"] == 0.0
    assert Decimal(k["total_spend_inr"]) == Decimal("0")
    assert data["spend_by_team"] == []
    assert data["recent_traces"] == []


def test_metrics_overview_math_breakdowns_and_zero_pii():
    marker = f"secret_preview_{uuid.uuid4().hex[:8]}"
    team_id = int(
        _psql(
            "INSERT INTO teams (rpm, budget_inr, spent_inr, token_budget, tokens_used, is_eval, blocked_topics, routing_policy) "
            "VALUES (60, 10.00, 2.50, 1000, 300, true, '{}', 'default') RETURNING id;"
        ).splitlines()[0]
    )
    prompt_name = f"m8-{uuid.uuid4().hex[:6]}"
    t_prefix = f"step8-{uuid.uuid4().hex[:8]}"
    try:
        # 4 synthetic traces: latencies [100, 200, 300, 400], 1 error (422 output_blocked), 1 fallback, 1 cache HIT, 1 repair
        _psql(
            f"""
            INSERT INTO request_traces (
                trace_id, team_id, status_code, outcome, requested_model, policy_name,
                prompt_name, prompt_version, provider, model_id, cache_status,
                fallback_used, schema_repair_attempted, schema_repaired, is_stream,
                latency_ms, prompt_tokens, billable_output_tokens, cost_inr,
                prompt_preview, response_preview, created_at
            ) VALUES
                ('{t_prefix}-1', {team_id}, 200, 'ok', 'auto', 'cheapest', '{prompt_name}', 1, 'mock-a', 'mock-a-cheap', 'MISS', false, false, false, false, 100, 10, 20, 0.500000, '{marker} user1', '{marker} resp1', NOW()),
                ('{t_prefix}-2', {team_id}, 200, 'ok', 'auto', 'cheapest', '{prompt_name}', 1, 'mock-a', 'mock-a-cheap', 'HIT', false, false, false, false, 200, 10, 20, 0.000000, '{marker} user2', '{marker} resp2', NOW()),
                ('{t_prefix}-3', {team_id}, 200, 'ok', 'auto', 'fastest', '{prompt_name}', 2, 'mock-b', 'mock-b-fast', 'MISS', true, true, true, false, 300, 20, 40, 1.000000, '{marker} user3', '{marker} resp3', NOW()),
                ('{t_prefix}-4', {team_id}, 422, 'output_blocked', 'auto', 'fastest', '{prompt_name}', 2, 'mock-b', 'mock-b-fast', 'BYPASS', false, false, false, false, 400, 30, 50, 1.000000, '{marker} user4', '{marker} resp4', NOW());
            """
        )

        r = httpx.get(
            f"{BASE_URL}/api/admin/metrics/overview",
            headers={"X-Admin-Key": ADMIN_KEY},
            params={"team_id": team_id, "window_hours": 1},
            timeout=10.0,
        )
        assert r.status_code == 200, r.text
        raw_text = r.text
        # Zero prompt/response previews or marker leaked in overview API
        assert marker not in raw_text
        assert "prompt_preview" not in raw_text
        assert "response_preview" not in raw_text

        data = r.json()
        k = data["kpis"]
        assert k["total_requests"] == 4
        assert k["error_count"] == 1
        assert k["error_rate"] == 0.25
        # PERCENTILE_CONT linear interpolation for [100, 200, 300, 400]: p50=250.0, p95=385.0
        assert k["p50_ms"] == 250.0
        assert k["p95_ms"] == 385.0
        assert Decimal(k["total_spend_inr"]) == Decimal("2.500000")
        assert k["total_tokens"] == 200
        assert k["fallback_rate"] == 0.25
        assert k["schema_repair_rate"] == 0.25
        assert k["guardrail_block_count"] == 1
        # Cache eligible = 1 HIT + 2 MISS = 3; hit_rate = 1/3; overall = 1/4
        assert k["cache_hit_rate"] == round(1 / 3, 6)
        assert k["cache_overall_hit_rate"] == 0.25
        assert data["cache"]["hits_exact"] == 1
        assert data["cache"]["bypasses"] == 1

        assert len(data["spend_by_team"]) == 1
        t_row = data["spend_by_team"][0]
        assert t_row["budget_utilization"] == 0.25
        assert t_row["token_utilization"] == 0.3
        assert len(data["by_provider_model"]) == 2
        assert len(data["by_policy"]) == 2
        assert len(data["by_prompt"]) == 2
        assert len(data["recent_traces"]) == 4
    finally:
        _psql(f"DELETE FROM request_traces WHERE trace_id LIKE '{t_prefix}-%';")
        _psql(f"DELETE FROM teams WHERE id = {team_id};")


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") != "1", reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1")
def test_eval_metrics_overview_404_and_dashboard_works_when_hooks_disabled():
    assert httpx.get(f"{BASE_URL}/api/eval/metrics/overview", timeout=5.0).status_code == 404
    assert httpx.get(f"{BASE_URL}/dashboard", timeout=5.0).status_code == 200
    assert httpx.get(
        f"{BASE_URL}/api/admin/metrics/overview",
        headers={"X-Admin-Key": ADMIN_KEY},
        timeout=5.0,
    ).status_code == 200
