"""Step 3 tests: M2 built-in routing policies (cheapest, fastest, best_quality) + M7 trace policy_name."""

from decimal import Decimal
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx
import pytest
from redis.exceptions import RedisError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))
sys.modules.setdefault("asyncpg", SimpleNamespace(Pool=object))

from app.resilience import LatencyTracker  # noqa: E402
from app.routing import StrategyModelRow, normalize_policy_name, rank_strategy_candidates  # noqa: E402
from shared.providers import ProviderConfig  # noqa: E402
from trace_worker.app.main import parse_trace_event  # noqa: E402

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")


def _compose(*args: str) -> str:
    res = subprocess.run(
        ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.mock.yml", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _psql(sql: str) -> str:
    return _compose("exec", "-T", "postgres", "psql", "-U", POSTGRES_USER, "-d", POSTGRES_DB, "-t", "-A", "-c", sql)


def _create_team(payload: dict | None = None) -> tuple[int, str]:
    resp = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json=payload if payload is not None else {},
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    return int(body["team_id"]), body["api_key"]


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


@pytest.fixture(autouse=True)
def _reset_cb_and_ewma():
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)
    try:
        yield
    finally:
        httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)


def test_alias_normalization_and_strategy_ranking_capability_unit():
    assert normalize_policy_name("best quality") == "best_quality"
    assert normalize_policy_name("  Best-Quality  ") == "best_quality"
    assert normalize_policy_name("CHEAPEST") == "cheapest"
    assert normalize_policy_name("fastest") == "fastest"
    assert normalize_policy_name("  my-custom-policy ") == "my-custom-policy"
    assert normalize_policy_name("   ") is None

    providers = [
        ProviderConfig(name="mock-a", url="http://mock-a:8001/v1", default_model="mock-a-model"),
        ProviderConfig(name="mock-b", url="http://mock-b:8002/v1", default_model="mock-b-model"),
    ]
    rows = [
        StrategyModelRow("mock-a", "no-tools-cheap", True, False, True, Decimal("0.01"), Decimal("0.01"), True, 10, 500),
        StrategyModelRow("mock-a", "mock-a-cheap", True, True, True, Decimal("0.10"), Decimal("0.20"), True, 40, 800),
        StrategyModelRow("mock-b", "mock-b-fast", False, True, True, Decimal("0.50"), Decimal("1.00"), True, 60, 120),
        StrategyModelRow("mock-a", "mock-a-pro", True, True, False, Decimal("2.00"), Decimal("4.00"), True, 95, 600),
    ]

    # Tool-calling request skips no-tools-cheap; streaming skips mock-b-fast
    tool_cheapest = rank_strategy_candidates(
        strategy="cheapest", model_rows=rows, providers=providers, needs_tools=True, is_stream=True
    )
    assert [(c.provider.name, c.model) for c in tool_cheapest] == [
        ("mock-a", "mock-a-cheap"),
        ("mock-a", "mock-a-pro"),
    ]

    # Zero matching capabilities -> empty list
    impossible = rank_strategy_candidates(
        strategy="best_quality",
        model_rows=[StrategyModelRow("mock-a", "stream-only", True, False, False, Decimal("1"), Decimal("1"), True, 99, 100)],
        providers=providers,
        needs_tools=True,
    )
    assert impossible == []


def test_latency_tracker_redis_fail_open_unit():
    class _BrokenRedis:
        async def eval(self, *_args, **_kwargs):
            raise RedisError("redis down")

        def pipeline(self, **_kwargs):
            class _Pipe:
                def hmget(self, *_a):
                    return self

                async def execute(self):
                    raise RedisError("redis down")

            return _Pipe()

    async def _run():
        tracker = LatencyTracker(_BrokenRedis(), alpha=0.3, min_samples=3, ttl_seconds=60)
        await tracker.record("mock-a", "mock-a-cheap", 150)  # must not raise
        stats = await tracker.get_all([("mock-a", "mock-a-cheap")])
        assert stats == {}

    anyio.run(_run)


def test_parse_trace_event_backward_compatible_policy_name_unit():
    old_event = {
        "payload": json.dumps(
            {
                "trace_id": "t-old-1",
                "team_id": 1,
                "status_code": 200,
                "outcome": "ok",
            }
        )
    }
    parsed_old = parse_trace_event(old_event)
    assert parsed_old["policy_name"] is None

    new_event = {
        "payload": json.dumps(
            {
                "trace_id": "t-new-1",
                "team_id": 1,
                "status_code": 200,
                "outcome": "ok",
                "policy_name": "best_quality",
            }
        )
    }
    parsed_new = parse_trace_event(new_event)
    assert parsed_new["policy_name"] == "best_quality"


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_builtin_policies_three_way_auto_routing_aliases_chaos_and_cache_isolation():
    # Built-in rows seeded in Postgres alongside default
    seeded = _psql("SELECT name, strategy FROM routing_policies WHERE name IN ('default','cheapest','fastest','best_quality') ORDER BY name;")
    assert set(seeded.splitlines()) == {
        "best_quality|best_quality",
        "cheapest|cheapest",
        "default|manual",
        "fastest|fastest",
    }

    # Team using "best quality" alias normalizes to "best_quality"
    tid_q, key_q = _create_team({"routing_policy": "best quality", "budget_inr": 100})
    tid_c, key_c = _create_team({"routing_policy": "cheapest", "budget_inr": 100})
    tid_f, key_f = _create_team({"routing_policy": "fastest", "budget_inr": 100})

    prompt = {"model": "auto", "messages": [{"role": "user", "content": "three way routing check"}]}

    r_cheap = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key_c}"}, json=prompt, timeout=10.0)
    r_fast = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key_f}"}, json=prompt, timeout=10.0)
    r_qual = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key_q}"}, json=prompt, timeout=10.0)

    assert r_cheap.status_code == 200 and r_cheap.json()["model"] == "mock-a-cheap"
    assert r_cheap.headers.get("x-tomato-provider") == "mock-a"

    assert r_fast.status_code == 200 and r_fast.json()["model"] == "mock-b-fast"
    assert r_fast.headers.get("x-tomato-provider") == "mock-b"

    assert r_qual.status_code == 200 and r_qual.json()["model"] == "mock-a-pro"
    assert r_qual.headers.get("x-tomato-provider") == "mock-a"

    # Cache isolation across policies on the SAME team ("model": "auto") via X-Tomato-Policy
    r_q_again = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_q}", "X-Tomato-Policy": "best-quality"},
        json=prompt,
        timeout=10.0,
    )
    assert r_q_again.status_code == 200
    assert r_q_again.headers.get("x-tomato-cache") == "HIT"
    assert r_q_again.json()["model"] == "mock-a-pro"

    r_override_cheap = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_q}", "X-Tomato-Policy": "cheapest"},
        json=prompt,
        timeout=10.0,
    )
    assert r_override_cheap.status_code == 200
    assert r_override_cheap.headers.get("x-tomato-cache") == "MISS"
    assert r_override_cheap.json()["model"] == "mock-a-cheap"

    # Chaos failing mock-a on cheapest must fall back to next-best on mock-b (mock-b-fast)
    r_chaos = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_c}", "X-Tomato-Chaos": "fail-provider=mock-a"},
        json=prompt,
        timeout=10.0,
    )
    assert r_chaos.status_code == 200, r_chaos.text
    assert r_chaos.headers.get("x-tomato-provider") == "mock-b"
    assert r_chaos.headers.get("x-tomato-fallback") == "true"
    assert r_chaos.json()["model"] == "mock-b-fast"

    # Traces record canonical policy_name for completion, cache hit, and preflight rejection
    t_qual = _wait_for_trace(r_qual.headers["x-tomato-trace-id"])
    t_hit = _wait_for_trace(r_q_again.headers["x-tomato-trace-id"])
    t_ovr = _wait_for_trace(r_override_cheap.headers["x-tomato-trace-id"])
    assert t_qual["policy_name"] == "best_quality"
    assert t_hit["policy_name"] == "best_quality"
    assert t_ovr["policy_name"] == "cheapest"


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_fastest_ewma_adaptation_and_capability_error():
    _tid, api_key = _create_team({"routing_policy": "fastest", "budget_inr": 100, "rpm": 60})

    # Cold start (< FASTEST_MIN_SAMPLES=3): picks mock-b-fast (latency_prior_ms=120)
    # Feed 3 slow responses (800ms) on mock-b-fast so EWMA exceeds mock-a-pro's 600ms prior
    for idx in range(3):
        r = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Mock-Delay-Ms": "800",
                "X-Tomato-Cache-Control": "no-cache",
            },
            json={"model": "auto", "messages": [{"role": "user", "content": f"slow sample {idx}"}]},
            timeout=10.0,
        )
        assert r.status_code == 200 and r.json()["model"] == "mock-b-fast"

    # Next request on fastest should now flip to mock-a-pro (prior 600ms < mock-b-fast EWMA ~800ms)
    flipped = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Cache-Control": "no-cache"},
        json={"model": "auto", "messages": [{"role": "user", "content": "after ewma"}]},
        timeout=10.0,
    )
    assert flipped.status_code == 200
    assert flipped.headers.get("x-tomato-provider") == "mock-a"
    assert flipped.json()["model"] == "mock-a-pro"

    # PUT /api/eval/policy accepts strategy policies with empty candidates
    p_resp = httpx.put(
        f"{BASE_URL}/api/eval/policy",
        json={"name": "custom_cheapest_eval", "strategy": "cheapest", "candidates": []},
        timeout=10.0,
    )
    assert p_resp.status_code == 200 and p_resp.json()["strategy"] == "cheapest"

    # Preflight rejection (429 RPM) still emits X-Tomato-Policy and trace.policy_name
    _tid_rpm, rpm_key = _create_team({"routing_policy": "best quality", "rpm": 1, "budget_inr": 100})
    r_ok = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {rpm_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "rpm 1 ok"}]},
        timeout=10.0,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["model"] == "mock-a-pro"
    r_429 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {rpm_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "rpm 2 blocked"}]},
        timeout=10.0,
    )
    assert r_429.status_code == 429
    t_429 = _wait_for_trace(r_429.headers["x-tomato-trace-id"])
    assert t_429["policy_name"] == "best_quality"
    assert t_429["status_code"] == 429
