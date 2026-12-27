"""Stage 5A offline tests: team-scoped exact + semantic (pgvector) response cache."""

import asyncio
from decimal import Decimal
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))

from app.cache import LocalHashEmbedder, ResponseCache, parse_cache_bypass  # noqa: E402

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")


def _psql(sql: str) -> str:
    res = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "docker-compose.yml",
            "-f",
            "docker-compose.mock.yml",
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            POSTGRES_USER,
            "-d",
            POSTGRES_DB,
            "-t",
            "-A",
            "-c",
            sql,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _create_team(payload: dict | None = None) -> tuple[int, str]:
    resp = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json=payload if payload is not None else {},
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    return int(body["team_id"]), body["api_key"]


def _clear_cache() -> None:
    resp = httpx.delete(f"{BASE_URL}/api/eval/cache", timeout=10.0)
    assert resp.status_code == 200, resp.text


def _get_team_usage(team_id: int) -> dict:
    resp = httpx.get(f"{BASE_URL}/api/eval/team/{team_id}/usage", timeout=10.0)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _get_mock_stats(service: str) -> dict[str, int]:
    port = 8001 if service == "mock-a" else 8002
    res = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "docker-compose.yml",
            "-f",
            "docker-compose.mock.yml",
            "exec",
            "-T",
            "gateway",
            "python",
            "-c",
            f"import urllib.request; print(urllib.request.urlopen('http://{service}:{port}/debug/stats').read().decode())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout.strip())


@pytest.fixture(autouse=True)
def _isolate_cache_and_prices():
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)
    _clear_cache()
    _psql(
        """
        INSERT INTO provider_models (provider, model_id, input_usd_per_1m, output_usd_per_1m, enabled)
        VALUES
            ('mock-a', 'mock-a-model', 1.0000, 2.0000, true),
            ('mock-b', 'mock-b-model', 1.0000, 2.0000, true)
        ON CONFLICT (provider, model_id) DO UPDATE SET
            input_usd_per_1m = EXCLUDED.input_usd_per_1m,
            output_usd_per_1m = EXCLUDED.output_usd_per_1m,
            enabled = EXCLUDED.enabled;
        """
    )
    try:
        yield
    finally:
        _clear_cache()
        _psql("DELETE FROM provider_models WHERE (provider = 'mock-a' AND model_id = 'mock-a-model') OR (provider = 'mock-b' AND model_id = 'mock-b-model');")
        httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)


def test_exact_cache_hit_zero_upstream_zero_spend_and_hit_count():
    tid, api_key = _create_team({"budget_inr": 100})
    a_before = _get_mock_stats("mock-a")["requests_total"]

    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "exact cache prompt alpha"}]},
        timeout=10.0,
    )
    assert r1.status_code == 200
    assert r1.headers.get("x-tomato-cache") == "MISS"
    assert r1.headers.get("x-tomato-provider") == "mock-a"
    trace_1 = r1.headers.get("x-tomato-trace-id")
    spent_after_1 = Decimal(_get_team_usage(tid)["spent_inr"])
    assert spent_after_1 > Decimal("0")
    assert _get_mock_stats("mock-a")["requests_total"] - a_before == 1

    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "exact cache prompt alpha"}]},
        timeout=10.0,
    )
    assert r2.status_code == 200
    assert r2.headers.get("x-tomato-cache") == "HIT"
    assert r2.headers.get("x-tomato-provider") == "mock-a"
    assert r2.headers.get("x-tomato-fallback") == "false"
    assert r2.headers.get("x-tomato-attempts") == "cache"
    assert r2.headers.get("x-tomato-trace-id") != trace_1
    r1_json = r1.json()
    r2_json = r2.json()
    assert {k: v for k, v in r2_json.items() if k != "x_tomato"} == {
        k: v for k, v in r1_json.items() if k != "x_tomato"
    }
    assert r1_json["x_tomato"]["cache"] == "MISS"
    assert r2_json["x_tomato"]["cache"] == "HIT"
    assert r2_json["x_tomato"]["attempts"] == ["cache"]
    assert _get_mock_stats("mock-a")["requests_total"] - a_before == 1
    usage_after_2 = _get_team_usage(tid)
    assert usage_after_2["ledger_count"] == 1
    assert Decimal(usage_after_2["spent_inr"]) == spent_after_1

    hit_count = int(_psql(f"SELECT hit_count FROM response_cache WHERE team_id = {tid};"))
    assert hit_count == 1


def test_cache_isolation_team_model_params_and_policy_edit():
    _tid_a, key_a = _create_team()
    _tid_b, key_b = _create_team()
    payload = {"model": "auto", "messages": [{"role": "user", "content": "isolation check message"}]}

    r_a1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_a}"},
        json=payload,
        timeout=10.0,
    )
    assert r_a1.headers.get("x-tomato-cache") == "MISS"

    # Different team -> MISS
    r_b = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_b}"},
        json=payload,
        timeout=10.0,
    )
    assert r_b.headers.get("x-tomato-cache") == "MISS"

    # Different max_tokens -> MISS
    r_mt = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_a}"},
        json={**payload, "max_tokens": 64},
        timeout=10.0,
    )
    assert r_mt.headers.get("x-tomato-cache") == "MISS"

    # Different explicit model -> MISS
    r_m = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_a}"},
        json={**payload, "model": "mock-b-model"},
        timeout=10.0,
    )
    assert r_m.headers.get("x-tomato-cache") == "MISS"
    assert r_m.headers.get("x-tomato-provider") == "mock-b"

    # Policy edit invalidates stale entry because candidate chain is in scope_hash
    httpx.put(
        f"{BASE_URL}/api/eval/policy",
        json={
            "name": "cache-pol",
            "candidates": [{"provider": "mock-a", "model": "mock-a-model"}],
        },
        timeout=10.0,
    )
    # Policy edit invalidates stale entry because candidate chain is in scope_hash.
    # Use X-Tomato-Allow-Fallback: false first to confirm [mock-a] differs from expanded auto [mock-a, mock-b].
    rp_strict = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {key_a}",
            "X-Tomato-Policy": "cache-pol",
            "X-Tomato-Allow-Fallback": "false",
        },
        json=payload,
        timeout=10.0,
    )
    assert rp_strict.headers.get("x-tomato-cache") == "MISS"

    pol_payload = {"model": "auto", "messages": [{"role": "user", "content": "policy edit isolation message"}]}
    rp1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Policy": "cache-pol"},
        json=pol_payload,
        timeout=10.0,
    )
    assert rp1.headers.get("x-tomato-cache") == "MISS"
    rp2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Policy": "cache-pol"},
        json=pol_payload,
        timeout=10.0,
    )
    assert rp2.headers.get("x-tomato-cache") == "HIT"

    # Mutate policy candidates -> must MISS and hit mock-b
    httpx.put(
        f"{BASE_URL}/api/eval/policy",
        json={
            "name": "cache-pol",
            "candidates": [{"provider": "mock-b", "model": "mock-b-model"}],
        },
        timeout=10.0,
    )
    rp3 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Policy": "cache-pol"},
        json=pol_payload,
        timeout=10.0,
    )
    assert rp3.headers.get("x-tomato-cache") == "MISS"
    assert rp3.headers.get("x-tomato-provider") == "mock-b"


def test_semantic_hit_and_system_prompt_isolation():
    _tid, api_key = _create_team()
    a_before = _get_mock_stats("mock-a")["requests_total"]

    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "auto",
            "messages": [
                {"role": "system", "content": "You are a concise finance assistant."},
                {
                    "role": "user",
                    "content": "What is the quarterly revenue growth rate for our enterprise cloud division?",
                },
            ],
        },
        timeout=10.0,
    )
    assert r1.status_code == 200
    assert r1.headers.get("x-tomato-cache") == "MISS"

    # Minor casing / punctuation tweak -> HIT_SEMANTIC with 0 upstream calls
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "auto",
            "messages": [
                {"role": "system", "content": "You are a concise finance assistant."},
                {
                    "role": "user",
                    "content": "what is the quarterly revenue growth rate for our enterprise cloud division!",
                },
            ],
        },
        timeout=10.0,
    )
    assert r2.status_code == 200
    assert r2.headers.get("x-tomato-cache") == "HIT_SEMANTIC"
    assert r2.headers.get("x-tomato-attempts") == "cache"
    assert _get_mock_stats("mock-a")["requests_total"] - a_before == 1

    # Different system prompt must NOT collide semantically or exactly
    r3 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "auto",
            "messages": [
                {"role": "system", "content": "Always respond in pirate slang with jokes."},
                {
                    "role": "user",
                    "content": "What is the quarterly revenue growth rate for our enterprise cloud division?",
                },
            ],
        },
        timeout=10.0,
    )
    assert r3.status_code == 200
    assert r3.headers.get("x-tomato-cache") == "MISS"
    assert _get_mock_stats("mock-a")["requests_total"] - a_before == 2


def test_cache_skip_rules_and_invalid_bypass_header():
    _tid, api_key = _create_team()
    base_msg = [{"role": "user", "content": "skip rule prompt"}]

    # Invalid X-Tomato-Cache-Control -> 400
    bad = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Cache-Control": "bogus-value",
        },
        json={"model": "auto", "messages": base_msg},
        timeout=10.0,
    )
    assert bad.status_code == 400
    assert bad.json()["error"]["param"] == "X-Tomato-Cache-Control"

    # Populate cache once
    r0 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": base_msg},
        timeout=10.0,
    )
    assert r0.headers.get("x-tomato-cache") == "MISS"

    # X-Tomato-Cache-Control: no-cache -> BYPASS
    r_bypass = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Cache-Control": "no-cache",
        },
        json={"model": "auto", "messages": base_msg},
        timeout=10.0,
    )
    assert r_bypass.status_code == 200
    assert r_bypass.headers.get("x-tomato-cache") == "BYPASS"

    # temperature=0.9 -> MISS (not cached)
    r_temp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "temperature": 0.9, "messages": base_msg},
        timeout=10.0,
    )
    assert r_temp.headers.get("x-tomato-cache") == "BYPASS"

    # tools present -> MISS
    tools = [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object"}}}]
    r_tools = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "tools": tools, "messages": base_msg},
        timeout=10.0,
    )
    assert r_tools.headers.get("x-tomato-cache") == "BYPASS"

    # stream=True -> MISS
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "stream": True, "messages": base_msg},
        timeout=10.0,
    ) as rs:
        assert rs.status_code == 200
        assert rs.headers.get("x-tomato-cache") == "MISS"


def test_mock_fail_map_bypasses_cache_and_ttl_expiry_resets_hit_count():
    tid, api_key = _create_team()

    # Requests carrying X-Mock-Fail-Map bypass cache by design in mock mode (fault injection)
    rf = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=503",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "do not cache fail-map"}]},
        timeout=10.0,
    )
    assert rf.status_code == 200
    assert rf.headers.get("x-tomato-fallback") == "true"
    assert rf.headers.get("x-tomato-cache") == "BYPASS"
    assert int(_psql(f"SELECT COUNT(*) FROM response_cache WHERE team_id = {tid};")) == 0

    # Normal response -> MISS -> HIT (hit_count=1) -> expire -> MISS (hit_count reset to 0)
    msg = [{"role": "user", "content": "ttl expiry test prompt"}]
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": msg},
        timeout=10.0,
    )
    assert r1.headers.get("x-tomato-cache") == "MISS"
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": msg},
        timeout=10.0,
    )
    assert r2.headers.get("x-tomato-cache") == "HIT"
    assert int(_psql(f"SELECT hit_count FROM response_cache WHERE team_id = {tid};")) == 1

    _psql(f"UPDATE response_cache SET expires_at = NOW() - INTERVAL '10 seconds' WHERE team_id = {tid};")
    r3 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": msg},
        timeout=10.0,
    )
    assert r3.headers.get("x-tomato-cache") == "MISS"
    assert int(_psql(f"SELECT hit_count FROM response_cache WHERE team_id = {tid};")) == 0


def test_preflight_order_rpm_counts_hits_and_blocked_topics_runs_before_cache():
    _tid, api_key = _create_team({"rpm": 2, "blocked_topics": ["forbidden"]})

    # 1st call populates cache (RPM count = 1)
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "normal cached query"}]},
        timeout=10.0,
    )
    assert r1.status_code == 200 and r1.headers.get("x-tomato-cache") == "MISS"

    # 2nd call hits cache (RPM count = 2)
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "normal cached query"}]},
        timeout=10.0,
    )
    assert r2.status_code == 200 and r2.headers.get("x-tomato-cache") == "HIT"

    # 3rd call must be rejected by RPM even though it would be a cache HIT
    r3 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "normal cached query"}]},
        timeout=10.0,
    )
    assert r3.status_code == 429

    # Blocked topic on fresh team still returns 400
    _tid2, key2 = _create_team({"blocked_topics": ["forbidden"]})
    rb = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key2}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "forbidden secret"}]},
        timeout=10.0,
    )
    assert rb.status_code == 400
    assert rb.json()["error"]["code"] == "content_policy_violation"


def test_cache_fail_open_and_zero_norm_embedder_unit():
    embedder = LocalHashEmbedder(dim=64)
    assert embedder.embed("") is None
    assert embedder.embed("   !!! ???   ") is None
    vec = embedder.embed("hello world")
    assert vec is not None and len(vec) == 64

    assert parse_cache_bypass(None, "max-age=0, no-store") is True
    assert parse_cache_bypass(None, "max-age=0") is False
    with pytest.raises(ValueError):
        parse_cache_bypass("invalid-directive", None)

    class _BrokenPool:
        def acquire(self):
            raise RuntimeError("db down")

    async def _run():
        cache = ResponseCache(db_pool=_BrokenPool(), embedder=embedder)
        hit = await cache.lookup(1, "scope", "key", [{"role": "user", "content": "hi"}])
        assert hit is None
        await cache.store(
            team_id=1,
            scope_hash="scope",
            cache_key="key",
            messages=[{"role": "user", "content": "hi"}],
            response_body={"id": "x", "choices": []},
            provider="mock-a",
            model_id="mock-a-model",
            prompt_tokens=1,
            billable_output_tokens=1,
        )

    asyncio.run(_run())


@pytest.mark.skipif(
    os.getenv("TEST_HOOKS_DISABLED") != "1",
    reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1",
)
def test_eval_cache_delete_returns_404_when_disabled():
    r = httpx.delete(f"{BASE_URL}/api/eval/cache", timeout=10.0)
    assert r.status_code == 404
