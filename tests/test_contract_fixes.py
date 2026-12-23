"""Contract-fix tests against the official brief:
- X-Tomato-Chaos: fail-provider=<name> (falls back, skips cache, never trips shared CB, works with real providers)
- Budget exhaustion returns HTTP 429 with code=budget_exceeded and x-should-retry: false
- Both eval hooks match exact brief contract
"""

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

from app.routing import parse_chaos_fail_providers  # noqa: E402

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


def _get_mock_stats(service: str) -> dict[str, int]:
    port = 8001 if service == "mock-a" else 8002
    out = _compose(
        "exec",
        "-T",
        "gateway",
        "python",
        "-c",
        f"import urllib.request; print(urllib.request.urlopen('http://{service}:{port}/debug/stats').read().decode())",
    )
    return json.loads(out)


@pytest.fixture(autouse=True)
def _reset_cb():
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)
    try:
        yield
    finally:
        httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)


def test_parse_chaos_header_unit_not_gated_by_mock_headers():
    assert parse_chaos_fail_providers(None) == frozenset()
    assert parse_chaos_fail_providers("") == frozenset()
    assert parse_chaos_fail_providers("fail-provider=groq") == frozenset({"groq"})
    assert parse_chaos_fail_providers("fail-provider=groq, fail-provider=gemini") == frozenset({"groq", "gemini"})
    with pytest.raises(ValueError):
        parse_chaos_fail_providers("invalid-directive")
    with pytest.raises(ValueError):
        parse_chaos_fail_providers("fail-provider=")
    with pytest.raises(ValueError):
        parse_chaos_fail_providers("latency-ms=500")


def test_eval_hooks_match_brief_contract():
    prov_resp = httpx.get(f"{BASE_URL}/api/eval/providers", timeout=10.0)
    assert prov_resp.status_code == 200
    prov_body = prov_resp.json()
    assert isinstance(prov_body.get("providers"), list)
    assert set(prov_body["providers"]) == {"mock-a", "mock-b"}

    # POST /api/eval/team accepts optional {"rpm", "budget_inr", "blocked_topics"} and returns {"api_key"}
    t1 = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    assert t1.status_code == 201 and isinstance(t1.json().get("api_key"), str)

    t2 = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json={"rpm": 10, "budget_inr": 50, "blocked_topics": ["secret"]},
        timeout=10.0,
    )
    assert t2.status_code == 201 and isinstance(t2.json().get("api_key"), str)


def test_chaos_header_falls_back_skips_cache_and_never_trips_cb():
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 100}, timeout=10.0)
    assert t.status_code == 201
    tid = int(t.json()["team_id"])
    api_key = t.json()["api_key"]

    prompt = {"model": "auto", "messages": [{"role": "user", "content": "chaos header test message"}]}

    # Warm cache on mock-a first so chaos request MUST prove it bypassed the cache
    warm = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=prompt,
        timeout=10.0,
    )
    assert warm.status_code == 200
    assert warm.headers.get("x-tomato-provider") == "mock-a"
    cache_rows_before = int(_psql(f"SELECT COUNT(*) FROM response_cache WHERE team_id = {tid};"))
    assert cache_rows_before == 1

    a_before = _get_mock_stats("mock-a")["requests_total"]
    b_before = _get_mock_stats("mock-b")["requests_total"]

    # Chaos header targeting mock-a must: succeed via mock-b, bypass cache, NOT call mock-a, NOT trip CB
    chaos = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Chaos": "fail-provider=mock-a"},
        json=prompt,
        timeout=10.0,
    )
    assert chaos.status_code == 200, chaos.text
    assert chaos.headers.get("x-tomato-provider") == "mock-b"
    assert chaos.headers.get("x-tomato-fallback") == "true"
    assert chaos.headers.get("x-tomato-cache") == "BYPASS"
    assert "mock-a:chaos_fail" in (chaos.headers.get("x-tomato-attempts") or "")
    assert _get_mock_stats("mock-a")["requests_total"] == a_before
    assert _get_mock_stats("mock-b")["requests_total"] == b_before + 1
    assert int(_psql(f"SELECT COUNT(*) FROM response_cache WHERE team_id = {tid};")) == cache_rows_before

    health = httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0).json()["providers"]
    assert health["mock-a"]["state"] == "closed"
    assert health["mock-a"]["consecutive_failures"] == 0

    # Chaos header is single-request only: next request without it still hits cache/mock-a normally
    after = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=prompt,
        timeout=10.0,
    )
    assert after.status_code == 200
    assert after.headers.get("x-tomato-provider") == "mock-a"
    assert after.headers.get("x-tomato-cache") == "HIT"

    # Malformed chaos header returns 400
    bad = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Chaos": "bad"},
        json=prompt,
        timeout=10.0,
    )
    assert bad.status_code == 400
    assert bad.json()["error"]["param"] == "X-Tomato-Chaos"


def test_budget_exhaustion_returns_429_with_x_should_retry_false():
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 0}, timeout=10.0)
    assert t.status_code == 201
    api_key = t.json()["api_key"]

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "over budget"}]},
        timeout=10.0,
    )
    assert resp.status_code == 429
    assert resp.headers.get("x-should-retry") == "false"
    err = resp.json()["error"]
    assert err["code"] == "budget_exceeded"
    assert err["type"] == "insufficient_quota"
