"""Stage 3 offline resilience tests (retries, fallback, Redis CB, 429 cooldown, policies)."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from redis.exceptions import RedisError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))

from app.resilience import CircuitBreakerStore  # noqa: E402

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")


def _reset_health() -> None:
    resp = httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)
    assert resp.status_code == 200, resp.text


def _get_health() -> dict:
    resp = httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0)
    assert resp.status_code == 200, resp.text
    return resp.json()["providers"]


def _create_team(payload: dict | None = None) -> str:
    if payload is None:
        resp = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    else:
        resp = httpx.post(f"{BASE_URL}/api/eval/team", json=payload, timeout=10.0)
    assert resp.status_code == 200, resp.text
    return resp.json()["api_key"]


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
def _clean_cb_state():
    _reset_health()
    yield
    _reset_health()


def test_non_stream_retry_and_fallback_on_503():
    api_key = _create_team()
    a_before = _get_mock_stats("mock-a")["requests_total"]
    b_before = _get_mock_stats("mock-b")["requests_total"]

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=503",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "retry fallback"}]},
        timeout=10.0,
    )
    assert resp.status_code == 200
    assert resp.json()["model"] == "mock-b-model"
    assert resp.headers.get("x-tomato-provider") == "mock-b"
    assert resp.headers.get("x-tomato-fallback") == "true"
    assert resp.headers.get("x-tomato-attempts") == "mock-a:503,mock-a:503,mock-b:200"
    assert _get_mock_stats("mock-a")["requests_total"] - a_before == 2
    assert _get_mock_stats("mock-b")["requests_total"] - b_before == 1


@pytest.mark.parametrize("code", [400, 401])
def test_client_errors_do_not_retry_or_fallback(code: int):
    api_key = _create_team()
    a_before = _get_mock_stats("mock-a")["requests_total"]
    b_before = _get_mock_stats("mock-b")["requests_total"]

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": f"mock-a={code}",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "no fallback"}]},
        timeout=10.0,
    )
    assert resp.status_code == code
    assert resp.headers.get("x-tomato-fallback") == "false"
    assert _get_mock_stats("mock-a")["requests_total"] - a_before == 1
    assert _get_mock_stats("mock-b")["requests_total"] - b_before == 0


def test_allow_fallback_header_strict_and_disables_fallback():
    api_key = _create_team()
    bad_hdr = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Allow-Fallback": "maybe",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        timeout=10.0,
    )
    assert bad_hdr.status_code == 400
    assert bad_hdr.json()["error"]["param"] == "X-Tomato-Allow-Fallback"

    b_before = _get_mock_stats("mock-b")["requests_total"]
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Allow-Fallback": "false",
            "X-Mock-Fail-Map": "mock-a=503",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "strict pin"}]},
        timeout=10.0,
    )
    assert resp.status_code == 502
    assert resp.headers.get("x-tomato-fallback") == "false"
    assert _get_mock_stats("mock-b")["requests_total"] - b_before == 0


def test_429_immediate_failover_and_cooldown():
    api_key = _create_team()
    a_before = _get_mock_stats("mock-a")["requests_total"]

    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=429:5",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "rl1"}]},
        timeout=10.0,
    )
    assert r1.status_code == 200
    assert r1.headers.get("x-tomato-provider") == "mock-b"
    assert r1.headers.get("x-tomato-fallback") == "true"
    assert r1.headers.get("x-tomato-attempts") == "mock-a:429,mock-b:200"

    # Immediate 2nd request must skip mock-a due to cooldown (0 additional calls to mock-a).
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "rl2"}]},
        timeout=10.0,
    )
    assert r2.status_code == 200
    assert r2.headers.get("x-tomato-provider") == "mock-b"
    assert r2.headers.get("x-tomato-fallback") == "true"
    assert "mock-a:cooldown" in (r2.headers.get("x-tomato-attempts") or "")
    assert _get_mock_stats("mock-a")["requests_total"] - a_before == 1


@pytest.mark.parametrize("rule", ["mock-a=503", "mock-a=drop-before-first"])
def test_streaming_fallback_before_first_chunk(rule: str):
    api_key = _create_team()
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": rule,
        },
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "stream fb"}]},
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers.get("x-tomato-provider") == "mock-b"
        assert resp.headers.get("x-tomato-fallback") == "true"
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
    assert lines and lines[-1] == "data: [DONE]"


def test_mid_stream_drop_never_switches_providers():
    api_key = _create_team()
    b_before = _get_mock_stats("mock-b")["requests_total"]
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=drop-mid-stream",
        },
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "mid drop"}]},
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers.get("x-tomato-provider") == "mock-a"
        assert resp.headers.get("x-tomato-fallback") == "false"
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]

    assert not any(line == "data: [DONE]" for line in lines)
    assert len(lines) >= 2
    err_obj = json.loads(lines[-1].removeprefix("data: "))
    assert err_obj["error"]["code"] == "upstream_stream_interrupted"
    assert _get_mock_stats("mock-b")["requests_total"] - b_before == 0


def test_circuit_breaker_lifecycle_and_atomic_half_open_probe():
    api_key = _create_team()
    a_before_trip = _get_mock_stats("mock-a")["requests_total"]

    # With MAX_RETRIES_PER_PROVIDER=1, 2 failing requests produce 4 failures >= threshold 3.
    for _ in range(2):
        r = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Mock-Fail-Map": "mock-a=503",
            },
            json={"model": "auto", "messages": [{"role": "user", "content": "trip cb"}]},
            timeout=10.0,
        )
        assert r.status_code == 200
        assert r.headers.get("x-tomato-provider") == "mock-b"

    health = _get_health()
    assert health["mock-a"]["state"] == "open"

    # While open: 0 additional calls to mock-a, skips with cb_open.
    skipped = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "should skip"}]},
        timeout=10.0,
    )
    assert skipped.status_code == 200
    assert "mock-a:cb_open" in (skipped.headers.get("x-tomato-attempts") or "")
    assert _get_mock_stats("mock-a")["requests_total"] - a_before_trip == 4

    # Wait past CB_RECOVERY_TIMEOUT_SECONDS=2 so state transitions to half_open.
    time.sleep(2.2)
    a_before_probe = _get_mock_stats("mock-a")["requests_total"]

    def _fire(_i: int) -> httpx.Response:
        return httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Mock-Delay-Ms": "350",
            },
            json={"model": "auto", "messages": [{"role": "user", "content": "concurrent probe"}]},
            timeout=10.0,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_fire, range(3)))

    assert all(r.status_code == 200 for r in results)
    # Exactly 1 concurrent request must reach mock-a as the half_open probe.
    assert _get_mock_stats("mock-a")["requests_total"] - a_before_probe == 1
    providers_hit = [r.headers.get("x-tomato-provider") for r in results]
    assert providers_hit.count("mock-a") == 1
    assert providers_hit.count("mock-b") == 2
    assert any("cb_probe_busy" in (r.headers.get("x-tomato-attempts") or "") for r in results)

    # 1st probe succeeded -> stays half_open until CB_HALF_OPEN_SUCCESS_THRESHOLD=2.
    assert _get_health()["mock-a"]["state"] == "half_open"
    probe2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "second half open probe"}]},
        timeout=10.0,
    )
    assert probe2.status_code == 200
    assert probe2.headers.get("x-tomato-provider") == "mock-a"
    assert _get_health()["mock-a"]["state"] == "closed"
    after = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "back to a"}]},
        timeout=10.0,
    )
    assert after.status_code == 200
    assert after.headers.get("x-tomato-provider") == "mock-a"
    assert after.headers.get("x-tomato-fallback") == "false"


def test_timeout_fallback_and_total_deadline_504():
    api_key = _create_team()

    # Single provider timeout -> fast failover (~1.5s per attempt) to mock-b.
    t0 = time.monotonic()
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=timeout",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "slow a"}]},
        timeout=10.0,
    )
    elapsed1 = time.monotonic() - t0
    assert r1.status_code == 200
    assert r1.headers.get("x-tomato-provider") == "mock-b"
    assert r1.headers.get("x-tomato-fallback") == "true"
    assert "mock-a:timeout" in (r1.headers.get("x-tomato-attempts") or "")
    assert elapsed1 < 5.0

    _reset_health()

    # Both providers time out -> 504 within total deadline (~4s + minor overhead).
    t1 = time.monotonic()
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=timeout,mock-b=timeout",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "slow both"}]},
        timeout=10.0,
    )
    elapsed2 = time.monotonic() - t1
    assert r2.status_code == 504
    assert r2.json()["error"]["code"] == "upstream_timeout"
    assert elapsed2 < 6.0


def test_client_disconnect_does_not_trip_cb():
    api_key = _create_team()
    before_failures = _get_health()["mock-a"]["consecutive_failures"]

    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Delay-Ms": "300",
        },
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "disconnect test"}]},
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                break

    time.sleep(0.3)
    after_health = _get_health()["mock-a"]
    assert after_health["consecutive_failures"] == before_failures
    assert after_health["state"] == "closed"


def test_routing_policy_upsert_team_and_header():
    upsert = httpx.put(
        f"{BASE_URL}/api/eval/policy",
        json={
            "name": "mock-b-first",
            "description": "Prefer mock-b before mock-a",
            "candidates": [
                {"provider": "mock-b", "model": "mock-b-model"},
                {"provider": "mock-a", "model": "mock-a-model"},
            ],
        },
        timeout=10.0,
    )
    assert upsert.status_code == 200, upsert.text

    # Team default policy
    team_key = _create_team({"routing_policy": "mock-b-first"})
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {team_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "policy team"}]},
        timeout=10.0,
    )
    assert r1.status_code == 200
    assert r1.headers.get("x-tomato-provider") == "mock-b"
    assert r1.headers.get("x-tomato-fallback") == "false"

    # Header override on default team
    default_key = _create_team()
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {default_key}",
            "X-Tomato-Policy": "mock-b-first",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "policy header"}]},
        timeout=10.0,
    )
    assert r2.status_code == 200
    assert r2.headers.get("x-tomato-provider") == "mock-b"
    assert r2.headers.get("x-tomato-fallback") == "false"

    # Unknown policy returns 400
    bad = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {default_key}",
            "X-Tomato-Policy": "does-not-exist",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "bad policy"}]},
        timeout=10.0,
    )
    assert bad.status_code == 400
    assert bad.json()["error"]["param"] == "X-Tomato-Policy"

    # Unknown policy on team creation returns 400
    bad_team = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json={"routing_policy": "does-not-exist"},
        timeout=10.0,
    )
    assert bad_team.status_code == 400


def test_redis_fail_open_unit():
    class _BrokenRedis:
        async def eval(self, *_args, **_kwargs):
            raise RedisError("redis down")

        def pipeline(self, transaction=True):
            class _BrokenPipe:
                def set(self, *_a, **_k):
                    return self

                def delete(self, *_a, **_k):
                    return self

                async def execute(self):
                    raise RedisError("redis down")

            return _BrokenPipe()

        async def get(self, *_args, **_kwargs):
            raise RedisError("redis down")

    async def _run():
        store = CircuitBreakerStore(redis=_BrokenRedis())  # type: ignore[arg-type]
        assert await store.allow_request("mock-a") == "allow"
        assert await store.record_success("mock-a") == "closed"
        state, _ = await store.record_failure("mock-a")
        assert state == "unknown"
        assert await store.record_rate_limit("mock-a", "5") == 5
        assert await store.get_state("mock-a") == "unknown"

    asyncio.run(_run())


def test_stale_non_probe_does_not_clobber_open_or_half_open_cb():
    # Run directly against the live compose Redis via docker compose exec so we test the real Lua scripts.
    script = """
import asyncio
from redis.asyncio import Redis
import sys
sys.path.insert(0, '/app')
from app.resilience import CircuitBreakerStore

async def main():
    r = Redis.from_url('redis://redis:6379/0', decode_responses=True)
    store = CircuitBreakerStore(r, failure_threshold=2, recovery_timeout_seconds=1, probe_ttl_seconds=5)
    prov = 'stale-test'
    keys = [f'rl:{prov}:cooldown_until', f'cb:{prov}:state', f'cb:{prov}:failures', f'cb:{prov}:open_until', f'cb:{prov}:probe']
    await r.delete(*keys)
    try:
        # Trip CB to open
        await store.record_failure(prov, is_probe=False)
        st, _ = await store.record_failure(prov, is_probe=False)
        assert st == 'open', f'expected open, got {st}'

        # Stale non-probe success while open must NOT close it
        after_s = await store.record_success(prov, is_probe=False)
        assert after_s == 'open', f'stale success closed open CB: {after_s}'

        # Move to half_open and hold active probe lock
        await r.set(f'cb:{prov}:state', 'half_open')
        await r.set(f'cb:{prov}:probe', '1', ex=5)

        # Stale non-probe success while half_open must NOT close CB or drop probe lock
        after_s2 = await store.record_success(prov, is_probe=False)
        assert after_s2 == 'half_open', f'stale success closed half_open CB: {after_s2}'
        assert await r.get(f'cb:{prov}:probe') == '1'

        # Stale non-probe failure while half_open must NOT re-open CB or drop probe lock
        after_f, _ = await store.record_failure(prov, is_probe=False)
        assert after_f == 'half_open', f'stale failure disrupted half_open CB: {after_f}'
        assert await r.get(f'cb:{prov}:probe') == '1'

        # Actual probe success DOES close CB and clear probe lock
        final_s = await store.record_success(prov, is_probe=True)
        assert final_s == 'closed'
        assert await r.get(f'cb:{prov}:probe') is None
        print('STALE_CB_OK')
    finally:
        await r.delete(*keys)
        await r.aclose()

asyncio.run(main())
"""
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
            "-",
        ],
        input=script,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STALE_CB_OK" in res.stdout


def test_client_error_on_half_open_probe_releases_probe_lock():
    api_key = _create_team()

    # Trip mock-a to open
    for _ in range(2):
        r = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "X-Mock-Fail-Map": "mock-a=503"},
            json={"model": "auto", "messages": [{"role": "user", "content": "trip"}]},
            timeout=10.0,
        )
        assert r.status_code == 200

    assert _get_health()["mock-a"]["state"] == "open"
    time.sleep(2.2)

    # First probe hits 400 client_error -> must release probe lock without closing or re-opening CB.
    bad_probe = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Mock-Fail-Map": "mock-a=400"},
        json={"model": "auto", "messages": [{"role": "user", "content": "bad probe"}]},
        timeout=10.0,
    )
    assert bad_probe.status_code == 400

    # Immediate next request must be able to probe mock-a (NOT skipped with cb_probe_busy).
    good_probe = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "good probe"}]},
        timeout=10.0,
    )
    assert good_probe.status_code == 200
    assert good_probe.headers.get("x-tomato-provider") == "mock-a"
    assert "cb_probe_busy" not in (good_probe.headers.get("x-tomato-attempts") or "")
    assert _get_health()["mock-a"]["state"] == "half_open"

    # Second consecutive probe closes the breaker (CB_HALF_OPEN_SUCCESS_THRESHOLD=2).
    good_probe_2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "good probe 2"}]},
        timeout=10.0,
    )
    assert good_probe_2.status_code == 200
    assert good_probe_2.headers.get("x-tomato-provider") == "mock-a"
    assert "cb_probe_busy" not in (good_probe_2.headers.get("x-tomato-attempts") or "")
    assert _get_health()["mock-a"]["state"] == "closed"


def test_streaming_timeout_fails_over_quickly():
    api_key = _create_team()
    t0 = time.monotonic()
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=timeout",
        },
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "slow stream"}]},
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers.get("x-tomato-provider") == "mock-b"
        assert resp.headers.get("x-tomato-fallback") == "true"
        assert "mock-a:timeout" in (resp.headers.get("x-tomato-attempts") or "")
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
    elapsed = time.monotonic() - t0
    assert lines and lines[-1] == "data: [DONE]"
    assert elapsed < 4.5


def test_policy_empty_candidates_rejected_with_422():
    resp = httpx.put(
        f"{BASE_URL}/api/eval/policy",
        json={"name": "empty-pol", "candidates": []},
        timeout=10.0,
    )
    assert resp.status_code == 422
