"""Step 2 tests: M1 API key lifecycle endpoints + M3 per-team token budgets."""

from concurrent.futures import ThreadPoolExecutor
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
from starlette.requests import Request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))
sys.modules.setdefault("asyncpg", SimpleNamespace(Pool=object, create_pool=None))

from app.main import _estimate_reservation, _reserve_budgets  # noqa: E402

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
ADMIN_KEY = os.getenv("ADMIN_API_KEY", "mock-admin-key-not-for-prod")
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
def _reset_cb():
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)
    try:
        yield
    finally:
        httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)


@pytest.fixture()
def _seed_mock_prices():
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    _psql(
        """
        INSERT INTO provider_models (provider, model_id, input_usd_per_1m, output_usd_per_1m, enabled)
        VALUES
            ('mock-a', 'mock-a-model', 1.0000, 2.0000, true),
            ('mock-b', 'mock-b-model', 1.0000, 2.0000, true)
        ON CONFLICT (provider, model_id) DO UPDATE SET
            input_usd_per_1m = EXCLUDED.input_usd_per_1m,
            output_usd_per_1m = EXCLUDED.output_usd_per_1m,
            enabled = true;
        """
    )
    try:
        yield
    finally:
        _psql(
            "DELETE FROM provider_models WHERE (provider = 'mock-a' AND model_id = 'mock-a-model') "
            "OR (provider = 'mock-b' AND model_id = 'mock-b-model');"
        )


def test_admin_auth_fail_closed_unit_and_http():
    # Unit inside control-plane container: unset ADMIN_API_KEY -> 503 admin_api_disabled; wrong key -> 401
    out = _compose(
        "exec",
        "-T",
        "control-plane",
        "python",
        "-c",
        (
            "import json; from types import SimpleNamespace; from starlette.requests import Request; "
            "from app.main import _require_admin_auth; "
            "r503 = _require_admin_auth(Request({'type':'http','method':'GET','path':'/api/admin/teams/1/keys',"
            "'headers':[(b'x-admin-key',b'any')],'app':SimpleNamespace(state=SimpleNamespace(settings=SimpleNamespace(admin_api_key='')))})); "
            "assert r503 is not None and r503.status_code == 503 and json.loads(r503.body)['code'] == 'admin_api_disabled'; "
            "r401 = _require_admin_auth(Request({'type':'http','method':'GET','path':'/api/admin/teams/1/keys',"
            "'headers':[(b'x-admin-key',b'wrong')],'app':SimpleNamespace(state=SimpleNamespace(settings=SimpleNamespace(admin_api_key='secret')))})); "
            "assert r401 is not None and r401.status_code == 401 and json.loads(r401.body)['code'] == 'invalid_admin_key'; "
            "print('OK')"
        ),
    )
    assert out == "OK"

    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        return

    # Live HTTP against Caddy: missing/wrong X-Admin-Key -> 401
    r_missing = httpx.get(f"{BASE_URL}/api/admin/teams/1/keys", timeout=10.0)
    assert r_missing.status_code == 401 and r_missing.json()["code"] == "invalid_admin_key"
    r_wrong = httpx.get(
        f"{BASE_URL}/api/admin/teams/1/keys",
        headers={"X-Admin-Key": "definitely-wrong"},
        timeout=10.0,
    )
    assert r_wrong.status_code == 401 and r_wrong.json()["code"] == "invalid_admin_key"


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_m1_key_lifecycle_rpm_isolation_rotate_cross_team_and_revoke():
    tid1, key1 = _create_team({"rpm": 1, "budget_inr": 100})
    tid2, _key2_team2 = _create_team({"rpm": 5, "budget_inr": 100})
    admin_hdrs = {"X-Admin-Key": ADMIN_KEY}

    # Missing team -> 404
    assert httpx.get(f"{BASE_URL}/api/admin/teams/999999999/keys", headers=admin_hdrs, timeout=10.0).status_code == 404
    assert httpx.post(f"{BASE_URL}/api/admin/teams/999999999/keys", headers=admin_hdrs, timeout=10.0).status_code == 404

    # Create 2nd key with label -> 201
    create_resp = httpx.post(
        f"{BASE_URL}/api/admin/teams/{tid1}/keys",
        headers=admin_hdrs,
        json={"label": "secondary-worker"},
        timeout=10.0,
    )
    assert create_resp.status_code == 201, create_resp.text
    created_body = create_resp.json()
    key1_b = created_body["api_key"]
    key1_b_id = int(created_body["id"])
    assert created_body["label"] == "secondary-worker"
    assert created_body["key_prefix"] == key1_b[:12]

    # GET .../keys returns metadata ONLY (never key_hash or full tmt_ keys)
    list_resp = httpx.get(f"{BASE_URL}/api/admin/teams/{tid1}/keys", headers=admin_hdrs, timeout=10.0)
    assert list_resp.status_code == 200, list_resp.text
    listed = list_resp.json()["keys"]
    assert len(listed) == 2
    assert all("key_hash" not in k and "api_key" not in k for k in listed)
    assert key1 not in list_resp.text and key1_b not in list_resp.text
    assert listed[1]["label"] == "secondary-worker" and listed[1]["active"] is True

    # Per-key RPM isolation on the SAME team + shared spend/tokens
    msg = {"model": "auto", "messages": [{"role": "user", "content": "one two three"}]}
    assert httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key1}"}, json=msg, timeout=10.0).status_code == 200
    assert httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key1}"}, json=msg, timeout=10.0).status_code == 429
    # Key B on same team still gets 200 (bypass cache so both hit upstream and bill the team)
    assert httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key1_b}", "X-Tomato-Cache-Control": "no-cache"},
        json=msg,
        timeout=10.0,
    ).status_code == 200
    usage = httpx.get(f"{BASE_URL}/api/eval/team/{tid1}/usage", timeout=10.0).json()
    assert usage["ledger_count"] == 2 and usage["tokens_used"] > 0

    # Cross-team isolation -> 404 when targeting key1_b under tid2
    assert httpx.post(
        f"{BASE_URL}/api/admin/teams/{tid2}/keys/{key1_b_id}/rotate",
        headers=admin_hdrs,
        timeout=10.0,
    ).status_code == 404
    assert httpx.delete(
        f"{BASE_URL}/api/admin/teams/{tid2}/keys/{key1_b_id}",
        headers=admin_hdrs,
        timeout=10.0,
    ).status_code == 404

    # Rotate key1_b (omitting label inherits "secondary-worker") -> old key immediately 401, new key immediately 200
    rot_resp = httpx.post(
        f"{BASE_URL}/api/admin/teams/{tid1}/keys/{key1_b_id}/rotate",
        headers=admin_hdrs,
        timeout=10.0,
    )
    assert rot_resp.status_code == 201, rot_resp.text
    rot_body = rot_resp.json()
    key1_b_new = rot_body["api_key"]
    key1_b_new_id = int(rot_body["id"])
    assert rot_body["revoked_key_id"] == key1_b_id
    assert rot_body["label"] == "secondary-worker"

    assert httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key1_b}"}, json=msg, timeout=10.0).status_code == 401
    assert httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key1_b_new}"}, json=msg, timeout=10.0).status_code == 200

    # Rotating an already-revoked key -> 409
    rot_again = httpx.post(
        f"{BASE_URL}/api/admin/teams/{tid1}/keys/{key1_b_id}/rotate",
        headers=admin_hdrs,
        timeout=10.0,
    )
    assert rot_again.status_code == 409

    # Idempotent DELETE -> 200 (already_revoked False then True) and immediate 401 on gateway
    del1 = httpx.delete(f"{BASE_URL}/api/admin/teams/{tid1}/keys/{key1_b_new_id}", headers=admin_hdrs, timeout=10.0)
    assert del1.status_code == 200 and del1.json()["already_revoked"] is False
    del2 = httpx.delete(f"{BASE_URL}/api/admin/teams/{tid1}/keys/{key1_b_new_id}", headers=admin_hdrs, timeout=10.0)
    assert del2.status_code == 200 and del2.json()["already_revoked"] is True
    assert httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key1_b_new}"}, json=msg, timeout=10.0).status_code == 401

    # Leak check across all running container logs for keys created/rotated and ADMIN_API_KEY
    logs = _compose("logs", "--no-color", "gateway", "control-plane", "caddy", "mock-a", "mock-b", "trace-worker")
    for secret in (key1, key1_b, key1_b_new, ADMIN_KEY):
        assert secret not in logs


def test_token_budget_estimation_and_reserve_unit():
    class _FakePool:
        def __init__(self, state_row: dict, update_hit: bool) -> None:
            self._state_row = state_row
            self._update_hit = update_hit
            self.queries: list[str] = []

        def acquire(self):
            pool = self

            class _Ctx:
                async def __aenter__(self_inner):
                    return pool

                async def __aexit__(self_inner, *_args):
                    return False

            return _Ctx()

        async def fetch(self, _sql, *_args):
            return [{"input_usd_per_1m": Decimal("1.0"), "output_usd_per_1m": Decimal("2.0")}]

        async def fetchrow(self, sql, *_args):
            self.queries.append(sql)
            if "UPDATE teams" in sql:
                return {"id": 1} if self._update_hit else None
            return self._state_row

    async def _run():
        pool_ok = _FakePool({}, True)
        inr, toks = await _estimate_reservation(pool_ok, Decimal("92.74"), [], {"max_tokens": 50}, "hello world")
        assert inr == Decimal("0") and toks == (max(1, len("hello world") // 4) + 8 + 50)

        admitted, code = await _reserve_budgets(pool_ok, 1, Decimal("0.01"), 60)
        assert admitted is True and code is None
        assert "reserved_inr = reserved_inr + $1" in pool_ok.queries[0]
        assert "tokens_reserved = tokens_reserved + $2" in pool_ok.queries[0]

        pool_tok_fail = _FakePool(
            {
                "budget_inr": Decimal("100"),
                "spent_inr": Decimal("0"),
                "reserved_inr": Decimal("0"),
                "token_budget": 100,
                "tokens_used": 90,
                "tokens_reserved": 0,
            },
            False,
        )
        admitted2, code2 = await _reserve_budgets(pool_tok_fail, 1, Decimal("0.01"), 60)
        assert admitted2 is False and code2 == "token_budget_exceeded"

    anyio.run(_run)


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_m3_token_budget_zero_exhaustion_reasoning_parallel_and_releases(_seed_mock_prices):
    # 1) token_budget=0 fast-rejects without touching upstream or CB and logs trace
    tid0, key0 = _create_team({"token_budget": 0, "budget_inr": 100})
    a_before = _get_mock_stats("mock-a")["requests_total"]
    r0 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key0}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "zero token budget"}]},
        timeout=10.0,
    )
    assert r0.status_code == 429
    assert r0.headers.get("x-should-retry") == "false"
    assert r0.json()["error"]["code"] == "token_budget_exceeded"
    assert _get_mock_stats("mock-a")["requests_total"] == a_before
    t0 = _wait_for_trace(r0.headers["x-tomato-trace-id"])
    assert t0["outcome"] == "token_budget_exceeded"

    # 2) Hidden reasoning tokens count against token_budget; Call 2 blocks
    # Prompt "one two" -> est_in = 1+8=9, max_tokens=20 -> est=29 tokens (fits in 50).
    # Mock adds 40 thinking tokens -> actual = 2 + 2 + 40 = 44 tokens -> remaining 6 < est 29 -> Call 2 blocked!
    tid1, key1 = _create_team({"token_budget": 50, "budget_inr": 100, "rpm": 60})
    r_ok = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key1}", "X-Mock-Thinking-Tokens": "40"},
        json={"model": "auto", "max_tokens": 20, "messages": [{"role": "user", "content": "one two"}]},
        timeout=10.0,
    )
    assert r_ok.status_code == 200, r_ok.text
    u1 = httpx.get(f"{BASE_URL}/api/eval/team/{tid1}/usage", timeout=10.0).json()
    assert u1["token_budget"] == 50
    assert u1["tokens_used"] == 44
    assert u1["total_tokens"] == 44
    assert u1["tokens_reserved"] == 0

    r_blocked = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key1}"},
        json={"model": "auto", "max_tokens": 20, "messages": [{"role": "user", "content": "one two"}]},
        timeout=10.0,
    )
    assert r_blocked.status_code == 429 and r_blocked.json()["error"]["code"] == "token_budget_exceeded"
    assert r_blocked.headers.get("x-should-retry") == "false"

    # 3) Concurrency race safety: 10 parallel requests against token_budget=60 (each reserves ~59 with max_tokens=50)
    tid_par, key_par = _create_team({"token_budget": 60, "budget_inr": 100, "rpm": 60})

    def _call(idx: int) -> tuple[int, dict]:
        resp = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key_par}", "X-Mock-Delay-Ms": "300", "X-Tomato-Cache-Control": "no-cache"},
            json={"model": "auto", "max_tokens": 50, "messages": [{"role": "user", "content": f"par {idx}"}]},
            timeout=15.0,
        )
        return resp.status_code, resp.json()

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(_call, range(10)))
    assert sum(1 for c, _ in results if c == 200) == 1
    rejected = [b for c, b in results if c == 429]
    assert len(rejected) == 9 and all(b["error"]["code"] == "token_budget_exceeded" for b in rejected)
    u_par = httpx.get(f"{BASE_URL}/api/eval/team/{tid_par}/usage", timeout=10.0).json()
    assert 0 < u_par["tokens_used"] <= 60 and u_par["tokens_reserved"] == 0

    # 4) Release on error, cache hit, and streaming completion
    tid_rel, key_rel = _create_team({"token_budget": 1000, "budget_inr": 100, "rpm": 60})
    r_err = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_rel}", "X-Mock-Fail-Map": "mock-a=503,mock-b=503"},
        json={"model": "auto", "max_tokens": 50, "messages": [{"role": "user", "content": "err release"}]},
        timeout=15.0,
    )
    assert r_err.status_code == 502
    u_after_err = httpx.get(f"{BASE_URL}/api/eval/team/{tid_rel}/usage", timeout=10.0).json()
    assert u_after_err["tokens_used"] == 0 and u_after_err["tokens_reserved"] == 0

    cache_payload = {"model": "auto", "max_tokens": 50, "messages": [{"role": "user", "content": "cache token release"}]}
    assert httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key_rel}"}, json=cache_payload, timeout=10.0).status_code == 200
    used_after_warm = httpx.get(f"{BASE_URL}/api/eval/team/{tid_rel}/usage", timeout=10.0).json()["tokens_used"]
    r_hit = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key_rel}"}, json=cache_payload, timeout=10.0)
    assert r_hit.status_code == 200 and r_hit.headers.get("x-tomato-cache") == "HIT"
    u_after_hit = httpx.get(f"{BASE_URL}/api/eval/team/{tid_rel}/usage", timeout=10.0).json()
    assert u_after_hit["tokens_used"] == used_after_warm and u_after_hit["tokens_reserved"] == 0

    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_rel}"},
        json={"model": "auto", "stream": True, "max_tokens": 50, "messages": [{"role": "user", "content": "stream token settle"}]},
        timeout=10.0,
    ) as stream_resp:
        assert stream_resp.status_code == 200
        lines = [line for line in stream_resp.iter_lines() if line.startswith("data: ")]
    assert lines and lines[-1] == "data: [DONE]"
    u_after_stream = httpx.get(f"{BASE_URL}/api/eval/team/{tid_rel}/usage", timeout=10.0).json()
    assert u_after_stream["tokens_used"] > used_after_warm and u_after_stream["tokens_reserved"] == 0


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") != "1", reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1")
def test_admin_key_lifecycle_works_when_eval_hooks_disabled():
    # Confirm eval hooks return 404 while admin endpoints still enforce X-Admin-Key and work
    assert httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0).status_code == 404
    tid_row = _psql("SELECT id FROM teams ORDER BY id DESC LIMIT 1;")
    if not tid_row:
        tid = int(_psql("INSERT INTO teams (rpm, budget_inr) VALUES (30, 10.0) RETURNING id;"))
    else:
        tid = int(tid_row)

    assert httpx.get(f"{BASE_URL}/api/admin/teams/{tid}/keys", timeout=10.0).status_code == 401
    ok_list = httpx.get(f"{BASE_URL}/api/admin/teams/{tid}/keys", headers={"X-Admin-Key": ADMIN_KEY}, timeout=10.0)
    assert ok_list.status_code == 200, ok_list.text
