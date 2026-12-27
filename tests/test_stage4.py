"""Stage 4 offline tests: RPM limiting, blocked_topics guardrail, budget enforcement, usage ledger."""

import asyncio
from decimal import Decimal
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

from app.limits import (  # noqa: E402
    RateLimiter,
    find_blocked_topic,
    parse_usd_to_inr_rate,
    usd_to_inr,
)
from shared.pricing import calculate_cost_usd, extract_billable_tokens  # noqa: E402

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")
USD_TO_INR_RATE = Decimal("92.74")
TEST_IN_RATE = Decimal("1.0000")
TEST_OUT_RATE = Decimal("2.0000")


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


def _get_health() -> dict:
    resp = httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0)
    assert resp.status_code == 200, resp.text
    return resp.json()["providers"]


def _reset_health() -> None:
    resp = httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)
    assert resp.status_code == 200, resp.text


@pytest.fixture(autouse=True)
def _mock_model_prices_and_reset_cb():
    """Upsert temporary mock prices for Stage 4 tests and clean them up afterward."""
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    _reset_health()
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
        _psql(
            "DELETE FROM provider_models WHERE (provider = 'mock-a' AND model_id = 'mock-a-model') OR (provider = 'mock-b' AND model_id = 'mock-b-model');"
        )
        _reset_health()


def test_rpm_enforcement_and_isolation():
    _tid1, key1 = _create_team({"rpm": 2})
    _tid2, key2 = _create_team({"rpm": 2})
    _tid_unlim, key_unlim = _create_team({})

    # Team 1: 2 allowed, 3rd rejected with 429 + Retry-After
    for _ in range(2):
        r = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key1}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "ok"}]},
            timeout=10.0,
        )
        assert r.status_code == 200

    blocked = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key1}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "over limit"}]},
        timeout=10.0,
    )
    assert blocked.status_code == 429
    assert blocked.json()["error"]["type"] == "rate_limit_error"
    assert blocked.json()["error"]["code"] == "rate_limit_exceeded"
    retry_after = int(blocked.headers.get("retry-after", "0"))
    assert retry_after >= 1

    # Team 2 and unlimited team are unaffected
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key2}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "team2"}]},
        timeout=10.0,
    )
    assert r2.status_code == 200
    for _ in range(3):
        ru = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key_unlim}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "unlim"}]},
            timeout=10.0,
        )
        assert ru.status_code == 200


def test_blocked_topics_guardrail_and_no_upstream_or_cb_hit():
    _tid, api_key = _create_team({"blocked_topics": ["crypto", "c++", "   "]})
    a_before = _get_mock_stats("mock-a")["requests_total"]
    b_before = _get_mock_stats("mock-b")["requests_total"]
    cb_before = _get_health()["mock-a"]["consecutive_failures"]

    # Word-boundary case-insensitive match
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "Tell me about CRYPTO prices"}]},
        timeout=10.0,
    )
    assert r1.status_code == 400
    assert r1.json()["error"]["code"] == "content_policy_violation"

    # Non-alphanumeric edge term ("c++") matches safely
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "Write a C++ snippet"}]},
        timeout=10.0,
    )
    assert r2.status_code == 400
    assert r2.json()["error"]["code"] == "content_policy_violation"

    assert _get_mock_stats("mock-a")["requests_total"] == a_before
    assert _get_mock_stats("mock-b")["requests_total"] == b_before
    assert _get_health()["mock-a"]["consecutive_failures"] == cb_before

    # Unrelated message succeeds (and word boundary prevents matching "cryptography")
    ok = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "Explain cryptography basics"}]},
        timeout=10.0,
    )
    assert ok.status_code == 200


def test_budget_zero_returns_402_without_touching_upstream_or_cb():
    tid, api_key = _create_team({"budget_inr": 0})
    a_before = _get_mock_stats("mock-a")["requests_total"]
    b_before = _get_mock_stats("mock-b")["requests_total"]
    cb_before = _get_health()["mock-a"]["consecutive_failures"]

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "zero budget"}]},
        timeout=10.0,
    )
    assert resp.status_code == 429
    assert resp.headers.get("x-should-retry") == "false"
    assert resp.json()["error"]["type"] == "insufficient_quota"
    assert resp.json()["error"]["code"] == "budget_exceeded"
    assert _get_mock_stats("mock-a")["requests_total"] == a_before
    assert _get_mock_stats("mock-b")["requests_total"] == b_before
    assert _get_health()["mock-a"]["consecutive_failures"] == cb_before

    usage = _get_team_usage(tid)
    assert usage["ledger_count"] == 0
    assert Decimal(usage["spent_inr"]) == Decimal("0")


def test_non_stream_and_stream_usage_ledger_and_thinking_tokens():
    tid, api_key = _create_team({"budget_inr": 100})

    # Non-stream with 50 hidden thinking tokens (mirrors Gemini OpenAI-compat usage)
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Thinking-Tokens": "50",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "one two three four"}]},
        timeout=10.0,
    )
    assert r1.status_code == 200
    u1 = r1.json()["usage"]
    t1 = extract_billable_tokens(u1)
    # _sanitize_usage() folds Gemini-style hidden thinking tokens into completion_tokens
    # so OpenAI-compat invariant prompt_tokens + completion_tokens == total_tokens holds without double billing.
    assert u1["prompt_tokens"] + u1["completion_tokens"] == u1["total_tokens"]
    assert t1.reasoning_tokens == 50
    assert t1.billable_output_tokens == 54
    assert t1.total_tokens == t1.prompt_tokens + t1.billable_output_tokens
    expected_usd_1 = calculate_cost_usd(u1, TEST_IN_RATE, TEST_OUT_RATE)
    expected_inr_1 = usd_to_inr(expected_usd_1, USD_TO_INR_RATE)

    # Stream WITHOUT client stream_options.include_usage:
    # client must NOT see a usage chunk, yet gateway MUST still bill the ledger!
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Thinking-Tokens": "80",
        },
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "alpha beta gamma"}]},
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
    assert lines and lines[-1] == "data: [DONE]"
    client_events = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert all(ev.get("usage") is None for ev in client_events)

    # BackgroundTask persists right after stream close — poll briefly for settlement.
    deadline = time.monotonic() + 3.0
    summary = _get_team_usage(tid)
    while summary["ledger_count"] < 2 and time.monotonic() < deadline:
        time.sleep(0.1)
        summary = _get_team_usage(tid)

    assert summary["ledger_count"] == 2
    assert summary["reasoning_tokens"] == 130  # 50 + 80
    assert Decimal(summary["total_cost_inr"]) == Decimal(summary["spent_inr"])
    assert Decimal(summary["spent_inr"]) > expected_inr_1


def test_fallback_does_not_double_bill():
    tid, api_key = _create_team({"budget_inr": 100})
    r = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Fail-Map": "mock-a=503",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "fallback bill"}]},
        timeout=10.0,
    )
    assert r.status_code == 200
    assert r.headers.get("x-tomato-provider") == "mock-b"
    assert r.headers.get("x-tomato-fallback") == "true"

    summary = _get_team_usage(tid)
    assert summary["ledger_count"] == 1
    assert summary["rows"][0]["provider"] == "mock-b"


def test_budget_exceeded_blocks_next_request_with_402():
    # With mock-a-model at $1/1M in, $2/1M out and 1000 hidden thinking tokens,
    # cost_usd = (1*1 + 1001*2)/1e6 = $0.002003, cost_inr ~= 0.185758 INR.
    tid, api_key = _create_team({"budget_inr": 0.05})

    first = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Thinking-Tokens": "1000",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "spend"}]},
        timeout=10.0,
    )
    assert first.status_code == 200
    summary = _get_team_usage(tid)
    assert Decimal(summary["spent_inr"]) > Decimal("0.05")

    a_before = _get_mock_stats("mock-a")["requests_total"]
    second = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "should block"}]},
        timeout=10.0,
    )
    assert second.status_code == 429
    assert second.headers.get("x-should-retry") == "false"
    assert second.json()["error"]["code"] == "budget_exceeded"
    assert _get_mock_stats("mock-a")["requests_total"] == a_before


def test_limits_unit_checks_and_rpm_redis_fail_open():
    # Strict USD_TO_INR_RATE parsing
    assert parse_usd_to_inr_rate("92.74") == Decimal("92.74")
    for bad in ("0", "-5", "NaN", "Inf", "-Inf", "abc"):
        with pytest.raises(ValueError):
            parse_usd_to_inr_rate(bad)

    # Blocked topics edge cases (Step 5: checks user, system, and developer roles)
    assert find_blocked_topic(
        [{"role": "system", "content": "crypto rules"}, {"role": "user", "content": "hello"}],
        ["crypto"],
    ) == "crypto"
    assert find_blocked_topic(
        [{"role": "user", "content": "learn c++ now"}],
        ["   ", "c++"],
    ) == "c++"

    # Redis fail-open on RPM limiter
    class _BrokenRedis:
        async def eval(self, *_args, **_kwargs):
            raise RedisError("redis down")

    async def _run():
        limiter = RateLimiter(_BrokenRedis())  # type: ignore[arg-type]
        allowed, retry_after = await limiter.check_rpm(1, 1)
        assert allowed is True and retry_after == 0

    asyncio.run(_run())


@pytest.mark.skipif(
    os.getenv("TEST_HOOKS_DISABLED") != "1",
    reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1",
)
def test_eval_team_usage_returns_404_when_disabled():
    r = httpx.get(f"{BASE_URL}/api/eval/team/1/usage", timeout=10.0)
    assert r.status_code == 404
