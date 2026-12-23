"""Stage 6B tests: output guardrails & pluggable moderation (unit + offline mock integration)."""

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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))

from app.moderation import (  # noqa: E402
    HeuristicModerationProvider,
    ModerationProvider,
    ModerationVerdict,
    rolling_window_tail_size,
    safe_check_non_stream,
)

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


def _wait_for_trace(trace_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = httpx.get(f"{BASE_URL}/api/eval/traces", params={"trace_id": trace_id}, timeout=10.0)
        assert resp.status_code == 200, resp.text
        traces = resp.json().get("traces") or []
        if traces:
            return traces[0]
        time.sleep(0.2)
    raise AssertionError(f"Trace {trace_id} not found within {timeout_s}s")


@pytest.fixture(autouse=True)
def _isolate_guardrails_and_prices():
    if os.getenv("TEST_HOOKS_DISABLED") == "1":
        yield
        return
    httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)
    assert httpx.delete(f"{BASE_URL}/api/eval/cache", timeout=10.0).status_code == 200
    assert httpx.delete(f"{BASE_URL}/api/eval/traces", timeout=10.0).status_code == 200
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
        httpx.delete(f"{BASE_URL}/api/eval/cache", timeout=10.0)
        _psql("DELETE FROM provider_models WHERE (provider = 'mock-a' AND model_id = 'mock-a-model') OR (provider = 'mock-b' AND model_id = 'mock-b-model');")
        httpx.post(f"{BASE_URL}/api/eval/providers/health/reset", timeout=10.0)


def test_heuristic_moderation_unit_boundaries_tool_calls_truncation_and_fail_mode(caplog):
    provider = HeuristicModerationProvider()
    fake_tmt = "tmt_" + "ModUnitKey999"

    async def _run():
        # Punctuation boundary (c++) triggers block
        v_cpp = await provider.check_non_stream(
            {"choices": [{"message": {"role": "assistant", "content": "try using c++ today"}}]},
            mode="block",
            blocked_output_topics=["c++"],
            redact_output_secrets=False,
        )
        assert v_cpp.action == "block" and v_cpp.header_value == "BLOCKED"

        # Secret inside tool_calls[].function.arguments triggers BLOCK even in mode='redact'
        v_tc = await provider.check_non_stream(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"function": {"name": "send", "arguments": json.dumps({"key": fake_tmt})}}
                            ],
                        }
                    }
                ]
            },
            mode="redact",
            blocked_output_topics=[],
            redact_output_secrets=True,
        )
        assert v_tc.action == "block" and v_tc.header_value == "BLOCKED"

        # >2000-char clean output must NOT be truncated in mode='redact'
        long_text = "x" * 2500 + " " + fake_tmt
        v_long = await provider.check_non_stream(
            {"choices": [{"message": {"role": "assistant", "content": long_text}}]},
            mode="redact",
            blocked_output_topics=[],
            redact_output_secrets=True,
        )
        assert v_long.action == "redact" and v_long.redacted_body is not None
        out_content = v_long.redacted_body["choices"][0]["message"]["content"]
        assert len(out_content) > 2400
        assert fake_tmt not in out_content
        assert "[REDACTED_API_KEY]" in out_content
        assert v_long.redacted_counts.get("api_key") == 1

        # Cross-chunk rolling window catches split secret
        tail = "hello tmt_"
        chunk = "SplitSecret88 world"
        assert rolling_window_tail_size(["bad"]) >= 256
        reason = await provider.check_stream_window(
            tail + chunk,
            blocked_output_topics=[],
            redact_output_secrets=True,
        )
        assert reason == "secret_detected"

        # Fail mode open vs closed
        class _ExplodingProvider(ModerationProvider):
            async def check_non_stream(self, response_body, **kwargs) -> ModerationVerdict:
                raise RuntimeError(f"boom with {fake_tmt}")

            async def check_stream_window(self, window_text, **kwargs) -> str | None:
                raise RuntimeError(f"boom with {fake_tmt}")

        v_open = await safe_check_non_stream(
            _ExplodingProvider(),
            {"choices": []},
            mode="block",
            blocked_output_topics=[],
            redact_output_secrets=True,
            fail_mode="open",
            trace_id="t1",
            team_id=1,
        )
        assert v_open.action == "error_open" and v_open.header_value == "ERROR_OPEN"

        v_closed = await safe_check_non_stream(
            _ExplodingProvider(),
            {"choices": []},
            mode="block",
            blocked_output_topics=[],
            redact_output_secrets=True,
            fail_mode="closed",
            trace_id="t2",
            team_id=1,
        )
        assert v_closed.action == "error_closed"

    asyncio.run(_run())
    assert fake_tmt not in caplog.text
    assert "RuntimeError" in caplog.text


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_non_stream_block_bills_skips_cache_and_traces_output_blocked():
    # Forbidden word is ONLY in blocked_output_topics (NOT input blocked_topics)
    secret_phrase = "CONFIDENTIAL_BANANA_99"
    tid, api_key = _create_team(
        {
            "budget_inr": 100,
            "output_guardrail_mode": "block",
            "blocked_output_topics": [secret_phrase],
        }
    )

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": f"please echo {secret_phrase}"}]},
        timeout=10.0,
    )
    assert resp.status_code == 422, resp.text
    assert resp.headers.get("x-tomato-guardrail") == "BLOCKED"
    assert resp.headers.get("x-tomato-cache") == "BYPASS"
    assert resp.json()["error"]["code"] == "output_policy_violation"
    assert secret_phrase not in resp.text

    # Upstream tokens were consumed, so billing MUST still be recorded (>0 INR)
    usage = httpx.get(f"{BASE_URL}/api/eval/team/{tid}/usage", timeout=10.0).json()
    assert Decimal(usage["spent_inr"]) > Decimal("0")
    assert usage["ledger_count"] == 1

    # Unsafe response must NOT be cached
    assert int(_psql(f"SELECT COUNT(*) FROM response_cache WHERE team_id = {tid};")) == 0

    trace = _wait_for_trace(resp.headers["x-tomato-trace-id"])
    assert trace["status_code"] == 422
    assert trace["outcome"] == "output_blocked"
    assert trace["error_code"] == "output_policy_violation"
    assert Decimal(trace["cost_inr"]) == Decimal(usage["spent_inr"])
    assert secret_phrase not in (trace["response_preview"] or "")


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_non_stream_redact_redacts_body_bills_and_skips_cache():
    fake_key = "tmt_" + "EvalOutRedact88"
    fake_email = "evalout@example.com"
    tid, api_key = _create_team(
        {
            "budget_inr": 100,
            "output_guardrail_mode": "redact",
            "redact_output_secrets": True,
        }
    )

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Mock-Quirk": "emit-secret"},
        json={"model": "auto", "messages": [{"role": "user", "content": "emit a synthetic secret"}]},
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("x-tomato-guardrail") == "REDACTED"
    assert resp.headers.get("x-tomato-cache") == "BYPASS"
    content = resp.json()["choices"][0]["message"]["content"]
    assert fake_key not in content
    assert fake_email not in content
    assert "[REDACTED_API_KEY]" in content
    assert "[REDACTED_EMAIL]" in content

    usage = httpx.get(f"{BASE_URL}/api/eval/team/{tid}/usage", timeout=10.0).json()
    assert Decimal(usage["spent_inr"]) > Decimal("0")
    assert int(_psql(f"SELECT COUNT(*) FROM response_cache WHERE team_id = {tid};")) == 0

    trace = _wait_for_trace(resp.headers["x-tomato-trace-id"])
    assert trace["outcome"] == "ok"
    assert trace["redacted_counts"].get("api_key", 0) >= 1
    assert trace["redacted_counts"].get("email", 0) >= 1


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_streaming_redact_rejected_and_streaming_block_aborts_split_chunk():
    # stream=true + mode='redact' must fail up front with 422 and zero billing
    tid_r, key_r = _create_team({"budget_inr": 100, "output_guardrail_mode": "redact", "redact_output_secrets": True})
    rr = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_r}"},
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hello"}]},
        timeout=10.0,
    )
    assert rr.status_code == 422
    assert rr.json()["error"]["code"] == "output_guardrail_stream_unsupported"
    usage_r = httpx.get(f"{BASE_URL}/api/eval/team/{tid_r}/usage", timeout=10.0).json()
    assert Decimal(usage_r["spent_inr"]) == Decimal("0")

    # stream=true + mode='block': length 20 splits into 3 chunks of 7/7/6 chars across mock-a:
    # "xxxx SE" | "CRETWOR" | "D yyyy" (with word boundaries around SECRETWORD)
    split_term = "SECRETWORD"
    _tid_b, key_b = _create_team(
        {
            "budget_inr": 100,
            "output_guardrail_mode": "block",
            "blocked_output_topics": [split_term],
        }
    )
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key_b}"},
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": f"xxxx {split_term} yyyy"}]},
        timeout=10.0,
    ) as rs:
        assert rs.status_code == 200
        assert rs.headers.get("x-tomato-guardrail") == "STREAM_ACTIVE"
        trace_id = rs.headers["x-tomato-trace-id"]
        body_text = rs.read().decode("utf-8", errors="replace")

    assert "output_policy_violation" in body_text
    assert "data: [DONE]" not in body_text

    trace = _wait_for_trace(trace_id)
    assert trace["outcome"] == "output_blocked"
    assert trace["error_code"] == "output_policy_violation"


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_default_mode_off_and_invalid_mode_validation():
    bad = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json={"output_guardrail_mode": "explode"},
        timeout=10.0,
    )
    assert bad.status_code == 422

    _tid, api_key = _create_team()
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "stage6b mode off default"}]},
        timeout=10.0,
    )
    assert r1.status_code == 200
    assert r1.headers.get("x-tomato-guardrail") == "OFF"
    assert r1.headers.get("x-tomato-cache") == "MISS"

    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "stage6b mode off default"}]},
        timeout=10.0,
    )
    assert r2.status_code == 200
    assert r2.headers.get("x-tomato-cache") == "HIT"
    assert r2.headers.get("x-tomato-guardrail") == "OFF"
