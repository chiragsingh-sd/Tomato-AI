"""Stage 5B offline tests: async Redis Streams traces + deterministic PII/secret redaction."""

import asyncio
from decimal import Decimal
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import pytest
from redis.exceptions import RedisError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))

from app.tracing import TraceEmitter  # noqa: E402
from shared.redaction import (  # noqa: E402
    build_preview,
    extract_prompt_text,
    extract_response_text,
    redact_text,
)

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")
STREAM_KEY = os.getenv("TRACES_STREAM_KEY", "tomato:traces")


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


def _redis(*args: str) -> str:
    return _compose("exec", "-T", "redis", "redis-cli", *args)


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
        traces = resp.json().get("traces", [])
        if traces:
            return traces[0]
        time.sleep(0.2)
    raise AssertionError(f"Trace {trace_id} did not arrive in request_traces within {timeout_s}s")


@pytest.fixture(autouse=True)
def _isolate_traces_cache_and_prices():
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


def test_redaction_patterns_ordering_luhn_boundaries_and_truncation():
    # Luhn-valid Visa test number: 4111 1111 1111 1111
    # Non-Luhn 16-digit order number: 4111 1111 1111 1112
    # Fake/synthetic markers only (no real keys)
    fake_bearer = "Bearer " + "fakeTokenVal987654"
    fake_tmt = "tmt_" + "synthetic12345"
    fake_gsk = "gsk_" + "synthetic987654"
    fake_sk = "sk-" + "synthetic987654"
    fake_aiza = "AIza" + "SyntheticDummyKey0000"
    fake_akia = "AKIA" + "1234567890ABCDEF"
    raw = (
        f"auth={fake_bearer} key1={fake_tmt} key2={fake_gsk} key3={fake_sk} "
        f"key4={fake_aiza} key5={fake_akia} email=alice@example.com "
        f"ssn=123-45-6789 pan=ABCDE1234F card=4111 1111 1111 1111 "
        f"nonluhn=4111111111111112 aadhaar=2345 6789 0123 phone=+91 9876543210 "
        f"longid=123456789012345678901234567890"
    )
    redacted, counts = redact_text(raw)
    for secret in [
        "fakeTokenVal987654",
        fake_tmt,
        fake_gsk,
        fake_sk,
        fake_aiza,
        fake_akia,
        "alice@example.com",
        "123-45-6789",
        "ABCDE1234F",
        "4111 1111 1111 1111",
        "2345 6789 0123",
        "9876543210",
    ]:
        assert secret not in redacted, f"Leaked: {secret}"
    # Boundary safety: non-Luhn digits and longer IDs stay untouched
    assert "4111111111111112" in redacted
    assert "123456789012345678901234567890" in redacted
    assert counts["bearer_token"] == 1
    assert counts["api_key"] == 5
    assert counts["email"] == 1
    assert counts["ssn"] == 1
    assert counts["pan"] == 1
    assert counts["card"] == 1
    assert counts["aadhaar"] == 1
    assert counts["phone"] == 1

    # Redact FIRST, then truncate: secret starting before max_chars must not leak partial prefix
    prefix_secret = "hello " + fake_tmt
    preview, pcounts = build_preview(prefix_secret, include_previews=True, max_chars=12)
    assert preview is not None
    assert "tmt_" not in preview
    assert pcounts["api_key"] == 1

    # include_previews=False returns None
    none_preview, none_counts = build_preview("alice@example.com", include_previews=False, max_chars=240)
    assert none_preview is None and none_counts == {}

    # content: None and tool_calls handled cleanly
    pt = extract_prompt_text(
        [{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "lookup"}}]}]
    )
    assert "lookup" in pt
    rt = extract_response_text(
        {"choices": [{"message": {"content": None, "tool_calls": [{"function": {"name": "fn", "arguments": "{}"}}]}}]}
    )
    assert "fn({})" in rt


def test_non_stream_trace_matches_ledger_and_cache_hits_cost_zero():
    tid, api_key = _create_team({"budget_inr": 100})
    msg = [{"role": "user", "content": "stage5b trace billing check message"}]

    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": msg},
        timeout=10.0,
    )
    assert r1.status_code == 200
    trace_id_1 = r1.headers["x-tomato-trace-id"]
    t1 = _wait_for_trace(trace_id_1)
    assert t1["team_id"] == tid
    assert t1["status_code"] == 200
    assert t1["outcome"] == "ok"
    assert t1["provider"] == "mock-a"
    assert t1["model_id"] == "mock-a-model"
    assert t1["cache_status"] == "MISS"
    assert t1["fallback_used"] is False
    assert t1["prompt_tokens"] > 0
    assert t1["billable_output_tokens"] > 0
    assert Decimal(t1["cost_inr"]) > Decimal("0")

    usage = httpx.get(f"{BASE_URL}/api/eval/team/{tid}/usage", timeout=10.0).json()
    assert Decimal(t1["cost_inr"]) == Decimal(usage["spent_inr"])

    # Exact cache HIT
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": msg},
        timeout=10.0,
    )
    assert r2.status_code == 200 and r2.headers["x-tomato-cache"] == "HIT"
    t2 = _wait_for_trace(r2.headers["x-tomato-trace-id"])
    assert t2["outcome"] == "cache_hit"
    assert t2["cache_status"] == "HIT"
    assert Decimal(t2["cost_inr"]) == Decimal("0")

    # Semantic cache HIT
    r3 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "STAGE5B trace billing check message!"}]},
        timeout=10.0,
    )
    assert r3.status_code == 200 and r3.headers["x-tomato-cache"] == "HIT_SEMANTIC"
    t3 = _wait_for_trace(r3.headers["x-tomato-trace-id"])
    assert t3["outcome"] == "cache_hit_semantic"
    assert t3["cache_status"] == "HIT_SEMANTIC"
    assert Decimal(t3["cost_inr"]) == Decimal("0")


def test_fallback_and_streaming_outcomes_emit_traces():
    _tid, api_key = _create_team()

    # Fallback on 503
    rf = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Mock-Fail-Map": "mock-a=503"},
        json={"model": "auto", "messages": [{"role": "user", "content": "stage5b fallback trace"}]},
        timeout=10.0,
    )
    assert rf.status_code == 200
    tf = _wait_for_trace(rf.headers["x-tomato-trace-id"])
    assert tf["fallback_used"] is True
    assert tf["provider"] == "mock-b"
    assert "mock-a:503" in tf["attempts"]

    # Normal stream
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "stage5b stream ok"}]},
        timeout=10.0,
    ) as rs:
        assert rs.status_code == 200
        stream_tid = rs.headers["x-tomato-trace-id"]
        _ = rs.read()
    ts = _wait_for_trace(stream_tid)
    assert ts["is_stream"] is True
    assert ts["outcome"] == "stream_ok"
    assert ts["response_preview"] is not None

    # Mid-stream drop
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Mock-Fail-Map": "mock-a=drop-mid-stream"},
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "stage5b mid drop"}]},
        timeout=10.0,
    ) as rm:
        assert rm.status_code == 200
        drop_tid = rm.headers["x-tomato-trace-id"]
        _ = rm.read()
    td = _wait_for_trace(drop_tid)
    assert td["outcome"] == "stream_interrupted"
    assert td["error_code"] == "upstream_stream_interrupted"

    # Client disconnect mid-stream
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Mock-Delay-Ms": "350"},
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "stage5b disconnect early test"}]},
        timeout=10.0,
    ) as rc:
        assert rc.status_code == 200
        disc_tid = rc.headers["x-tomato-trace-id"]
        for _chunk in rc.iter_lines():
            break
    tdisc = _wait_for_trace(disc_tid)
    assert tdisc["is_stream"] is True
    assert tdisc["outcome"] in ("stream_disconnected", "stream_ok")


def test_preflight_rejections_emit_traces_and_unredacted_matching_still_works():
    # RPM rejection
    _tid1, key1 = _create_team({"rpm": 1})
    ok = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key1}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "rpm ok first"}]},
        timeout=10.0,
    )
    assert ok.status_code == 200
    r429 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key1}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "rpm blocked second"}]},
        timeout=10.0,
    )
    assert r429.status_code == 429
    t429 = _wait_for_trace(r429.headers["x-tomato-trace-id"])
    assert t429["status_code"] == 429 and t429["outcome"] == "rpm_limited"
    assert Decimal(t429["cost_inr"]) == Decimal("0")

    # blocked_topics matches unredacted text (e.g. a phone/email topic string isn't broken by redaction)
    _tid2, key2 = _create_team({"blocked_topics": ["alice@example.com"]})
    r400 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key2}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "please contact alice@example.com now"}]},
        timeout=10.0,
    )
    assert r400.status_code == 400
    t400 = _wait_for_trace(r400.headers["x-tomato-trace-id"])
    assert t400["status_code"] == 400 and t400["outcome"] == "blocked_topic"
    assert "alice@example.com" not in (t400["prompt_preview"] or "")
    assert "[REDACTED_EMAIL]" in (t400["prompt_preview"] or "")

    # budget_exceeded (429 with x-should-retry: false)
    _tid3, key3 = _create_team({"budget_inr": 0})
    r429b = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key3}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "budget zero prompt"}]},
        timeout=10.0,
    )
    assert r429b.status_code == 429
    assert r429b.headers.get("x-should-retry") == "false"
    t429b = _wait_for_trace(r429b.headers["x-tomato-trace-id"])
    assert t429b["status_code"] == 429 and t429b["outcome"] == "budget_exceeded"
    assert Decimal(t429b["cost_inr"]) == Decimal("0")


def test_zero_pii_in_request_traces_and_redis_xrange():
    _tid, api_key = _create_team()
    synthetic_secret = "tmt_" + "LeakProofMarker99"
    synthetic_email = "leakcheck5b@example.com"
    synthetic_phone = "+91 9876543210"
    synthetic_card = "4111 1111 1111 1111"
    synthetic_ssn = "123-45-6789"
    synthetic_pan = "ABCDE1234F"
    synthetic_aadhaar = "2345 6789 0123"
    prompt = (
        f"email {synthetic_email} phone {synthetic_phone} card {synthetic_card} "
        f"key {synthetic_secret} ssn {synthetic_ssn} pan {synthetic_pan} aadhaar {synthetic_aadhaar}"
    )

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": prompt}]},
        timeout=10.0,
    )
    assert resp.status_code == 200
    trace_id = resp.headers["x-tomato-trace-id"]
    trace = _wait_for_trace(trace_id)

    for needle in [
        synthetic_secret,
        synthetic_email,
        "9876543210",
        synthetic_card,
        synthetic_ssn,
        synthetic_pan,
        synthetic_aadhaar,
    ]:
        assert needle not in (trace["prompt_preview"] or "")
        assert needle not in (trace["response_preview"] or "")

    assert trace["redacted_counts"].get("api_key", 0) >= 1
    assert trace["redacted_counts"].get("email", 0) >= 1
    assert trace["redacted_counts"].get("phone", 0) >= 1
    assert trace["redacted_counts"].get("card", 0) >= 1

    # Also verify raw Redis Stream entries contain zero raw PII/secrets
    xrange_out = _redis("XRANGE", STREAM_KEY, "-", "+", "COUNT", "200")
    for needle in [
        synthetic_secret,
        synthetic_email,
        "9876543210",
        synthetic_card,
        synthetic_ssn,
        synthetic_pan,
        synthetic_aadhaar,
    ]:
        assert needle not in xrange_out


def test_idempotent_duplicate_trace_id_and_poison_pill_recovery():
    dup_id = f"dup-{uuid.uuid4()}"
    event = json.dumps(
        {
            "trace_id": dup_id,
            "team_id": None,
            "status_code": 200,
            "outcome": "ok",
            "cache_status": "MISS",
            "fallback_used": False,
            "attempts": "mock-a:200",
            "is_stream": False,
            "latency_ms": 12,
            "prompt_tokens": 1,
            "billable_output_tokens": 1,
            "cost_inr": "0",
            "redacted_counts": {},
        }
    )
    _redis("XADD", STREAM_KEY, "*", "payload", event)
    _redis("XADD", STREAM_KEY, "*", "payload", event)
    # Malformed poison pill
    _redis("XADD", STREAM_KEY, "*", "payload", "{not-valid-json")

    _wait_for_trace(dup_id)
    # Post a canary trace AFTER the poison pill to prove worker kept consuming
    canary_id = f"canary-{uuid.uuid4()}"
    canary = json.dumps(
        {
            "trace_id": canary_id,
            "team_id": None,
            "status_code": 200,
            "outcome": "ok",
            "cache_status": "MISS",
            "fallback_used": False,
            "attempts": "mock-a:200",
            "is_stream": False,
            "latency_ms": 5,
            "prompt_tokens": 1,
            "billable_output_tokens": 1,
            "cost_inr": "0",
            "redacted_counts": {},
        }
    )
    _redis("XADD", STREAM_KEY, "*", "payload", canary)
    _wait_for_trace(canary_id)

    count = int(_psql(f"SELECT COUNT(*) FROM request_traces WHERE trace_id = '{dup_id}';"))
    assert count == 1


def test_trace_emitter_fail_open_and_worker_retry_cap_unit():
    class _BrokenRedis:
        async def xadd(self, *args, **kwargs):
            raise RedisError("redis down")

    async def _run():
        emitter = TraceEmitter(_BrokenRedis(), enabled=True)
        await emitter.emit_trace(
            trace_id="fail-open-1",
            team_id=1,
            status_code=200,
            outcome="ok",
            raw_prompt="alice@example.com",
        )

    asyncio.run(_run())

    # Worker max_deliveries unit check executed inside trace-worker container (has asyncpg installed)
    script = """
import asyncio, json
from app import main as worker_main

class FakeRedis:
    def __init__(self):
        self.acked = []
    async def xpending_range(self, *args, **kwargs):
        return [{"times_delivered": 5}]
    async def xack(self, stream, group, msg_id):
        self.acked.append(msg_id)

async def fail_insert(_pool, _row):
    raise RuntimeError("db permanently rejects")

async def run():
    fake = FakeRedis()
    worker_main.insert_trace = fail_insert
    payload = json.dumps({"trace_id": "cap-1", "team_id": None, "status_code": 200, "outcome": "ok"})
    status = await worker_main.process_entry(
        fake, None, "tomato:traces", "trace-writers", "1-0", {"payload": payload}, max_deliveries=5
    )
    assert status == "dropped_max_retries", status
    assert fake.acked == ["1-0"], fake.acked
    print("OK")

asyncio.run(run())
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
            "trace-worker",
            "python",
            "-",
        ],
        input=script,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "OK"


@pytest.mark.skipif(
    os.getenv("TEST_HOOKS_DISABLED") != "1",
    reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1",
)
def test_eval_traces_endpoints_return_404_when_disabled():
    assert httpx.get(f"{BASE_URL}/api/eval/traces", timeout=10.0).status_code == 404
    assert httpx.delete(f"{BASE_URL}/api/eval/traces", timeout=10.0).status_code == 404
