"""Regression tests for the four targeted fixes:
1. Global daily eval budget cap enforced on every gateway request from eval teams
2. Atomic budget reservation/settlement/release across parallel requests, errors, disconnects, and cache hits
3. Gemini skip_thought_signature_validator placeholder only when missing (never overwrites real signature)
4. Numeric phone values in tool_calls JSON args + Indian phone formats (without redacting order IDs),
   and mock_provider inspector must not share the same blind spots
"""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from starlette.requests import Request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))

from app.adapters.openai_compat import OpenAICompatibleAdapter  # noqa: E402
from mock_provider.app.main import _inspect_headers  # noqa: E402
from shared.providers import ProviderConfig  # noqa: E402
from shared.redaction import redact_messages  # noqa: E402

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


def _fake_inspect_request() -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"x-mock-inspect", b"true")],
    }
    return Request(scope)


def test_global_daily_cap_enforced_in_gateway_for_existing_eval_teams():
    # Pre-create two eval teams BEFORE the global daily cap is hit
    tid1, _key1 = _create_team({"budget_inr": 100, "rpm": 30})
    _tid2, key2 = _create_team({"budget_inr": 100, "rpm": 30})
    marker_trace = f"gw-daily-cap-{tid1}-{int(time.time() * 1000)}"
    try:
        _psql(
            f"""
            INSERT INTO usage_ledger (
                trace_id, team_id, provider, model_id,
                prompt_tokens, visible_completion_tokens, reasoning_tokens, billable_output_tokens,
                cost_usd, cost_inr
            )
            VALUES ('{marker_trace}', {tid1}, 'mock-a', 'mock-a-model', 1, 1, 0, 1, 5.0, 500.0);
            """
        )
        # Team 2 still has full team budget (100 INR), yet gateway MUST reject due to global daily eval cap
        resp = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key2}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "should be blocked by daily cap"}]},
            timeout=10.0,
        )
        assert resp.status_code == 429, f"expected 429, got {resp.status_code}: {resp.text}"
        assert resp.headers.get("x-should-retry") == "false"
        assert resp.json()["error"]["code"] == "eval_daily_cap_exceeded"
    finally:
        _psql(f"DELETE FROM usage_ledger WHERE trace_id = '{marker_trace}';")


def test_atomic_budget_reservation_blocks_parallel_overspend_and_releases(_seed_mock_prices):
    # mock-a-model is $1/$2 per 1M, USD_TO_INR=92.74.
    # With max_tokens=1000, reservation ~= (10*1 + 1000*2)/1e6 * 92.74 ~= 0.1864 INR.
    # With budget_inr=0.25, at most 1 concurrent request can be reserved at a time.
    tid, api_key = _create_team({"budget_inr": 0.25, "rpm": 60})

    def _call(idx: int) -> tuple[int, dict]:
        r = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Mock-Delay-Ms": "400",
                "X-Mock-Thinking-Tokens": "1000",
                "X-Tomato-Cache-Control": "no-cache",
            },
            json={
                "model": "auto",
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": f"parallel budget req {idx}"}],
            },
            timeout=15.0,
        )
        return r.status_code, r.json()

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_call, range(12)))

    ok_count = sum(1 for code, _ in results if code == 200)
    rejected = [body for code, body in results if code == 429]
    assert ok_count == 1, f"expected exactly 1 admitted request, got {ok_count}: {[c for c, _ in results]}"
    assert len(rejected) == 11, f"expected 11 budget rejections, got {len(rejected)}"
    assert all(b["error"]["code"] == "budget_exceeded" for b in rejected)

    reserved_after = Decimal(_psql(f"SELECT reserved_inr FROM teams WHERE id = {tid};"))
    assert reserved_after == Decimal("0"), f"leaked reservation: {reserved_after}"

    # Verify release on error, cache hit, and client disconnect on a fresh team
    tid2, key2 = _create_team({"budget_inr": 10, "rpm": 60})

    # 1) Upstream failure releases reservation
    r_err = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key2}", "X-Mock-Fail-Map": "mock-a=503,mock-b=503"},
        json={"model": "auto", "max_tokens": 500, "messages": [{"role": "user", "content": "fail release"}]},
        timeout=15.0,
    )
    assert r_err.status_code == 502
    assert Decimal(_psql(f"SELECT reserved_inr FROM teams WHERE id = {tid2};")) == Decimal("0")

    # 2) Cache hit releases reservation
    cache_body = {"model": "auto", "max_tokens": 500, "messages": [{"role": "user", "content": "cache release test"}]}
    r_warm = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key2}"}, json=cache_body, timeout=10.0)
    assert r_warm.status_code == 200
    r_hit = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key2}"}, json=cache_body, timeout=10.0)
    assert r_hit.status_code == 200 and r_hit.headers.get("x-tomato-cache") == "HIT"
    assert Decimal(_psql(f"SELECT reserved_inr FROM teams WHERE id = {tid2};")) == Decimal("0")

    # 3) Client disconnect mid-stream releases reservation
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key2}", "X-Mock-Delay-Ms": "400"},
        json={"model": "auto", "stream": True, "max_tokens": 500, "messages": [{"role": "user", "content": "one two three four five six"}]},
        timeout=10.0,
    ) as stream_resp:
        assert stream_resp.status_code == 200
        for line in stream_resp.iter_lines():
            if line.startswith("data: "):
                break
    deadline = time.monotonic() + 3.0
    res_val = Decimal(_psql(f"SELECT reserved_inr FROM teams WHERE id = {tid2};"))
    while res_val != Decimal("0") and time.monotonic() < deadline:
        time.sleep(0.1)
        res_val = Decimal(_psql(f"SELECT reserved_inr FROM teams WHERE id = {tid2};"))
    assert res_val == Decimal("0"), f"leaked reservation after disconnect: {res_val}"


def test_gemini_missing_thought_signature_gets_placeholder_and_preserves_real():
    groq_cfg = ProviderConfig(
        name="groq",
        url="http://127.0.0.1:9/openai/v1",
        default_model="openai/gpt-oss-20b",
        models=("openai/gpt-oss-20b",),
        strip_tool_call_extra_content=True,
    )
    gemini_cfg = ProviderConfig(
        name="gemini",
        url="http://127.0.0.1:9/v1beta/openai",
        default_model="gemini-3.1-flash-lite",
        models=("gemini-3.1-flash-lite",),
        inject_missing_thought_signature=True,
    )
    groq_adapter = OpenAICompatibleAdapter(groq_cfg)
    gemini_adapter = OpenAICompatibleAdapter(gemini_cfg)

    payload = {
        "model": "auto",
        "messages": [
            {"role": "user", "content": "check both orders"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_from_groq",
                        "type": "function",
                        "function": {"name": "get_order", "arguments": '{"order_id":"ORD-1"}'},
                    },
                    {
                        "id": "call_from_gemini",
                        "type": "function",
                        "extra_content": {"google": {"thought_signature": "real-sig-xyz"}},
                        "function": {"name": "get_order", "arguments": '{"order_id":"ORD-2"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_from_groq", "content": '{"status":"shipped"}'},
            {"role": "tool", "tool_call_id": "call_from_gemini", "content": '{"status":"delivered"}'},
        ],
    }

    gemini_body = gemini_adapter.prepare_payload(payload, gemini_cfg.default_model)
    tc_missing = gemini_body["messages"][1]["tool_calls"][0]
    tc_real = gemini_body["messages"][1]["tool_calls"][1]
    assert tc_missing["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
    assert tc_real["extra_content"]["google"]["thought_signature"] == "real-sig-xyz"

    # Original payload must NEVER be mutated
    assert "extra_content" not in payload["messages"][1]["tool_calls"][0]
    assert payload["messages"][1]["tool_calls"][1]["extra_content"]["google"]["thought_signature"] == "real-sig-xyz"

    # Groq still strips thought signatures cleanly
    groq_body = groq_adapter.prepare_payload(gemini_body, groq_cfg.default_model)
    assert "extra_content" not in groq_body["messages"][1]["tool_calls"][0]
    assert "extra_content" not in groq_body["messages"][1]["tool_calls"][1]


def test_redaction_and_mock_inspector_cover_numeric_and_indian_phones_without_order_ids():
    messages = [
        {"role": "user", "content": "Check ORD-1042, ORD-9876543210, TOM-1042, and ref 123456789012345."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_num_phone",
                    "type": "function",
                    "function": {
                        "name": "lookup_contact",
                        "arguments": json.dumps(
                            {
                                "phone": 9876543210,
                                "order_id": 1234567890,
                                "alt_order_id": 2026122399,
                                "alt1": "98765 43210",
                                "alt2": "+91 98765-43210",
                                "alt3": "098765 43210",
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_num_phone", "content": "ok"},
        {"role": "user", "content": "Callbacks: 98765 43210, +91 98765-43210, 098765 43210. Order ORD-9876543210."},
    ]

    redacted_msgs, counts = redact_messages(messages)
    parsed_args = json.loads(redacted_msgs[1]["tool_calls"][0]["function"]["arguments"])
    assert parsed_args["phone"] == "[REDACTED_PHONE]"
    assert parsed_args["alt1"] == "[REDACTED_PHONE]"
    assert parsed_args["alt2"] == "[REDACTED_PHONE]"
    assert parsed_args["alt3"] == "[REDACTED_PHONE]"
    # Order IDs MUST remain intact
    assert parsed_args["order_id"] == 1234567890
    assert parsed_args["alt_order_id"] == 2026122399
    assert "ORD-1042" in redacted_msgs[0]["content"]
    assert "ORD-9876543210" in redacted_msgs[0]["content"]
    assert "TOM-1042" in redacted_msgs[0]["content"]
    assert "123456789012345" in redacted_msgs[0]["content"]
    assert "ORD-9876543210" in redacted_msgs[3]["content"]
    assert "98765 43210" not in redacted_msgs[3]["content"]
    assert "+91 98765-43210" not in redacted_msgs[3]["content"]
    assert "098765 43210" not in redacted_msgs[3]["content"]
    assert counts.get("phone", 0) == 7

    # Mock inspector MUST catch every blind spot directly (never return false negative)
    req = _fake_inspect_request()
    for unredacted_payload in [
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"function": {"name": "f", "arguments": '{"phone": 9876543210}'}}],
                }
            ]
        },
        {"messages": [{"role": "user", "content": "call 98765 43210"}]},
        {"messages": [{"role": "user", "content": "call +91 98765-43210"}]},
        {"messages": [{"role": "user", "content": "call 098765 43210"}]},
    ]:
        hdrs = _inspect_headers(unredacted_payload, req)
        assert hdrs["X-Mock-Saw-Unredacted-PII"] == "true", f"inspector missed {unredacted_payload}"

    clean_order_hdrs = _inspect_headers(
        {"messages": [{"role": "user", "content": "status of ORD-9876543210 and TOM-1042"}]},
        req,
    )
    assert clean_order_hdrs["X-Mock-Saw-Unredacted-PII"] == "false"

    # End-to-end check through gateway
    tid, api_key = _create_team({"budget_inr": 100})
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Mock-Inspect": "true"},
        json={"model": "auto", "messages": messages},
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("x-mock-saw-unredacted-pii") == "false"
    assert resp.headers.get("x-mock-saw-placeholder") == "true"
    assert resp.headers.get("x-tomato-cache") == "BYPASS"
    echo = resp.json()["choices"][0]["message"]["content"]
    assert "ORD-9876543210" in echo
    assert "[REDACTED_PHONE]" in echo
    assert int(_psql(f"SELECT COUNT(*) FROM response_cache WHERE team_id = {tid};")) == 0
