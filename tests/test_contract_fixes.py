"""Contract-fix tests against the official brief:
- X-Tomato-Chaos: fail-provider=<name> (falls back even on single-provider model/policy,
  skips cache, never trips shared CB, never consumes half-open probe, works with real providers)
- Budget exhaustion returns HTTP 429 with code=budget_exceeded and x-should-retry: false
- Both eval hooks match exact brief contract (POST /api/eval/team returns 200 with defaults/caps/daily cap)
- PII redaction runs BEFORE leaving gateway (provider, cache, embeddings, logs, traces see placeholders only)
- Per-key RPM enforcement (not per-team)
- Tool-call thought signatures stripped for Groq without mutating payload, preserved for Gemini takeover
"""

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

from app.adapters.openai_compat import OpenAICompatibleAdapter  # noqa: E402
from app.routing import parse_chaos_fail_providers  # noqa: E402
from shared.keys import generate_api_key  # noqa: E402
from shared.providers import ProviderConfig, parse_providers  # noqa: E402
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


def _redis(*args: str) -> str:
    return _compose("exec", "-T", "redis", "redis-cli", *args)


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

    # POST /api/eval/team returns HTTP 200 and accepts optional {"rpm", "budget_inr", "blocked_topics"}
    t1 = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    assert t1.status_code == 200 and isinstance(t1.json().get("api_key"), str)

    t2 = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json={"rpm": 10, "budget_inr": 50, "blocked_topics": ["secret"]},
        timeout=10.0,
    )
    assert t2.status_code == 200 and isinstance(t2.json().get("api_key"), str)


def test_eval_hook_defaults_caps_and_global_daily_cap():
    # Defaults applied when body is omitted
    t_def = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    assert t_def.status_code == 200, t_def.text
    tid = int(t_def.json()["team_id"])
    row = _psql(f"SELECT rpm, budget_inr, is_eval FROM teams WHERE id = {tid};")
    assert row == "30|10.00|t", f"unexpected defaults row: {row}"

    # Exceeding max rpm or max budget_inr returns 422
    over_rpm = httpx.post(f"{BASE_URL}/api/eval/team", json={"rpm": 121}, timeout=10.0)
    assert over_rpm.status_code == 422, over_rpm.text
    assert "input" not in over_rpm.text

    over_budget = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 100.01}, timeout=10.0)
    assert over_budget.status_code == 422, over_budget.text
    assert "input" not in over_budget.text

    # Global daily INR cap across eval teams blocks new team creation with 429
    marker_trace = f"eval-daily-cap-test-{tid}"
    try:
        _psql(
            f"""
            INSERT INTO usage_ledger (
                trace_id, team_id, provider, model_id,
                prompt_tokens, visible_completion_tokens, reasoning_tokens, billable_output_tokens,
                cost_usd, cost_inr
            )
            VALUES ('{marker_trace}', {tid}, 'mock-a', 'mock-a-model', 1, 1, 0, 1, 5.0, 500.0);
            """
        )
        blocked = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
        assert blocked.status_code == 429, blocked.text
        assert blocked.headers.get("x-should-retry") == "false"
        assert blocked.json().get("code") == "eval_daily_cap_exceeded"
    finally:
        _psql(f"DELETE FROM usage_ledger WHERE trace_id = '{marker_trace}';")


def test_pii_redacted_before_provider_and_never_cached():
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 100}, timeout=10.0)
    assert t.status_code == 200
    tid = int(t.json()["team_id"])
    api_key = t.json()["api_key"]

    fake_email = "beforeprovider@example.com"
    fake_phone = "+91 9876543210"
    fake_pan = "ABCDE1234F"
    fake_aadhaar = "2345 6789 0123"
    fake_key = "tmt_" + "BeforeProviderKey99"

    # Put PII across user message, assistant tool_calls arguments, AND tool result message
    messages = [
        {"role": "user", "content": f"contact {fake_email}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_pii_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_customer",
                        "arguments": json.dumps({"phone": fake_phone, "pan": fake_pan}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_pii_1",
            "content": f"aadhaar={fake_aadhaar} key={fake_key}",
        },
        {"role": "user", "content": f"echo {fake_email} phone {fake_phone} pan {fake_pan}"},
    ]

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Mock-Inspect": "true"},
        json={"model": "auto", "messages": messages},
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    # Direct proof from mock_provider on what ACTUALLY arrived over the wire
    assert resp.headers.get("x-mock-saw-unredacted-pii") == "false"
    assert resp.headers.get("x-mock-saw-placeholder") == "true"
    assert resp.headers.get("x-tomato-cache") == "BYPASS"

    echo = resp.json()["choices"][0]["message"]["content"]
    for raw_val in (fake_email, "9876543210", fake_pan, fake_aadhaar, fake_key):
        assert raw_val not in echo
    assert "[REDACTED_EMAIL]" in echo
    assert "[REDACTED_PHONE]" in echo
    assert "[REDACTED_PAN]" in echo

    # Requests where anything was redacted must NEVER be stored in response_cache
    assert int(_psql(f"SELECT COUNT(*) FROM response_cache WHERE team_id = {tid};")) == 0

    # Unit check confirming JSON structure in tool_calls arguments stays valid after redaction
    redacted_msgs, counts = redact_messages(messages)
    parsed_args = json.loads(redacted_msgs[1]["tool_calls"][0]["function"]["arguments"])
    assert parsed_args == {"phone": "[REDACTED_PHONE]", "pan": "[REDACTED_PAN]"}
    assert "[REDACTED_AADHAAR]" in redacted_msgs[2]["content"]
    assert "[REDACTED_API_KEY]" in redacted_msgs[2]["content"]
    assert counts.get("email", 0) >= 1
    assert counts.get("phone", 0) >= 1
    assert counts.get("pan", 0) >= 1
    assert counts.get("aadhaar", 0) >= 1
    assert counts.get("api_key", 0) >= 1


def test_rpm_is_per_key_not_per_team():
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"rpm": 1, "budget_inr": 100}, timeout=10.0)
    assert t.status_code == 200, t.text
    tid = int(t.json()["team_id"])
    key1 = t.json()["api_key"]

    # Insert a second API key for the SAME team directly in Postgres
    key2, key2_prefix, key2_hash = generate_api_key()
    _psql(
        f"INSERT INTO api_keys (team_id, key_prefix, key_hash) VALUES ({tid}, '{key2_prefix}', '{key2_hash}');"
    )

    body = {"model": "auto", "messages": [{"role": "user", "content": "per key rpm check"}]}
    r1a = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key1}"}, json=body, timeout=10.0)
    assert r1a.status_code == 200, r1a.text

    r1b = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key1}"}, json=body, timeout=10.0)
    assert r1b.status_code == 429, r1b.text
    assert r1b.json()["error"]["code"] == "rate_limit_exceeded"

    # Key 2 on the SAME team must still have its own independent RPM bucket
    r2a = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key2}"}, json=body, timeout=10.0)
    assert r2a.status_code == 200, r2a.text

    r2b = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {key2}"}, json=body, timeout=10.0)
    assert r2b.status_code == 429, r2b.text


def test_chaos_header_falls_back_skips_cache_and_never_trips_cb():
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 100}, timeout=10.0)
    assert t.status_code == 200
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


def test_chaos_falls_back_on_single_provider_model_and_policy():
    policy_name = "only_mock_a_chaos_test"
    p_resp = httpx.put(
        f"{BASE_URL}/api/eval/policy",
        json={
            "name": policy_name,
            "candidates": [{"provider": "mock-a", "model": "mock-a-model"}],
            "description": "Single-provider policy for chaos fallback test",
        },
        timeout=10.0,
    )
    assert p_resp.status_code == 200, p_resp.text

    t = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json={"budget_inr": 100, "routing_policy": policy_name},
        timeout=10.0,
    )
    assert t.status_code == 200, t.text
    api_key = t.json()["api_key"]

    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Chaos": "fail-provider=mock-a"},
        json={"model": "mock-a-model", "messages": [{"role": "user", "content": "single provider chaos"}]},
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("x-tomato-provider") == "mock-b"
    assert resp.headers.get("x-tomato-fallback") == "true"
    assert "mock-a:chaos_fail" in (resp.headers.get("x-tomato-attempts") or "")


def test_chaos_skip_does_not_consume_half_open_probe():
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 100}, timeout=10.0)
    assert t.status_code == 200, t.text
    api_key = t.json()["api_key"]

    # Trip mock-a CB to open (threshold=3, max_retries=1, recovery=2s in docker-compose.mock.yml)
    for _ in range(3):
        r = httpx.post(
            f"{BASE_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Mock-Fail-Map": "mock-a=503",
                "X-Tomato-Allow-Fallback": "false",
            },
            json={"model": "auto", "messages": [{"role": "user", "content": "trip cb"}]},
            timeout=10.0,
        )
        assert r.status_code in (502, 503)
        st = httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0).json()["providers"]["mock-a"]["state"]
        if st == "open":
            break

    assert httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0).json()["providers"]["mock-a"]["state"] == "open"
    time.sleep(2.3)
    assert httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0).json()["providers"]["mock-a"]["state"] == "half_open"

    # Chaos skip must NOT acquire cb:mock-a:probe
    chaos = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Chaos": "fail-provider=mock-a"},
        json={"model": "auto", "messages": [{"role": "user", "content": "chaos during half open"}]},
        timeout=10.0,
    )
    assert chaos.status_code == 200, chaos.text
    assert chaos.headers.get("x-tomato-provider") == "mock-b"
    assert _redis("EXISTS", "cb:mock-a:probe") == "0"
    assert httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0).json()["providers"]["mock-a"]["state"] == "half_open"

    # Next normal requests consume half-open probes (CB_HALF_OPEN_SUCCESS_THRESHOLD=2) and close the breaker
    probe = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "real probe after chaos"}]},
        timeout=10.0,
    )
    assert probe.status_code == 200, probe.text
    assert probe.headers.get("x-tomato-provider") == "mock-a"
    assert httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0).json()["providers"]["mock-a"]["state"] == "half_open"

    probe2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "second probe to close breaker"}]},
        timeout=10.0,
    )
    assert probe2.status_code == 200, probe2.text
    assert probe2.headers.get("x-tomato-provider") == "mock-a"
    assert httpx.get(f"{BASE_URL}/api/eval/providers/health", timeout=10.0).json()["providers"]["mock-a"]["state"] == "closed"


def test_thought_signatures_stripped_for_groq_preserved_for_gemini():
    # Strict boolean validation in shared/providers.py
    with pytest.raises(ValueError):
        parse_providers(
            json.dumps([{"name": "bad", "url": "http://example.com/v1", "strip_tool_call_extra_content": "true"}])
        )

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
        strip_tool_call_extra_content=False,
    )
    groq_adapter = OpenAICompatibleAdapter(groq_cfg)
    gemini_adapter = OpenAICompatibleAdapter(gemini_cfg)

    payload = {
        "model": "auto",
        "messages": [
            {"role": "user", "content": "find my order"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_sig_1",
                        "type": "function",
                        "extra_content": {"google": {"thought_signature": "sig-abc-123"}},
                        "thought_signature": "sig-top-level",
                        "function": {"name": "get_order", "arguments": '{"id":"ORD-1"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_sig_1", "content": '{"status":"delivered"}'},
        ],
    }

    groq_body = groq_adapter.prepare_payload(payload, groq_cfg.default_model)
    groq_tc = groq_body["messages"][1]["tool_calls"][0]
    assert "extra_content" not in groq_tc
    assert "thought_signature" not in groq_tc

    # Original payload must NEVER be mutated so Gemini takeover still receives intact thought signatures
    orig_tc = payload["messages"][1]["tool_calls"][0]
    assert orig_tc["extra_content"]["google"]["thought_signature"] == "sig-abc-123"
    assert orig_tc["thought_signature"] == "sig-top-level"

    gemini_body = gemini_adapter.prepare_payload(payload, gemini_cfg.default_model)
    gemini_tc = gemini_body["messages"][1]["tool_calls"][0]
    assert gemini_tc["extra_content"]["google"]["thought_signature"] == "sig-abc-123"
    assert gemini_tc["thought_signature"] == "sig-top-level"

    # End-to-end takeover via chaos: mock-b receives intact extra_content/thought_signature
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 100}, timeout=10.0)
    assert t.status_code == 200, t.text
    api_key = t.json()["api_key"]
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Chaos": "fail-provider=mock-a",
            "X-Mock-Inspect": "true",
        },
        json=payload,
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("x-tomato-provider") == "mock-b"
    assert resp.headers.get("x-mock-saw-thought-signature") == "true"


def test_budget_exhaustion_returns_429_with_x_should_retry_false():
    t = httpx.post(f"{BASE_URL}/api/eval/team", json={"budget_inr": 0}, timeout=10.0)
    assert t.status_code == 200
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
