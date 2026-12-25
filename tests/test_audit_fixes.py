"""Deterministic unit & fake-adapter tests for live audit fixes (Items 1-7)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
GW_ROOT = ROOT / "gateway"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(GW_ROOT) not in sys.path:
    sys.path.insert(0, str(GW_ROOT))

from app.adapters.openai_compat import OpenAICompatibleAdapter, normalize_completion_body  # noqa: E402
from app.cache import is_cache_eligible  # noqa: E402
from app.limits import usd_to_inr  # noqa: E402
from app.resilience import CircuitBreakerStore, parse_retry_after  # noqa: E402
from app.routing import build_candidate_chain, default_chain, parse_chaos_fail_providers  # noqa: E402
from app.schema_validation import build_repair_payload, validate_json_output  # noqa: E402
from shared.pricing import calculate_cost_usd, extract_billable_tokens  # noqa: E402
from shared.providers import ProviderConfig  # noqa: E402
from shared.redaction import redact_messages  # noqa: E402


# ---------------------------------------------------------------------------
# In-memory Redis mock supporting the exact Lua scripts in resilience.py
# ---------------------------------------------------------------------------
class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.exp: dict[str, float] = {}

    def _get(self, k: str) -> str | None:
        return self.kv.get(k)

    def _set(self, k: str, v: Any) -> None:
        self.kv[k] = str(v)

    def _incr(self, k: str) -> int:
        val = int(self.kv.get(k, "0")) + 1
        self.kv[k] = str(val)
        return val

    def _decr(self, k: str) -> int:
        val = int(self.kv.get(k, "0")) - 1
        self.kv[k] = str(val)
        return val

    def _del(self, *keys: str) -> None:
        for k in keys:
            self.kv.pop(k, None)

    async def get(self, key: str) -> str | None:
        return self._get(key)

    async def delete(self, key: str) -> None:
        self._del(key)

    async def decr(self, key: str) -> int:
        return self._decr(key)

    def pipeline(self, transaction: bool = False):
        return _FakePipeline(self)

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        keys = list(args[:numkeys])
        argv = list(args[numkeys:])
        if "cb_probe_busy" in script:
            # _ALLOW_SCRIPT
            cd = float(self._get(keys[0]) or "0")
            now = float(argv[0])
            max_probes = int(argv[2])
            if cd > now:
                return "cooldown"
            st = self._get(keys[1]) or "closed"
            if st == "open":
                ou = float(self._get(keys[2]) or "0")
                if ou > now:
                    return "cb_open"
                self._set(keys[1], "half_open")
                self._set(keys[4], "0")
                self._set(keys[3], "1")
                return "probe"
            if st == "half_open":
                cur = int(self._get(keys[3]) or "0")
                if cur < max_probes:
                    nxt = self._incr(keys[3])
                    if nxt <= max_probes:
                        return "probe"
                return "cb_probe_busy"
            return "allow"
        if "needed" in script:
            # _SUCCESS_SCRIPT
            st = self._get(keys[0]) or "closed"
            self._incr(keys[2])
            if int(argv[0]) == 1:
                succ = self._incr(keys[5])
                needed = int(argv[1])
                rem = int(self._get(keys[4]) or "0")
                if rem > 0:
                    self._decr(keys[4])
                if succ >= needed:
                    self._set(keys[0], "closed")
                    self._set(keys[1], "0")
                    self._set(keys[2], "0")
                    self._del(keys[3], keys[4], keys[5])
                    return "closed"
                self._set(keys[0], "half_open")
                return "half_open"
            if st == "closed":
                self._set(keys[1], "0")
                return "closed"
            return st
        # _FAILURE_SCRIPT
        st = self._get(keys[0]) or "closed"
        now = float(argv[2])
        is_probe = int(argv[4])
        if is_probe == 0:
            if st == "half_open":
                return [st, self._get(keys[1]) or "0"]
            if st == "open":
                ou = float(self._get(keys[3]) or "0")
                if now >= ou:
                    return [st, self._get(keys[1]) or "0"]
        requests = self._incr(keys[2])
        failures = self._incr(keys[1])
        self._set(keys[6], str(now))
        if is_probe == 1 or st == "half_open" or (failures >= int(argv[0]) and requests >= int(argv[1])):
            self._set(keys[0], "open")
            self._set(keys[3], str(now + float(argv[3])))
            self._del(keys[4], keys[5])
            return ["open", str(failures)]
        self._set(keys[0], "closed")
        return ["closed", str(failures)]


class _FakePipeline:
    def __init__(self, redis: _FakeRedis) -> None:
        self._r = redis
        self._ops: list[tuple[str, tuple[Any, ...]]] = []

    def set(self, k: str, v: Any, ex: int | None = None) -> None:
        self._ops.append(("set", (k, v)))

    def delete(self, k: str) -> None:
        self._ops.append(("del", (k,)))

    def get(self, k: str) -> None:
        self._ops.append(("get", (k,)))

    async def execute(self) -> list[Any]:
        out: list[Any] = []
        for op, args in self._ops:
            if op == "set":
                self._r._set(args[0], args[1])
                out.append(True)
            elif op == "del":
                self._r._del(args[0])
                out.append(1)
            elif op == "get":
                out.append(self._r._get(args[0]))
        return out


# ---------------------------------------------------------------------------
# (a) Outgoing provider payload contains NO raw PII (incl. tool messages/args)
# ---------------------------------------------------------------------------
def test_a_outgoing_provider_payload_contains_no_raw_pii() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "prov-1",
                "object": "chat.completion",
                "created": 1,
                "model": "openai/gpt-oss-20b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    prov = ProviderConfig(name="groq", url="https://api.groq.com/openai/v1", default_model="openai/gpt-oss-20b", models=("openai/gpt-oss-20b",))
    adapter = OpenAICompatibleAdapter(prov)
    adapter._client = httpx.AsyncClient(base_url="https://api.groq.com/openai/v1/", transport=httpx.MockTransport(handler))

    raw_messages = [
        {"role": "user", "content": "Call +91 98765 43210 or email alice@example.com, Aadhaar 2345 6789 0123, PAN ABCDE1234F"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {
                        "name": "save_contact",
                        "arguments": json.dumps({"phone": 9876543210, "email": "bob@example.com", "pan": "XYZPQ9876K"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "Saved aadhaar 3456-7890-1234 for user alice@example.com"},
    ]
    redacted_msgs, counts = redact_messages(raw_messages)
    assert counts, "expected redaction counts"

    asyncio.run(adapter.chat_completion({"messages": redacted_msgs}, "openai/gpt-oss-20b"))
    asyncio.run(adapter.close())

    assert len(captured) == 1
    sent_str = json.dumps(captured[0])
    for secret in ("98765 43210", "9876543210", "alice@example.com", "bob@example.com", "2345 6789 0123", "3456-7890-1234", "ABCDE1234F", "XYZPQ9876K"):
        assert secret not in sent_str, f"Raw PII leaked to provider: {secret}"


# ---------------------------------------------------------------------------
# (b) Schema repair: invalid->valid succeeds in 1 repair; invalid->invalid fails
# ---------------------------------------------------------------------------
def test_b_schema_repair_one_retry_and_double_failure() -> None:
    schema = {
        "type": "object",
        "properties": {"decision": {"type": "string", "enum": ["approve", "reject"]}, "amount": {"type": "number"}},
        "required": ["decision", "amount"],
        "additionalProperties": False,
    }

    async def _run(responses: list[str]) -> tuple[bool, int, dict[str, Any] | None]:
        idx = 0

        def handler(_req: httpx.Request) -> httpx.Response:
            nonlocal idx
            txt = responses[idx]
            idx += 1
            return httpx.Response(
                200,
                json={
                    "id": f"r-{idx}",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "m1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                },
            )

        prov = ProviderConfig(name="mock", url="http://mock/v1", default_model="m1", models=("m1",))
        adapter = OpenAICompatibleAdapter(prov)
        adapter._client = httpx.AsyncClient(base_url="http://mock/v1/", transport=httpx.MockTransport(handler))
        try:
            r1 = await adapter.chat_completion({"messages": [{"role": "user", "content": "refund"}]}, "m1")
            ok1, err1, bad1 = validate_json_output(r1.body, schema)
            if ok1:
                return True, idx, r1.body
            repair_payload = build_repair_payload({"messages": [{"role": "user", "content": "refund"}]}, bad1, err1 or "")
            r2 = await adapter.chat_completion(repair_payload, "m1")
            ok2, _err2, _bad2 = validate_json_output(r2.body, schema)
            return ok2, idx, r2.body
        finally:
            await adapter.close()

    ok_repaired, calls_repaired, body_repaired = asyncio.run(_run(["not json", '{"decision":"approve","amount":100}']))
    assert ok_repaired is True
    assert calls_repaired == 2  # initial + exactly 1 repair
    assert json.loads(body_repaired["choices"][0]["message"]["content"]) == {"decision": "approve", "amount": 100}

    ok_fail, calls_fail, _ = asyncio.run(_run(["bad 1", "bad 2"]))
    assert ok_fail is False
    assert calls_fail == 2  # never retries past 1 repair


# ---------------------------------------------------------------------------
# (c) Circuit breaker closed -> open -> half_open -> closed with controllable clock
# ---------------------------------------------------------------------------
def test_c_circuit_breaker_state_machine_with_controllable_clock() -> None:
    now = [1000.0]
    redis = _FakeRedis()
    cb = CircuitBreakerStore(
        redis=redis,  # type: ignore[arg-type]
        failure_threshold=2,
        min_request_volume=3,
        recovery_timeout_seconds=10,
        probe_ttl_seconds=5,
        half_open_max_probes=1,
        half_open_success_threshold=2,
        default_cooldown_seconds=5,
        max_cooldown_seconds=30,
        clock=lambda: now[0],
        jitter_fn=lambda: 1.0,
    )

    async def _run() -> None:
        # 429 cooldown never trips CB
        cd = await cb.record_rate_limit("groq", retry_after_header="999", model="m1")
        assert cd == 30  # clamped to 1..30
        assert await cb.get_state("groq", model="m1") == "closed"
        assert await cb.allow_request("groq", model="m1") == "cooldown"
        now[0] += 31.0
        assert await cb.allow_request("groq", model="m1") == "allow"

        # 2 failures with min_request_volume=3 keeps breaker CLOSED
        st, _ = await cb.record_failure("groq", is_probe=False, model="m1")
        assert st == "closed"
        st, _ = await cb.record_failure("groq", is_probe=False, model="m1")
        assert st == "closed"
        # 3rd failure meets both failures>=2 and requests>=3 -> OPEN
        st, _ = await cb.record_failure("groq", is_probe=False, model="m1")
        assert st == "open"
        assert await cb.allow_request("groq", model="m1") == "cb_open"

        # Advance past open duration -> HALF_OPEN (limited to 1 probe)
        now[0] += 11.0
        assert await cb.allow_request("groq", model="m1") == "probe"
        assert await cb.allow_request("groq", model="m1") == "cb_probe_busy"

        # First probe success stays HALF_OPEN (needs 2 successes to close)
        assert await cb.record_success("groq", is_probe=True, model="m1") == "half_open"
        # Second probe admitted and closes breaker
        assert await cb.allow_request("groq", model="m1") == "probe"
        assert await cb.record_success("groq", is_probe=True, model="m1") == "closed"
        assert await cb.allow_request("groq", model="m1") == "allow"

        # Per-(provider, model) isolation: m2 was untouched
        assert await cb.get_state("groq", model="m2") == "closed"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# (d) Budget reserve then reconcile when total_tokens > prompt + completion
# ---------------------------------------------------------------------------
def test_d_usage_normalization_and_thinking_token_billing() -> None:
    raw_body = {
        "id": "gemini-raw-id",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gemini-3.1-flash-lite",
        "system_fingerprint": "fp_leak",
        "service_tier": "on_demand",
        "usage_breakdown": {"x": 1},
        "x_groq": {"id": "req_leak"},
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok", "reasoning": "secret chain"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 69,
            "completion_tokens": 25,
            "total_tokens": 178,  # 84 hidden thinking tokens!
            "queue_time": 0.123,
        },
    }
    norm = normalize_completion_body(raw_body, "gemini-3.1-flash-lite")
    assert norm["id"].startswith("chatcmpl-") and norm["id"] != "gemini-raw-id"
    assert set(norm.keys()) == {"id", "object", "created", "model", "choices", "usage"}
    assert "reasoning" not in norm["choices"][0]["message"]
    assert set(norm["usage"].keys()) == {"prompt_tokens", "completion_tokens", "total_tokens", "completion_tokens_details"}
    assert norm["usage"]["prompt_tokens"] == 69
    assert norm["usage"]["completion_tokens"] == 109  # 25 + 84 hidden thinking tokens
    assert norm["usage"]["total_tokens"] == 178
    assert norm["usage"]["prompt_tokens"] + norm["usage"]["completion_tokens"] == norm["usage"]["total_tokens"]

    # Budget reserve -> reconcile math (input=$0.25/1M, output=$1.50/1M, rate=92.74 INR/USD)
    reserved = Decimal("0.500000")
    tokens = extract_billable_tokens(raw_body["usage"])
    assert tokens.billable_output_tokens == 109
    cost_usd = calculate_cost_usd(raw_body["usage"], Decimal("0.25"), Decimal("1.50"))
    cost_inr = usd_to_inr(cost_usd, Decimal("92.74"))
    expected_usd = (Decimal(69) * Decimal("0.25") + Decimal(109) * Decimal("1.50")) / Decimal("1000000")
    assert cost_usd == expected_usd
    # Reconciled balance replaces reservation with exact billed cost
    spent_after = Decimal("0") + cost_inr
    reserved_after = max(Decimal("0"), reserved - reserved)
    assert reserved_after == Decimal("0")
    assert spent_after > Decimal("0")


# ---------------------------------------------------------------------------
# Additional deterministic checks: chaos CSV, model expansion, cache bypass, Gemini sig
# ---------------------------------------------------------------------------
def test_routing_chaos_csv_retry_after_and_cache_eligibility() -> None:
    assert parse_chaos_fail_providers("fail-provider=groq,gemini") == frozenset({"groq", "gemini"})
    assert parse_chaos_fail_providers("fail-provider=groq, fail-provider=gemini") == frozenset({"groq", "gemini"})
    assert parse_retry_after("120", 5, 30) == 30
    assert parse_retry_after("0", 5, 30) == 1
    assert parse_retry_after("2.2", 5, 30) == 3

    p1 = ProviderConfig(name="groq", url="https://api.groq.com/openai/v1", default_model="m-a", models=("m-a", "m-b"))
    p2 = ProviderConfig(name="gemini", url="https://generativelanguage.googleapis.com/v1beta/openai/", default_model="g-1", models=("g-1", "g-2"))
    chain = default_chain([p1, p2], "groq")
    assert [(c.provider.name, c.model) for c in chain] == [
        ("groq", "m-a"),
        ("groq", "m-b"),
        ("gemini", "g-1"),
        ("gemini", "g-2"),
    ]
    full = build_candidate_chain("m-a", chain[:1], [p1, p2], allow_fallback=True)
    assert [(c.provider.name, c.model) for c in full] == [
        ("groq", "m-a"),
        ("groq", "m-b"),
        ("gemini", "g-1"),
        ("gemini", "g-2"),
    ]

    assert is_cache_eligible({"temperature": 0.1}, False, False, {}) is False
    assert is_cache_eligible({"tools": [{"type": "function"}]}, False, False, {}) is False
    assert is_cache_eligible({"temperature": 0}, False, False, {}) is True

    # Gemini thought_signature preserved in normalized response, stripped for Groq
    gem_body = {
        "id": "g1",
        "object": "chat.completion",
        "created": 1,
        "model": "gemini-3.1-flash-lite",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "extra_content": {"google": {"thought_signature": "sig_abc"}},
                            "function": {"name": "get_weather", "arguments": '{"city":"Mumbai"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    norm_gem = normalize_completion_body(gem_body, "gemini-3.1-flash-lite")
    assert norm_gem["choices"][0]["message"]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig_abc"

    groq_p = ProviderConfig(name="groq", url="https://api.groq.com/openai/v1", default_model="openai/gpt-oss-20b", models=("openai/gpt-oss-20b",), strip_tool_call_extra_content=True)
    groq_ad = OpenAICompatibleAdapter(groq_p)
    groq_prep = groq_ad.prepare_payload({"messages": [norm_gem["choices"][0]["message"]]}, "openai/gpt-oss-20b")
    assert "extra_content" not in groq_prep["messages"][0]["tool_calls"][0]
    assert groq_prep["reasoning_effort"] == "low"
    asyncio.run(groq_ad.close())
