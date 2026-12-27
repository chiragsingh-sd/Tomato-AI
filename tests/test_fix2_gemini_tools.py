"""Fix 2 unit tests: Gemini thought_signature default, PII-free tool payload, orphan tool 400."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))

if "asyncpg" not in sys.modules:
    try:
        import asyncpg  # noqa: F401
    except ImportError:
        stub = ModuleType("asyncpg")
        stub.Pool = object  # type: ignore[attr-defined]
        sys.modules["asyncpg"] = stub

from app.adapters.openai_compat import OpenAICompatibleAdapter  # noqa: E402
import app.main as gw_main  # noqa: E402
from app.resilience import CircuitBreakerStore, ModelConcurrencyLimiter  # noqa: E402
from shared.providers import parse_providers  # noqa: E402


class _FakeRedis:
    async def get(self, _k: str):
        return None

    async def set(self, *_args, **_kwargs):
        return True

    async def delete(self, *_args):
        return 0

    async def eval(self, script: str, _numkeys: int, *_args):
        if "cooldown" in script:
            return "allow"
        if "DECR" in script:
            return "closed"
        return ["closed", 0]

    async def zadd(self, *_args, **_kwargs):
        return 1

    async def zremrangebyscore(self, *_args, **_kwargs):
        return 0

    async def zcard(self, *_args, **_kwargs):
        return 0

    async def expire(self, *_args, **_kwargs):
        return True


class _NoopPool:
    def acquire(self):
        class _Ctx:
            async def __aenter__(self_inner):
                return self_inner

            async def __aexit__(self_inner, *_args):
                return None

            def transaction(self_inner):
                return self_inner

            async def fetchrow(self_inner, query: str, *_args, **_kwargs):
                if "provider_models" in query:
                    return {"input_usd_per_1m": Decimal("0.25"), "output_usd_per_1m": Decimal("1.50")}
                if "UPDATE teams" in query:
                    return {"id": 1}
                return None

            async def fetch(self_inner, *_args, **_kwargs):
                return []

            async def fetchval(self_inner, *_args, **_kwargs):
                return 1

            async def execute(self_inner, *_args, **_kwargs):
                return "UPDATE 1"

        return _Ctx()


class _NoopTracer:
    async def emit_trace(self, **_kwargs):
        return None


class _NoopLimiter:
    async def check_rpm_with_info(self, _kid, _rpm):
        return True, 0, 59, 60


class _NoopLatency:
    async def record(self, *_args, **_kwargs):
        return None


def _verhoeff_sample() -> str:
    inv = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]
    d = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
        [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
        [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
        [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
        [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
        [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ]
    p = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
        [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
        [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
        [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
        [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
        [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
    ]
    base11 = "23456789012"
    cs = 0
    for i, ch in enumerate(reversed(base11)):
        cs = d[cs][p[(i + 1) % 8][int(ch)]]
    return base11 + str(inv[cs])


def test_gemini_default_signature_preserves_real_skips_groq_and_redacts_pii() -> None:
    # Omit inject_missing_thought_signature explicitly to verify default=True
    providers = parse_providers(
        json.dumps(
            [
                {
                    "name": "groq",
                    "url": "https://api.groq.com/openai/v1",
                    "default_model": "openai/gpt-oss-20b",
                    "models": ["openai/gpt-oss-20b"],
                    "strip_tool_call_extra_content": True,
                },
                {
                    "name": "gemini",
                    "url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                    "default_model": "gemini-3.1-flash-lite",
                    "models": ["gemini-3.1-flash-lite"],
                },
            ]
        )
    )
    groq_p, gemini_p = providers
    assert gemini_p.inject_missing_thought_signature is True
    assert groq_p.inject_missing_thought_signature is True  # field defaults True; guarded by strip/target in adapter

    captured_gemini: list[dict] = []
    captured_groq: list[dict] = []

    def _make_transport(bucket: list[dict], model: str):
        async def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            bucket.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-upstream1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Done."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
                },
            )

        return httpx.MockTransport(_handler)

    groq_adapter = OpenAICompatibleAdapter(groq_p)
    gemini_adapter = OpenAICompatibleAdapter(gemini_p)
    groq_adapter._client = httpx.AsyncClient(
        base_url=f"{groq_p.url.rstrip('/')}/",
        transport=_make_transport(captured_groq, "openai/gpt-oss-20b"),
    )
    gemini_adapter._client = httpx.AsyncClient(
        base_url=f"{gemini_p.url.rstrip('/')}/",
        transport=_make_transport(captured_gemini, "gemini-3.1-flash-lite"),
    )

    phone_digits = "9" + "87654" + "3210"
    email_val = "user.secret" + "@example.com"
    aadh = _verhoeff_sample()
    aadh_sp = f"{aadh[:4]} {aadh[4:8]} {aadh[8:]}"

    async def _run() -> None:
        fake_redis = _FakeRedis()
        gw_main.app.state.providers = providers
        gw_main.app.state.adapters = {"groq": groq_adapter, "gemini": gemini_adapter}
        gw_main.app.state.db_pool = _NoopPool()
        gw_main.app.state.redis = fake_redis
        gw_main.app.state.tracer = _NoopTracer()
        gw_main.app.state.cache = None
        gw_main.app.state.rate_limiter = _NoopLimiter()
        gw_main.app.state.latency_tracker = _NoopLatency()
        gw_main.app.state.usd_to_inr_rate = Decimal("92.74")
        gw_main.app.state.cb = CircuitBreakerStore(
            redis=fake_redis, failure_threshold=5, min_request_volume=5, max_cooldown_seconds=30  # type: ignore[arg-type]
        )
        gw_main.app.state.concurrency = ModelConcurrencyLimiter(max_concurrent=10, queue_wait_seconds=1.0)
        gw_main.app.state.settings = SimpleNamespace(
            default_provider="groq",
            allow_mock_headers=False,
            cache_enabled=False,
            total_request_deadline_seconds=8.0,
            provider_request_timeout_seconds=5.0,
            provider_stream_read_timeout_seconds=5.0,
            max_retries_per_provider=0,
            retry_base_backoff_ms=10,
            cooldown_wait_max_seconds=0.0,
            model_max_concurrency=10,
            model_queue_wait_seconds=1.0,
            chaos_affects_shared_cb=False,
            fastest_min_samples=3,
            eval_daily_budget_cap_inr=500.0,
        )

        async def _fake_auth(_req):
            return (
                gw_main.TeamContext(
                    team_id=1,
                    key_id=1,
                    routing_policy=None,
                    rpm=60,
                    budget_inr=None,
                    spent_inr=Decimal("0"),
                    blocked_topics=[],
                    output_guardrail_mode="off",
                    blocked_output_topics=[],
                    redact_output_secrets=False,
                    is_eval=False,
                    token_budget=None,
                    tokens_used=0,
                    tokens_reserved=0,
                ),
                None,
            )

        orig = gw_main._authenticate
        gw_main._authenticate = _fake_auth
        try:
            transport = httpx.ASGITransport(app=gw_main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Groq-style assistant tool_calls (NO signature) + PII across user, args, and tool result -> Gemini
                r_gem = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer tmt_fake", "X-Tomato-Chaos": "fail-provider=groq"},
                    json={
                        "model": "auto",
                        "messages": [
                            {"role": "user", "content": f"Call support for {phone_digits}"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "lookup",
                                            "arguments": json.dumps({"phone": phone_digits, "email": email_val}),
                                        },
                                    },
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {"name": "verify", "arguments": "{}"},
                                        "extra_content": {"google": {"thought_signature": "REAL_SIG_XYZ"}},
                                    },
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_1", "content": f"id={aadh_sp} email={email_val}"},
                            {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
                        ],
                    },
                )
                assert r_gem.status_code == 200, r_gem.text
                assert len(captured_gemini) == 1
                raw_out = json.dumps(captured_gemini[0])
                assert phone_digits not in raw_out
                assert email_val not in raw_out
                assert aadh_sp not in raw_out
                assert aadh not in raw_out
                tcs = captured_gemini[0]["messages"][1]["tool_calls"]
                assert tcs[0]["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
                assert tcs[1]["extra_content"]["google"]["thought_signature"] == "REAL_SIG_XYZ"

                # 2. Same request routed to Groq must NOT get extra_content.google.thought_signature
                r_groq = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer tmt_fake"},
                    json={
                        "model": "openai/gpt-oss-20b",
                        "messages": [
                            {"role": "user", "content": "Check"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "lookup", "arguments": "{}"},
                                        "extra_content": {"google": {"thought_signature": "REAL_SIG_XYZ"}},
                                    }
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                        ],
                    },
                )
                assert r_groq.status_code == 200, r_groq.text
                assert "extra_content" not in captured_groq[0]["messages"][1]["tool_calls"][0]

                # 3. Orphan role:'tool' messages -> 400 invalid_request_error (NOT upstream_error, 0 upstream calls)
                gem_before = len(captured_gemini)
                groq_before = len(captured_groq)
                for bad_msgs in (
                    [{"role": "tool", "tool_call_id": "t1", "content": "hi"}],
                    [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "t1", "content": "hi"}],
                    [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
                        },
                        {"role": "user", "content": "interrupt"},
                        {"role": "tool", "tool_call_id": "c1", "content": "late"},
                    ],
                    [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
                        },
                        {"role": "tool", "tool_call_id": "wrong", "content": "oops"},
                    ],
                ):
                    rb = await client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": "Bearer tmt_fake"},
                        json={"model": "auto", "messages": bad_msgs},
                    )
                    assert rb.status_code == 400, rb.text
                    err = rb.json()["error"]
                    assert err["type"] == "invalid_request_error"
                    assert err["code"] == "invalid_tool_message_sequence"
                    assert err["code"] != "upstream_error"
                assert len(captured_gemini) == gem_before
                assert len(captured_groq) == groq_before
        finally:
            gw_main._authenticate = orig
            await groq_adapter.close()
            await gemini_adapter.close()

    asyncio.run(_run())
