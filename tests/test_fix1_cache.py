"""Fix 1 unit tests: cache fallback/reasoning_retry complete responses + strict exclusions."""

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

from app.adapters.base import UpstreamResult  # noqa: E402
from app.cache import CacheHit, LocalHashEmbedder, is_cacheable_response  # noqa: E402
import app.main as gw_main  # noqa: E402
from app.resilience import CircuitBreakerStore, ModelConcurrencyLimiter  # noqa: E402
from shared.providers import ProviderConfig  # noqa: E402


class _FakeRedis:
    def __init__(self) -> None:
        self._kv: dict[str, str] = {}

    async def get(self, key: str):
        return self._kv.get(key)

    async def set(self, key: str, value, ex=None):
        self._kv[key] = str(value)
        return True

    async def delete(self, *keys: str):
        for k in keys:
            self._kv.pop(k, None)
        return len(keys)

    async def eval(self, script: str, numkeys: int, *keys_and_args):
        if "cooldown" in script:
            return "allow"
        if "DECR" in script:
            return "closed"
        return ["closed", 1]

    async def zadd(self, *_args, **_kwargs):
        return 1

    async def zremrangebyscore(self, *_args, **_kwargs):
        return 0

    async def zcard(self, *_args, **_kwargs):
        return 0

    async def expire(self, *_args, **_kwargs):
        return True


class _InMemoryCache:
    """Team- and scope-isolated in-memory cache enforcing is_cacheable_response."""

    def __init__(self) -> None:
        self.embedder = LocalHashEmbedder(dim=64)
        self.rows: dict[tuple[int, str, str], dict] = {}
        self.store_calls = 0
        self.lookup_calls = 0

    async def lookup(self, team_id: int, scope_hash: str, cache_key: str, _messages):
        self.lookup_calls += 1
        row = self.rows.get((team_id, scope_hash, cache_key))
        if row is not None:
            return CacheHit(
                status="HIT",
                response_body=row["body"],
                provider=row["provider"],
                model_id=row["model_id"],
            )
        return None

    async def store(
        self,
        team_id: int,
        scope_hash: str,
        cache_key: str,
        messages,
        response_body,
        provider: str,
        model_id: str,
        prompt_tokens: int,
        billable_output_tokens: int,
    ) -> None:
        self.store_calls += 1
        if not is_cacheable_response(response_body):
            return
        self.rows[(team_id, scope_hash, cache_key)] = {
            "body": json.loads(json.dumps(response_body)),
            "provider": provider,
            "model_id": model_id,
            "prompt_tokens": prompt_tokens,
            "billable_output_tokens": billable_output_tokens,
        }


class _NoopPool:
    def acquire(self):
        class _Ctx:
            async def __aenter__(self_inner):
                return self_inner

            async def __aexit__(self_inner, *_args):
                return None

            def transaction(self_inner):
                return self_inner

            async def fetchrow(self_inner, query: str, *args, **_kwargs):
                if "provider_models" in query:
                    return {"input_usd_per_1m": Decimal("0.1"), "output_usd_per_1m": Decimal("0.2")}
                if "UPDATE teams" in query:
                    if args and args[-1] == 3:
                        return None
                    return {"id": args[-1] if args else 1}
                if "SELECT budget_inr" in query:
                    return {
                        "budget_inr": Decimal("0.0"),
                        "spent_inr": Decimal("0.0"),
                        "reserved_inr": Decimal("0.0"),
                        "token_budget": None,
                        "tokens_used": 0,
                        "tokens_reserved": 0,
                    }
                return None

            async def fetch(self_inner, *_args, **_kwargs):
                return []

            async def fetchval(self_inner, *_args, **_kwargs):
                return 1

            async def execute(self_inner, *_args, **_kwargs):
                return "UPDATE 1"

        return _Ctx()


class _NoopTracer:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def emit_trace(self, **kwargs):
        self.events.append(kwargs)


class _NoopLimiter:
    async def check_rpm_with_info(self, _kid, _rpm):
        return True, 0, 59, 60


class _NoopLatency:
    async def record(self, *_args, **_kwargs):
        return None


def _make_team_ctx(team_id: int, *, budget_inr: Decimal | None = None, spent_inr: Decimal = Decimal("0")):
    return gw_main.TeamContext(
        team_id=team_id,
        key_id=team_id,
        routing_policy=None,
        rpm=60,
        budget_inr=budget_inr,
        spent_inr=spent_inr,
        blocked_topics=[],
        output_guardrail_mode="off",
        blocked_output_topics=[],
        redact_output_secrets=False,
        is_eval=False,
        token_budget=None,
        tokens_used=0,
        tokens_reserved=0,
    )


def _setup_app(adapters: dict, cache: _InMemoryCache, teams: dict[str, gw_main.TeamContext]):
    providers = [
        ProviderConfig(name="prov-a", url="https://a.example/v1", default_model="m-a", models=("m-a",)),
        ProviderConfig(name="prov-b", url="https://b.example/v1", default_model="m-b", models=("m-b",)),
    ]
    fake_redis = _FakeRedis()
    gw_main.app.state.providers = providers
    gw_main.app.state.adapters = adapters
    gw_main.app.state.db_pool = _NoopPool()
    gw_main.app.state.redis = fake_redis
    gw_main.app.state.tracer = _NoopTracer()
    gw_main.app.state.cache = cache
    gw_main.app.state.rate_limiter = _NoopLimiter()
    gw_main.app.state.latency_tracker = _NoopLatency()
    gw_main.app.state.usd_to_inr_rate = Decimal("92.74")
    gw_main.app.state.reasoning_retry_count = 0
    gw_main.app.state.cb = CircuitBreakerStore(
        redis=fake_redis, failure_threshold=5, min_request_volume=5, max_cooldown_seconds=30  # type: ignore[arg-type]
    )
    gw_main.app.state.concurrency = ModelConcurrencyLimiter(max_concurrent=10, queue_wait_seconds=1.0)
    gw_main.app.state.settings = SimpleNamespace(
        default_provider="prov-a",
        allow_mock_headers=False,
        cache_enabled=True,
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

    async def _fake_auth(req):
        auth = req.headers.get("authorization", "")
        tok = auth.removeprefix("Bearer ").strip()
        if tok in teams:
            return teams[tok], None
        raise AssertionError(f"Unexpected token {tok}")

    orig = gw_main._authenticate
    gw_main._authenticate = _fake_auth
    return orig


def _ok_body(model: str, content: str | None = "Hello world", finish_reason: str = "stop", tool_calls=None):
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-fake123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_is_cacheable_response_exclusions() -> None:
    assert is_cacheable_response(_ok_body("m", "hi", "stop")) is True
    assert is_cacheable_response(_ok_body("m", "", "stop")) is False
    assert is_cacheable_response(_ok_body("m", "   ", "stop")) is False
    assert is_cacheable_response(_ok_body("m", None, "stop")) is False
    assert is_cacheable_response(_ok_body("m", "cut", "length")) is False
    assert is_cacheable_response(_ok_body("m", "filtered", "content_filter")) is False
    assert is_cacheable_response(_ok_body("m", "hi", "stop", tool_calls=[{"id": "c1"}])) is False
    assert is_cacheable_response("not-a-dict") is False


def test_fallback_cached_hit_isolation_near_miss_and_budget_429_before_cache() -> None:
    class _Fail503Adapter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat_completion(self, **_kwargs):
            self.calls += 1
            return UpstreamResult(
                status_code=503,
                error_type="server_error",
                error_code="upstream_error",
                error_message="down",
            )

    class _OkAdapter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat_completion(self, *, resolved_model: str, **_kwargs):
            self.calls += 1
            return UpstreamResult(
                status_code=200,
                body=_ok_body(resolved_model, f"fallback-ok-{self.calls}"),
                headers={},
            )

    async def _run() -> None:
        a = _Fail503Adapter()
        b = _OkAdapter()
        cache = _InMemoryCache()
        teams = {
            "t1": _make_team_ctx(1),
            "t2": _make_team_ctx(2),
            "t_broke": _make_team_ctx(3, budget_inr=Decimal("0.0"), spent_inr=Decimal("0.0")),
        }
        orig_auth = _setup_app({"prov-a": a, "prov-b": b}, cache, teams)
        try:
            transport = httpx.ASGITransport(app=gw_main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                body = {"model": "auto", "temperature": 0, "messages": [{"role": "user", "content": "Order TOM-101 status"}]}
                # 1. Primary 503 -> fallback 200 MUST be stored in cache
                r1 = await client.post("/v1/chat/completions", headers={"Authorization": "Bearer t1"}, json=body)
                assert r1.status_code == 200
                assert r1.headers["x-tomato-fallback"] == "true"
                assert r1.headers["x-tomato-provider"] == "prov-b"
                assert r1.headers["x-tomato-cache"] == "MISS"
                assert b.calls == 1
                assert len(cache.rows) == 1

                # 2. Identical repeat -> HIT without calling providers
                r2 = await client.post("/v1/chat/completions", headers={"Authorization": "Bearer t1"}, json=body)
                assert r2.status_code == 200
                assert r2.headers["x-tomato-cache"] == "HIT"
                assert r2.json()["choices"][0]["message"]["content"] == "fallback-ok-1"
                assert b.calls == 1

                # 3. Near-miss (different order ID / content) -> MISS
                r_near = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer t1"},
                    json={"model": "auto", "temperature": 0, "messages": [{"role": "user", "content": "Order TOM-102 status"}]},
                )
                assert r_near.status_code == 200
                assert r_near.headers["x-tomato-cache"] == "MISS"
                assert b.calls == 2

                # 4. Team isolation: team 2 gets MISS on team 1's cached fallback entry
                r_t2 = await client.post("/v1/chat/completions", headers={"Authorization": "Bearer t2"}, json=body)
                assert r_t2.status_code == 200
                assert r_t2.headers["x-tomato-cache"] == "MISS"
                assert b.calls == 3

                # 5. Budget exhausted -> 429 BEFORE cache lookup
                lookups_before = cache.lookup_calls
                r_broke = await client.post("/v1/chat/completions", headers={"Authorization": "Bearer t_broke"}, json=body)
                assert r_broke.status_code == 429
                assert r_broke.json()["error"]["code"] == "budget_exceeded"
                assert cache.lookup_calls == lookups_before
        finally:
            gw_main._authenticate = orig_auth

    asyncio.run(_run())


def test_reasoning_retry_does_not_set_fallback_flag_and_caches_complete_answer() -> None:
    class _EmptyReasoningAdapter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat_completion(self, *, resolved_model: str, **_kwargs):
            self.calls += 1
            return UpstreamResult(
                status_code=200,
                body=_ok_body(resolved_model, "", finish_reason="length"),
                headers={},
            )

    class _CompleteAdapter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat_completion(self, *, resolved_model: str, **_kwargs):
            self.calls += 1
            return UpstreamResult(
                status_code=200,
                body=_ok_body(resolved_model, "Retried complete answer", finish_reason="stop"),
                headers={},
            )

    async def _run() -> None:
        a = _EmptyReasoningAdapter()
        b = _CompleteAdapter()
        cache = _InMemoryCache()
        orig_auth = _setup_app({"prov-a": a, "prov-b": b}, cache, {"t1": _make_team_ctx(1)})
        try:
            transport = httpx.ASGITransport(app=gw_main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                body = {"model": "auto", "temperature": 0, "messages": [{"role": "user", "content": "Short reasoning query"}]}
                r1 = await client.post("/v1/chat/completions", headers={"Authorization": "Bearer t1"}, json=body)
                assert r1.status_code == 200
                assert r1.headers["x-tomato-fallback"] == "false"
                assert r1.headers.get("x-tomato-reasoning-retries") == "1"
                assert gw_main.app.state.reasoning_retry_count == 1
                assert len(cache.rows) == 1

                r2 = await client.post("/v1/chat/completions", headers={"Authorization": "Bearer t1"}, json=body)
                assert r2.status_code == 200
                assert r2.headers["x-tomato-cache"] == "HIT"
                assert r2.json()["choices"][0]["message"]["content"] == "Retried complete answer"
                assert a.calls == 1 and b.calls == 1
        finally:
            gw_main._authenticate = orig_auth

    asyncio.run(_run())
