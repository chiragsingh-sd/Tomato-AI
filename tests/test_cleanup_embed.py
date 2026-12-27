"""Cleanup 2 unit tests: embedding timeout/error fail-open, exact-before-embed, post-response store."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import sys
import time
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
from app.cache import EmbeddingProvider, ResponseCache  # noqa: E402
from app.config import Settings  # noqa: E402
import app.main as gw_main  # noqa: E402
from app.resilience import CircuitBreakerStore, ModelConcurrencyLimiter  # noqa: E402
from shared.providers import ProviderConfig  # noqa: E402


class _RaisingEmbedder(EmbeddingProvider):
    embedder_id = "fake_raising:768"
    dim = 768

    def __init__(self) -> None:
        self.calls = 0

    async def aembed(self, _text: str):
        self.calls += 1
        raise RuntimeError("simulated embedding outage")


class _SlowEmbedder(EmbeddingProvider):
    embedder_id = "fake_slow:768"
    dim = 768

    def __init__(self, delay_s: float = 2.0) -> None:
        self.calls = 0
        self.delay_s = delay_s

    async def aembed(self, _text: str):
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        return [0.0] * self.dim


class _PoolWithOptionalExactHit:
    def __init__(self, exact_row: dict | None = None) -> None:
        self.exact_row = exact_row
        self.exec_calls = 0

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self_inner):
                return self_inner

            async def __aexit__(self_inner, *_args):
                return None

            async def fetchrow(self_inner, query: str, *_args):
                if "cache_key = $4" in query:
                    return pool.exact_row
                return None

            async def execute(self_inner, *_args):
                pool.exec_calls += 1
                return "UPDATE 1"

        return _Ctx()


def test_default_embedding_timeout_is_short() -> None:
    s = Settings(database_url="postgresql://u:p@localhost/db", providers_config='[{"name":"a","url":"http://x/v1"}]')
    assert 300 <= s.embedding_timeout_ms <= 500


def test_exact_match_checked_before_embedding_call() -> None:
    async def _run() -> None:
        emb = _RaisingEmbedder()
        pool = _PoolWithOptionalExactHit(
            exact_row={
                "id": 42,
                "response_body": {"id": "chatcmpl-1", "choices": [{"message": {"role": "assistant", "content": "cached"}}]},
                "provider": "mock-a",
                "model_id": "mock-a-model",
            }
        )
        cache = ResponseCache(db_pool=pool, embedder=emb, embed_timeout_ms=300)
        hit = await cache.lookup(1, "scope", "key", [{"role": "user", "content": "exact hit"}])
        assert hit is not None and hit.status == "HIT"
        assert emb.calls == 0

    asyncio.run(_run())


def test_embedding_error_and_timeout_fail_open_to_cache_miss() -> None:
    async def _run() -> None:
        pool = _PoolWithOptionalExactHit(exact_row=None)

        raising_emb = _RaisingEmbedder()
        cache_err = ResponseCache(db_pool=pool, embedder=raising_emb, embed_timeout_ms=300)
        hit_err = await cache_err.lookup(1, "scope", "key", [{"role": "user", "content": "miss err"}])
        assert hit_err is None
        assert raising_emb.calls == 1

        slow_emb = _SlowEmbedder(delay_s=2.0)
        cache_slow = ResponseCache(db_pool=pool, embedder=slow_emb, embed_timeout_ms=100)
        t0 = time.monotonic()
        hit_slow = await cache_slow.lookup(1, "scope", "key", [{"role": "user", "content": "miss slow"}])
        elapsed = time.monotonic() - t0
        assert hit_slow is None
        assert slow_emb.calls == 1
        assert elapsed < 0.8, f"Expected fast timeout fail-open, took {elapsed:.2f}s"

    asyncio.run(_run())


def test_cache_store_runs_in_background_after_response_is_sent() -> None:
    class _FakeRedis:
        async def get(self, _k: str):
            return None

        async def set(self, *_a, **_kw):
            return True

        async def delete(self, *_a):
            return 0

        async def eval(self, script: str, _n: int, *_a):
            if "cooldown" in script:
                return "allow"
            if "DECR" in script:
                return "closed"
            return ["closed", 0]

        async def zadd(self, *_a, **_kw):
            return 1

        async def zremrangebyscore(self, *_a, **_kw):
            return 0

        async def zcard(self, *_a, **_kw):
            return 0

        async def expire(self, *_a, **_kw):
            return True

    class _NoopPool:
        def acquire(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    return self_inner

                async def __aexit__(self_inner, *_a):
                    return None

                def transaction(self_inner):
                    return self_inner

                async def fetchrow(self_inner, query: str, *_a):
                    if "provider_models" in query:
                        return {"input_usd_per_1m": Decimal("0.1"), "output_usd_per_1m": Decimal("0.2")}
                    if "UPDATE teams" in query:
                        return {"id": 1}
                    return None

                async def fetch(self_inner, *_a):
                    return []

                async def fetchval(self_inner, *_a):
                    return 1

                async def execute(self_inner, *_a):
                    return "UPDATE 1"

            return _Ctx()

    class _NoopTracer:
        async def emit_trace(self, **_kw):
            return None

    class _NoopLimiter:
        async def check_rpm_with_info(self, _k, _r):
            return True, 0, 59, 60

    class _NoopLatency:
        async def record(self, *_a, **_kw):
            return None

    class _OkAdapter:
        async def chat_completion(self, *, resolved_model: str, **_kw):
            return UpstreamResult(
                status_code=200,
                body={
                    "id": "chatcmpl-bg",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": resolved_model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                },
                headers={},
            )

    class _TimedStoreCache:
        def __init__(self) -> None:
            self.events: list[str] = []

        async def lookup(self, *_a, **_kw):
            self.events.append("lookup")
            return None

        async def store(self, **_kw):
            self.events.append("store_start")
            await asyncio.sleep(0.05)
            self.events.append("store_end")

    async def _run() -> None:
        cache = _TimedStoreCache()
        prov = ProviderConfig(name="prov-a", url="https://a.example/v1", default_model="m-a", models=("m-a",))
        fake_redis = _FakeRedis()
        gw_main.app.state.providers = [prov]
        gw_main.app.state.adapters = {"prov-a": _OkAdapter()}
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

        orig_auth = gw_main._authenticate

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

        gw_main._authenticate = _fake_auth
        try:
            # Verify directly on the endpoint handler that cache.store is scheduled via response.background
            # (not awaited inline before headers/body are finalized) and runs cleanly via Starlette.
            transport = httpx.ASGITransport(app=gw_main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer t1"},
                    json={"model": "auto", "temperature": 0, "messages": [{"role": "user", "content": "bg store"}]},
                )
            assert r.status_code == 200
            assert cache.events == ["lookup", "store_start", "store_end"]
            # post timing must NOT include the 50ms sleep inside cache.store!
            phase = dict(p.split("=", 1) for p in r.headers["x-tomato-phase-ms"].split(","))
            assert float(phase["post"]) < 40.0, f"cache.store ran inline inside post: {phase}"
        finally:
            gw_main._authenticate = orig_auth

    asyncio.run(_run())
