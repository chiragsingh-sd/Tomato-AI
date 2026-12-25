"""Focused unit tests for per-(provider, model) health and admin trace endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
CP_DIR = ROOT_DIR / "control_plane"
for _p in (str(ROOT_DIR), str(CP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import asyncpg  # noqa: F401
except ImportError:
    sys.modules.setdefault(
        "asyncpg",
        SimpleNamespace(Pool=object, UniqueViolationError=Exception, create_pool=None),
    )
try:
    import redis.asyncio  # noqa: F401
except ImportError:
    sys.modules.setdefault("redis", SimpleNamespace())
    sys.modules.setdefault("redis.asyncio", SimpleNamespace(Redis=object))
    sys.modules.setdefault("redis.exceptions", SimpleNamespace(RedisError=Exception, ResponseError=Exception))

_saved_app_mods = {k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")}
for _k in list(_saved_app_mods):
    sys.modules.pop(_k, None)
if str(CP_DIR) in sys.path:
    sys.path.remove(str(CP_DIR))
sys.path.insert(0, str(CP_DIR))

from app.config import Settings  # noqa: E402
from app.main import app as cp_app  # noqa: E402

for _k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
    sys.modules.pop(_k, None)
sys.modules.update(_saved_app_mods)


class _FakeRedis:
    def __init__(self, data: dict[str, str]) -> None:
        self._data = data
        self.requested_keys: list[str] = []

    async def mget(self, *keys: str):
        self.requested_keys.extend(keys)
        return [self._data.get(k) for k in keys]


def _sample_trace_row(**overrides):
    base = {
        "trace_id": "trace-abc-123",
        "session_id": "sess-xyz-789",
        "team_id": 7,
        "status_code": 200,
        "outcome": "ok",
        "requested_model": "auto",
        "policy_name": "default",
        "prompt_name": "refund-triage",
        "prompt_version": 2,
        "provider": "groq",
        "model_id": "openai/gpt-oss-20b",
        "cache_status": "MISS",
        "fallback_used": False,
        "attempts": "groq:200",
        "schema_repair_attempted": False,
        "schema_repaired": False,
        "is_stream": False,
        "latency_ms": 420,
        "queue_wait_ms": 15,
        "overhead_ms": 38,
        "prompt_tokens": 90,
        "billable_output_tokens": 25,
        "cost_inr": Decimal("0.002345"),
        "error_code": None,
        "prompt_preview": "Contact [PHONE] or [EMAIL]",
        "response_preview": "Acknowledged.",
        "redacted_counts": {"phone": 1, "email": 1},
        "created_at": datetime(2026, 12, 25, 20, 0, 0, tzinfo=timezone.utc),
    }
    base.update(overrides)
    return base


class _FakeTraceConn:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows
        self.last_queries: list[tuple[str, tuple]] = []

    async def fetchrow(self, sql: str, *params):
        self.last_queries.append((sql, params))
        tid = params[0] if params else None
        return next((r for r in self._rows if r["trace_id"] == tid), None)

    async def fetchval(self, sql: str, *params):
        self.last_queries.append((sql, params))
        return len(self._rows)

    async def fetch(self, sql: str, *params):
        self.last_queries.append((sql, params))
        limit, offset = int(params[-2]), int(params[-1])
        return self._rows[offset : offset + limit]


class _FakeAcquire:
    def __init__(self, conn: _FakeTraceConn) -> None:
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *_a):
        return False


class _FakePool:
    def __init__(self, conn: _FakeTraceConn) -> None:
        self._conn = conn

    def acquire(self):
        return _FakeAcquire(self._conn)


def _setup_app(redis_data: dict[str, str] | None = None, trace_rows: list[dict] | None = None):
    settings = Settings(
        database_url="postgresql://u:p@localhost:5432/db",
        providers_config=(
            '[{"name":"groq","url":"https://api.groq.com/openai/v1","api_key_env":"GROQ_API_KEY",'
            '"default_model":"openai/gpt-oss-20b","models":["openai/gpt-oss-20b","openai/gpt-oss-120b"]},'
            '{"name":"gemini","url":"https://generativelanguage.googleapis.com/v1beta/openai/",'
            '"api_key_env":"GEMINI_API_KEY","default_model":"gemini-3.1-flash-lite","models":["gemini-3.1-flash-lite"]}]'
        ),
        eval_hooks_enabled=True,
        test_eval_routes_enabled=False,
        admin_api_key="obs-unit-admin-key",
    )
    fake_redis = _FakeRedis(redis_data or {})
    fake_conn = _FakeTraceConn(trace_rows or [])
    cp_app.state.settings = settings
    cp_app.state.providers = settings.providers
    cp_app.state.redis = fake_redis
    cp_app.state.db_pool = _FakePool(fake_conn)
    return TestClient(cp_app, raise_server_exceptions=False), fake_redis, fake_conn


def test_providers_health_uses_per_model_keys_and_ignores_legacy_keys() -> None:
    now = time.time()
    future_open = round(now + 60.0, 2)
    past_open = round(now - 10.0, 2)
    future_cd = round(now + 12.0, 2)
    past_cd = round(now - 5.0, 2)

    client, fake_redis, _ = _setup_app(
        redis_data={
            # Stale legacy keys MUST be ignored completely!
            "cb:gemini:state": "half_open",
            "cb:gemini:failures": "4",
            "cb:gemini:open_until": str(past_open),
            # Per-model states for groq: 20b open (future), 120b expired open -> half_open + active cooldown
            "cb:groq:openai/gpt-oss-20b:state": "open",
            "cb:groq:openai/gpt-oss-20b:failures": "3",
            "cb:groq:openai/gpt-oss-20b:requests": "10",
            "cb:groq:openai/gpt-oss-20b:open_until": str(future_open),
            "cb:groq:openai/gpt-oss-20b:last_failure_ts": str(now - 2.0),
            "rl:groq:openai/gpt-oss-20b:cooldown_until": str(past_cd),
            "cb:groq:openai/gpt-oss-120b:state": "open",
            "cb:groq:openai/gpt-oss-120b:failures": "2",
            "cb:groq:openai/gpt-oss-120b:open_until": str(past_open),
            "rl:groq:openai/gpt-oss-120b:cooldown_until": str(future_cd),
        }
    )

    assert client.get("/api/admin/providers/health").status_code == 401
    assert client.get("/api/admin/providers/health", headers={"X-Admin-Key": "wrong"}).status_code == 401

    resp = client.get("/api/admin/providers/health", headers={"X-Admin-Key": "obs-unit-admin-key"})
    assert resp.status_code == 200, resp.text
    provs = resp.json()["providers"]

    # Confirm zero legacy keys were queried
    assert "cb:gemini:state" not in fake_redis.requested_keys
    assert "cb:groq:state" not in fake_redis.requested_keys

    # Gemini ignores stale cb:gemini:* -> healthy closed rollup & model
    gem = provs["gemini"]
    assert gem["state"] == "closed"
    assert gem["consecutive_failures"] == 0
    assert gem["open_until"] is None
    assert gem["cooldown_until"] is None
    assert gem["models"]["gemini-3.1-flash-lite"]["state"] == "closed"

    # Groq rolls up open > half_open > closed, max failures, future open_until & active cooldown
    groq = provs["groq"]
    assert groq["state"] == "open"
    assert groq["consecutive_failures"] == 3
    assert groq["open_until"] == future_open
    assert groq["cooldown_until"] == future_cd

    m20 = groq["models"]["openai/gpt-oss-20b"]
    assert m20["state"] == "open"
    assert m20["consecutive_failures"] == 3
    assert m20["requests"] == 10
    assert m20["cooldown_until"] is None  # expired cooldown cleared

    m120 = groq["models"]["openai/gpt-oss-120b"]
    assert m120["state"] == "half_open"  # expired open_until transitions to half_open
    assert m120["cooldown_until"] == future_cd


def test_admin_trace_detail_and_paginated_list_filters() -> None:
    rows = [
        _sample_trace_row(trace_id="t-1", team_id=7, overhead_ms=41, queue_wait_ms=12),
        _sample_trace_row(trace_id="t-2", team_id=7, status_code=429, outcome="budget_exceeded", overhead_ms=3, queue_wait_ms=0),
        _sample_trace_row(trace_id="t-3", team_id=8, provider="gemini", model_id="gemini-3.1-flash-lite", fallback_used=True),
    ]
    client, _, fake_conn = _setup_app(trace_rows=rows)
    hdrs = {"X-Admin-Key": "obs-unit-admin-key"}

    # Auth guards
    assert client.get("/api/admin/traces").status_code == 401
    assert client.get("/api/admin/traces", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert client.get("/api/admin/traces/t-1").status_code == 401
    assert client.get("/api/admin/traces/t-1", headers={"X-Admin-Key": "wrong"}).status_code == 401

    # Detail includes timing + redacted previews
    r_one = client.get("/api/admin/traces/t-1", headers=hdrs)
    assert r_one.status_code == 200, r_one.text
    one = r_one.json()
    assert one["trace_id"] == "t-1"
    assert one["overhead_ms"] == 41
    assert one["queue_wait_ms"] == 12
    assert one["prompt_preview"] == "Contact [PHONE] or [EMAIL]"
    assert one["response_preview"] == "Acknowledged."
    assert one["redacted_counts"] == {"phone": 1, "email": 1}

    assert client.get("/api/admin/traces/missing", headers=hdrs).status_code == 404

    # Paginated list + metadata
    r_page = client.get("/api/admin/traces", headers=hdrs, params={"limit": 2, "offset": 0})
    assert r_page.status_code == 200, r_page.text
    page = r_page.json()
    assert page["total"] == 3
    assert page["limit"] == 2
    assert page["offset"] == 0
    assert page["has_more"] is True
    assert [t["trace_id"] for t in page["traces"]] == ["t-1", "t-2"]
    assert page["traces"][0]["overhead_ms"] == 41
    assert page["traces"][0]["prompt_preview"] == "Contact [PHONE] or [EMAIL]"

    # Parameterized filter wiring
    fake_conn.last_queries.clear()
    r_filt = client.get(
        "/api/admin/traces",
        headers=hdrs,
        params={
            "team_id": 7,
            "provider": "groq",
            "model_id": "openai/gpt-oss-20b",
            "outcome": "ok",
            "status_code": 200,
            "min_status_code": 200,
            "cache_status": "miss",
            "fallback_used": "false",
            "prompt_name": "refund-triage",
            "prompt_version": 2,
            "since_hours": 24,
            "limit": 500,  # clamped to 100
            "offset": -5,  # clamped to 0
        },
    )
    assert r_filt.status_code == 200, r_filt.text
    assert r_filt.json()["limit"] == 100
    assert r_filt.json()["offset"] == 0
    count_sql, count_params = fake_conn.last_queries[0]
    assert "team_id = $1" in count_sql
    assert "provider = $2" in count_sql
    assert "model_id = $3" in count_sql
    assert "outcome = $4" in count_sql
    assert "status_code = $5" in count_sql
    assert "status_code >= $6" in count_sql
    assert "cache_status = $7" in count_sql
    assert "fallback_used = $8" in count_sql
    assert "prompt_name = $9" in count_sql
    assert "prompt_version = $10" in count_sql
    assert "INTERVAL '1 hour'" in count_sql
    assert count_params == (7, "groq", "openai/gpt-oss-20b", "ok", 200, 200, "MISS", False, "refund-triage", 2, 24)
