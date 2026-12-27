"""Unit tests for read-only VIEWER_API_KEY auth and idempotent DEMO_TEAM_API_KEY seeding."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import sys
from pathlib import Path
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
from app.main import app as cp_app, seed_demo_team  # noqa: E402

for _k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
    sys.modules.pop(_k, None)
sys.modules.update(_saved_app_mods)


class _EmptyPool:
    def acquire(self):
        class _Ctx:
            async def __aenter__(self_inner):
                return self_inner

            async def __aexit__(self_inner, *_args):
                return None

            async def fetch(self_inner, *_args, **_kwargs):
                return []

            async def fetchrow(self_inner, query: str, *_args, **_kwargs):
                return {
                    "total_requests": 0,
                    "error_count": 0,
                    "p50_ms": 0.0,
                    "p95_ms": 0.0,
                    "total_spend_inr": Decimal("0"),
                    "total_cost_inr": Decimal("0"),
                    "total_tokens": 0,
                    "fallback_count": 0,
                    "eligible_requests": 0,
                    "hits_exact": 0,
                    "hits_semantic": 0,
                    "misses": 0,
                    "bypasses": 0,
                    "schema_repair_count": 0,
                    "schema_repairs": 0,
                    "guardrail_block_count": 0,
                    "guardrail_blocks": 0,
                    "active_entries": 0,
                    "active_cache_entries": 0,
                    "total_hits": 0,
                    "total_cached_hits": 0,
                    "embedder_ids": [],
                    "total": 0,
                }

            async def fetchval(self_inner, *_args, **_kwargs):
                return 0

        return _Ctx()


class _FakeRedis:
    async def get(self, _k: str):
        return None

    async def mget(self, *keys):
        return [None] * len(keys)

    async def scan_iter(self, **_kwargs):
        if False:
            yield ""


def test_viewer_key_read_only_admin_unchanged_and_wrong_key_401() -> None:
    cp_app.state.settings = Settings(
        database_url="postgresql://u:p@localhost/db",
        providers_config='[{"name":"groq","url":"https://api.groq.com/openai/v1","default_model":"openai/gpt-oss-20b"}]',
        admin_api_key="unit-admin-key-xyz",
        viewer_api_key="unit-viewer-key-abc",
        eval_hooks_enabled=True,
        test_eval_routes_enabled=False,
    )
    cp_app.state.db_pool = _EmptyPool()
    cp_app.state.redis = _FakeRedis()
    cp_app.state.providers = cp_app.state.settings.providers

    client = TestClient(cp_app, raise_server_exceptions=False)
    v_hdr = {"X-Admin-Key": "unit-viewer-key-abc"}
    a_hdr = {"X-Admin-Key": "unit-admin-key-xyz"}
    bad_hdr = {"X-Admin-Key": "wrong-key"}

    # Missing & wrong key -> 401
    assert client.get("/api/admin/metrics/overview").status_code == 401
    assert client.get("/api/admin/metrics/overview", headers=bad_hdr).status_code == 401
    assert client.post("/api/admin/teams", headers=bad_hdr, json={}).status_code == 401

    # Viewer reads allowed on dashboard GET routes (200)
    for path in (
        "/api/admin/metrics/overview",
        "/api/admin/traces",
        "/api/admin/teams/top-spend-yesterday",
        "/api/admin/cache/stats",
        "/api/admin/evals/runs",
        "/api/admin/prompts",
        "/api/admin/providers/health",
    ):
        rv = client.get(path, headers=v_hdr)
        assert rv.status_code == 200, (path, rv.status_code, rv.text)
        ra = client.get(path, headers=a_hdr)
        assert ra.status_code == 200, (path, ra.status_code, ra.text)

    # Viewer rejected with 403 on EVERY write route (and non-allowlisted admin GET routes)
    for method, path, body in (
        ("POST", "/api/admin/teams", {"rpm": 10}),
        ("PATCH", "/api/admin/teams/1", {"rpm": 20}),
        ("POST", "/api/admin/teams/1/keys", {}),
        ("DELETE", "/api/admin/teams/1/keys/1", None),
        ("PUT", "/api/admin/policies", {"name": "x", "candidates": [{"provider": "groq", "model": "openai/gpt-oss-20b"}]}),
        ("POST", "/api/admin/prompts", {"name": "p", "template": "hi"}),
        ("POST", "/api/admin/evals/runs", {"prompt_name": "p", "prompt_versions": [1], "models": ["m"], "dataset_name": "d.jsonl"}),
        ("POST", "/api/admin/agent/orders/reset", None),
        ("POST", "/api/admin/agent/refund", {"order_id": "TOM-1001"}),
        ("GET", "/api/admin/teams", None),
    ):
        rv = client.request(method, path, headers=v_hdr, json=body)
        assert rv.status_code == 403, (method, path, rv.status_code, rv.text)
        assert rv.json()["code"] == "viewer_read_only"

    # Admin key still works on non-allowlisted GET /api/admin/teams
    assert client.get("/api/admin/teams", headers=a_hdr).status_code == 200


def test_seed_demo_team_is_idempotent(monkeypatch) -> None:
    from shared.keys import hash_api_key

    base_env = {
        "database_url": "postgresql://u:p@localhost/db",
        "providers_config": '[{"name":"groq","url":"https://api.groq.com/openai/v1","default_model":"openai/gpt-oss-20b"}]',
    }
    monkeypatch.delenv("DEMO_TEAM_RPM", raising=False)
    monkeypatch.delenv("DEMO_TEAM_BUDGET_INR", raising=False)
    defaults = Settings(**base_env)
    assert defaults.demo_team_rpm == 10
    assert defaults.demo_team_budget_inr == 5.0

    class _MemPool:
        def __init__(self) -> None:
            self.teams: dict[int, dict] = {}
            self.keys: dict[str, int] = {}
            self.next_id = 1

        def acquire(self):
            pool = self

            class _Ctx:
                async def __aenter__(self_inner):
                    return self_inner

                async def __aexit__(self_inner, *_args):
                    return None

                def transaction(self_inner):
                    return self_inner

                async def fetchval(self_inner, query: str, *args):
                    if "SELECT team_id FROM api_keys" in query:
                        return pool.keys.get(args[0])
                    if "INSERT INTO teams" in query:
                        tid = pool.next_id
                        pool.next_id += 1
                        pool.teams[tid] = {"rpm": args[0], "budget_inr": args[1]}
                        return tid
                    return None

                async def execute(self_inner, query: str, *args):
                    if "UPDATE teams SET rpm = $1, budget_inr = $2 WHERE id = $3" in query:
                        pool.teams[args[2]] = {"rpm": args[0], "budget_inr": args[1]}
                        return "UPDATE 1"
                    if "INSERT INTO api_keys" in query:
                        pool.keys.setdefault(args[2], args[0])
                    return "INSERT 0 1"

            return _Ctx()

    async def _run() -> None:
        pool = _MemPool()
        fake_key = "tmt_demo_" + "A1B2C3D4E5"
        monkeypatch.setenv("DEMO_TEAM_API_KEY", fake_key)

        monkeypatch.setenv("DEMO_TEAM_RPM", "25")
        monkeypatch.setenv("DEMO_TEAM_BUDGET_INR", "12.5")
        s1 = Settings(**base_env)
        tid1 = await seed_demo_team(
            pool,
            demo_api_key=s1.demo_team_api_key,
            rpm=s1.demo_team_rpm,
            budget_inr=s1.demo_team_budget_inr,
        )
        assert pool.teams[tid1] == {"rpm": 25, "budget_inr": 12.5}

        monkeypatch.setenv("DEMO_TEAM_RPM", "10")
        monkeypatch.setenv("DEMO_TEAM_BUDGET_INR", "5")
        s2 = Settings(**base_env)
        tid2 = await seed_demo_team(
            pool,
            demo_api_key=s2.demo_team_api_key,
            rpm=s2.demo_team_rpm,
            budget_inr=s2.demo_team_budget_inr,
        )
        assert tid1 == tid2 == 1
        assert len(pool.teams) == 1
        assert len(pool.keys) == 1
        assert pool.teams[1] == {"rpm": 10, "budget_inr": 5.0}
        assert pool.keys == {hash_api_key(fake_key): 1}

    asyncio.run(_run())
