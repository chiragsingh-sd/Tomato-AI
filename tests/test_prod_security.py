import os
from pathlib import Path
import sys
from types import SimpleNamespace

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
CP_DIR = str(Path(__file__).resolve().parent.parent / "control_plane")
for _p in (ROOT_DIR, CP_DIR):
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
if CP_DIR in sys.path:
    sys.path.remove(CP_DIR)
sys.path.insert(0, CP_DIR)

from app.config import Settings  # noqa: E402
from app.main import app  # noqa: E402

for _k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
    sys.modules.pop(_k, None)
sys.modules.update(_saved_app_mods)


class _FakeConn:
    async def fetchrow(self, *_a, **_kw):
        return {"total_requests": 0, "hits_exact": 0, "hits_semantic": 0, "misses": 0, "bypasses": 0, "active_entries": 0, "total_cached_hits": 0}

    async def fetch(self, *_a, **_kw):
        return []

    async def fetchval(self, *_a, **_kw):
        return 1

    async def execute(self, *_a, **_kw):
        return "OK"


class _FakeAcquire:
    async def __aenter__(self):
        return _FakeConn()

    async def __aexit__(self, *_a):
        return False


class _FakePool:
    def acquire(self):
        return _FakeAcquire()


def _concrete_path(path: str) -> str:
    return (
        path.replace("{team_id}", "1")
        .replace("{key_id}", "1")
        .replace("{name}", "test-prompt")
        .replace("{run_id}", "run-1")
    )


def test_prod_settings_only_brief_eval_hooks_are_public():
    """With EVAL_HOOKS_ENABLED=true in prod, ONLY POST /api/eval/team and GET /api/eval/providers may be public."""
    os.environ["DATABASE_URL"] = "postgresql://u:p@localhost:5432/db"
    os.environ["PROVIDERS_CONFIG"] = '[{"name":"groq","url":"https://api.groq.com/openai/v1","api_key_env":"GROQ_API_KEY","default_model":"openai/gpt-oss-20b"}]'
    prod_settings = Settings(
        database_url="postgresql://u:p@localhost:5432/db",
        providers_config=os.environ["PROVIDERS_CONFIG"],
        eval_hooks_enabled=True,
        admin_api_key="prod-secret-admin-key",
    )

    client = TestClient(app, raise_server_exceptions=False)
    app.state.settings = prod_settings
    app.state.db_pool = _FakePool()

    brief_public = {("POST", "/api/eval/team"), ("GET", "/api/eval/providers")}
    api_routes = [
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/")
        for method in (route.methods or set())
        if method in {"GET", "POST", "PUT", "DELETE", "PATCH"}
    ]
    assert len(api_routes) >= 25

    for method, path in api_routes:
        url = _concrete_path(path)
        resp = client.request(method, url)
        if (method, path) in brief_public:
            assert resp.status_code != 404, f"Brief hook {method} {path} returned 404"
        elif path.startswith("/api/admin/"):
            assert resp.status_code == 401, f"Admin route {method} {path} without key returned {resp.status_code}"
        else:
            assert resp.status_code == 404, (
                f"Test-only route {method} {path} leaked in production with status {resp.status_code}"
            )
