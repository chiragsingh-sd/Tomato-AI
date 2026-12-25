"""Unit and container tests for Render single-container deployment and Neon asyncpg compatibility."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.db_url import normalize_asyncpg_dsn  # noqa: E402


def test_normalize_asyncpg_dsn_handles_neon_pooler_and_channel_binding() -> None:
    neon_url = (
        "postgresql://neondb_owner:secret@ep-cool-leaf-123456-pooler.us-east-2.aws.neon.tech"
        "/neondb?sslmode=require&channel_binding=require"
    )
    clean_dsn, kwargs = normalize_asyncpg_dsn(neon_url)
    assert "channel_binding" not in clean_dsn
    assert "sslmode" not in clean_dsn
    assert clean_dsn == (
        "postgresql://neondb_owner:secret@ep-cool-leaf-123456-pooler.us-east-2.aws.neon.tech/neondb"
    )
    assert kwargs["ssl"] == "require"
    assert kwargs["statement_cache_size"] == 0
    assert kwargs["max_inactive_connection_lifetime"] == 60.0


def test_render_container_smoke_when_enabled() -> None:
    render_url = os.environ.get("RENDER_TEST_URL", "").strip()
    if not render_url:
        pytest.skip("Set RENDER_TEST_URL=http://127.0.0.1:18080 to run Render container smoke test")

    with httpx.Client(base_url=render_url, timeout=15.0) as client:
        prov = client.get("/api/eval/providers")
        assert prov.status_code == 200, prov.text
        assert "providers" in prov.json()

        # Test-only eval routes must be 404 in Render production config
        traces = client.get("/api/eval/traces")
        assert traces.status_code == 404, traces.text

        # Admin UI HTML is served
        admin_page = client.get("/admin")
        assert admin_page.status_code == 200

        # Brief eval team creation works
        team = client.post("/api/eval/team", json={"rpm": 30, "budget_inr": 10.0})
        assert team.status_code == 200, team.text
        api_key = team.json()["api_key"]
        assert api_key.startswith("tmt_")

        # Gateway completion works through Caddy -> Gateway -> mock/provider
        chat = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "hello render"}]},
        )
        assert chat.status_code == 200, chat.text
        assert "X-Tomato-Trace-Id" in chat.headers
