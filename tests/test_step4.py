import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
import pytest

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
GATEWAY_DIR = str(Path(__file__).resolve().parent.parent / "gateway")
for _p in (ROOT_DIR, GATEWAY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.cache import GeminiEmbedder, LocalHashEmbedder, build_embedder, compute_scope_hash  # noqa: E402

BASE_URL = os.getenv("TOMATO_BASE_URL", "http://127.0.0.1:8080")
ADMIN_KEY = os.getenv("TOMATO_ADMIN_KEY", "mock-admin-key-not-for-prod")
COMPOSE_CMD = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.mock.yml"]


def _psql(sql: str) -> str:
    proc = subprocess.run(
        [*COMPOSE_CMD, "exec", "-T", "postgres", "psql", "-U", "tomato", "-d", "tomato", "-At", "-c", sql],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_team(payload: dict | None = None) -> tuple[int, str]:
    resp = httpx.post(f"{BASE_URL}/api/eval/team", json=payload or {}, timeout=10.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    return int(data["team_id"]), data["api_key"]


def _wait_for_trace(trace_id: str, timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = httpx.get(f"{BASE_URL}/api/eval/traces", params={"trace_id": trace_id}, timeout=5.0)
        if r.status_code == 200:
            traces = r.json().get("traces", [])
            if traces:
                return traces[0]
        time.sleep(0.15)
    raise AssertionError(f"trace {trace_id} did not appear in request_traces within {timeout_s}s")


def test_gemini_embedder_request_l2_norm_and_fail_open_unit():
    captured: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        headers = {k.lower(): v for k, v in request.headers.items()}
        captured.append((str(request.url), headers, body))

        text = body["content"]["parts"][0]["text"]
        if text == "unnormalized":
            raw = [3.0, 4.0] + [0.0] * 766
            return httpx.Response(200, json={"embedding": {"values": raw}})
        if text == "wrong-dim":
            return httpx.Response(200, json={"embedding": {"values": [1.0] * 64}})
        if text == "zero-norm":
            return httpx.Response(200, json={"embedding": {"values": [0.0] * 768}})
        if text == "nan-val":
            return httpx.Response(200, json={"embedding": {"values": [float("nan")] + [1.0] * 767}})
        if text == "bool-val":
            return httpx.Response(200, json={"embedding": {"values": [True] + [1.0] * 767}})
        if text == "http-500":
            return httpx.Response(500, json={"error": "upstream"})
        raise httpx.ConnectError("simulated network error")

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            emb = GeminiEmbedder(
                api_key="fake-gemini-key-for-unit-test",
                model="gemini-embedding-001",
                dim=768,
                base_url="https://mock-gemini.local",
                timeout_ms=1500,
                client=client,
            )
            assert emb.embedder_id == "gemini:gemini-embedding-001:768"

            vec = await emb.aembed("unnormalized")
            assert vec is not None
            assert len(vec) == 768
            assert math.isclose(vec[0], 0.6, rel_tol=1e-6)
            assert math.isclose(vec[1], 0.8, rel_tol=1e-6)
            assert math.isclose(sum(v * v for v in vec), 1.0, rel_tol=1e-6)

            # Verify x-goog-api-key header auth and NO ?key= in URL
            url, headers, req_body = captured[0]
            assert url == "https://mock-gemini.local/v1beta/models/gemini-embedding-001:embedContent"
            assert "?key=" not in url
            assert headers.get("x-goog-api-key") == "fake-gemini-key-for-unit-test"
            assert req_body["model"] == "models/gemini-embedding-001"
            assert req_body["taskType"] == "SEMANTIC_SIMILARITY"
            assert req_body["outputDimensionality"] == 768

            # Fail-open edge cases
            assert await emb.aembed("   ") is None
            assert await emb.aembed("wrong-dim") is None
            assert await emb.aembed("zero-norm") is None
            assert await emb.aembed("bool-val") is None
            assert await emb.aembed("http-500") is None
            assert await emb.aembed("network-err") is None

    asyncio.run(run())


def test_build_embedder_validation_and_id_isolation_unit():
    local = build_embedder(
        provider="local_hash",
        model="gemini-embedding-001",
        dim=768,
        timeout_ms=3000,
        base_url="https://generativelanguage.googleapis.com",
        gemini_api_key="",
    )
    assert isinstance(local, LocalHashEmbedder)
    assert local.embedder_id == "local_hash_v1:768"

    gem = build_embedder(
        provider="gemini",
        model="gemini-embedding-001",
        dim=768,
        timeout_ms=3000,
        base_url="https://generativelanguage.googleapis.com",
        gemini_api_key="fake-key",
    )
    assert isinstance(gem, GeminiEmbedder)
    assert gem.embedder_id == "gemini:gemini-embedding-001:768"
    assert gem.embedder_id != local.embedder_id

    with pytest.raises(ValueError, match="does not match"):
        build_embedder(
            provider="local_hash",
            model="gemini-embedding-001",
            dim=64,
            timeout_ms=3000,
            base_url="https://generativelanguage.googleapis.com",
            gemini_api_key="",
        )

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_embedder(
            provider="gemini",
            model="gemini-embedding-001",
            dim=768,
            timeout_ms=3000,
            base_url="https://generativelanguage.googleapis.com",
            gemini_api_key="",
        )

    with pytest.raises(ValueError, match="Unsupported EMBEDDING_PROVIDER"):
        build_embedder(
            provider="unknown",
            model="gemini-embedding-001",
            dim=768,
            timeout_ms=3000,
            base_url="https://generativelanguage.googleapis.com",
            gemini_api_key="",
        )


def test_migration_012_vector_768_and_admin_cache_stats_auth():
    applied = _psql("SELECT filename FROM schema_migrations WHERE filename = '012_semantic_cache_vector_768.sql';")
    assert applied == "012_semantic_cache_vector_768.sql"

    col_type = _psql(
        "SELECT format_type(a.atttypid, a.atttypmod) "
        "FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid "
        "WHERE c.relname = 'response_cache' AND a.attname = 'embedding' AND NOT a.attisdropped;"
    )
    assert col_type == "vector(768)"

    hnsw_idx = _psql("SELECT indexname FROM pg_indexes WHERE tablename = 'response_cache' AND indexname = 'idx_response_cache_semantic_hnsw';")
    assert hnsw_idx == "idx_response_cache_semantic_hnsw"

    # Admin cache stats requires X-Admin-Key regardless of EVAL_HOOKS_ENABLED
    r_unauth = httpx.get(f"{BASE_URL}/api/admin/cache/stats", timeout=10.0)
    assert r_unauth.status_code == 401
    r_ok = httpx.get(f"{BASE_URL}/api/admin/cache/stats", headers={"X-Admin-Key": ADMIN_KEY}, timeout=10.0)
    assert r_ok.status_code == 200, r_ok.text
    body = r_ok.json()
    assert "hit_rate" in body and "active_cache_entries" in body


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_runtime_cache_hit_rate_metric_exact_and_bypass():
    tid, api_key = _create_team({"budget_inr": 100, "rpm": 60})
    prompt = {"model": "auto", "messages": [{"role": "user", "content": "step4 runtime cache stats check"}]}

    # 1. MISS
    r1 = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json=prompt, timeout=10.0)
    assert r1.status_code == 200 and r1.headers.get("x-tomato-cache") == "MISS"

    # 2. Exact HIT
    r2 = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json=prompt, timeout=10.0)
    assert r2.status_code == 200 and r2.headers.get("x-tomato-cache") == "HIT"

    # 3. Exact HIT again
    r3 = httpx.post(f"{BASE_URL}/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json=prompt, timeout=10.0)
    assert r3.status_code == 200 and r3.headers.get("x-tomato-cache") == "HIT"

    # 4. BYPASS
    r4 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Cache-Control": "no-cache"},
        json=prompt,
        timeout=10.0,
    )
    assert r4.status_code == 200 and r4.headers.get("x-tomato-cache") == "BYPASS"

    for resp in (r1, r2, r3, r4):
        _wait_for_trace(resp.headers["x-tomato-trace-id"])

    r_admin = httpx.get(
        f"{BASE_URL}/api/admin/cache/stats",
        headers={"X-Admin-Key": ADMIN_KEY},
        params={"team_id": tid, "window_hours": 1},
        timeout=10.0,
    )
    assert r_admin.status_code == 200, r_admin.text
    stats = r_admin.json()
    assert stats["team_id"] == tid
    assert stats["total_requests"] == 4
    assert stats["misses"] == 1
    assert stats["hits_exact"] == 2
    assert stats["hits_semantic"] == 0
    assert stats["hits_total"] == 2
    assert stats["bypasses"] == 1
    assert stats["eligible_requests"] == 3
    assert stats["hit_rate"] == round(2 / 3, 6)
    assert stats["overall_hit_rate"] == 0.5
    assert stats["active_cache_entries"] == 1
    assert stats["total_cached_hits"] == 2
    assert stats["embedder_ids"] == ["local_hash_v1:768"]

    r_eval = httpx.get(
        f"{BASE_URL}/api/eval/cache/stats",
        params={"team_id": tid, "window_hours": 1},
        timeout=10.0,
    )
    assert r_eval.status_code == 200, r_eval.text
    assert r_eval.json() == stats


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") != "1", reason="Run separately with EVAL_HOOKS_ENABLED=false and TEST_HOOKS_DISABLED=1")
def test_eval_cache_stats_returns_404_when_disabled():
    r = httpx.get(f"{BASE_URL}/api/eval/cache/stats", timeout=5.0)
    assert r.status_code == 404


def test_scope_hash_entity_guard_unit():
    p1 = {"messages": [{"role": "user", "content": "Track order ORD-1001"}]}
    p2 = {"messages": [{"role": "user", "content": "Check status of order ORD-1001"}]}
    p3 = {"messages": [{"role": "user", "content": "Track order ORD-9999"}]}
    assert compute_scope_hash("auto", [], p1) == compute_scope_hash("auto", [], p2)
    assert compute_scope_hash("auto", [], p1) != compute_scope_hash("auto", [], p3)
