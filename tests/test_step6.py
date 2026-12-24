import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import httpx
import pytest

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
GATEWAY_DIR = str(Path(__file__).resolve().parent.parent / "gateway")
for _p in (ROOT_DIR, GATEWAY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.prompts import MissingPromptVariableError, render_prompt_template  # noqa: E402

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


def test_render_prompt_template_safe_regex_unit():
    out = render_prompt_template("Hello {{ user }}, team={{team}}. {{2+2}}", ["user", "team"], {"user": "Asha", "team": "Refunds"})
    assert out == "Hello Asha, team=Refunds. {{2+2}}"
    with pytest.raises(MissingPromptVariableError) as exc:
        render_prompt_template("Hi {{name}}", ["name"], {})
    assert exc.value.variable == "name"


@pytest.mark.skipif(os.getenv("TEST_HOOKS_DISABLED") == "1", reason="Requires EVAL_HOOKS_ENABLED=true")
def test_prompt_registry_crud_promote_live_cache_isolation_and_trace():
    prompt_name = f"step6-prompt-{uuid.uuid4().hex[:8]}"
    admin_hdrs = {"X-Admin-Key": ADMIN_KEY}

    # Admin endpoints require X-Admin-Key
    assert httpx.get(f"{BASE_URL}/api/admin/prompts", timeout=5.0).status_code == 401

    # 1. Create prompt + v1
    r_create = httpx.post(
        f"{BASE_URL}/api/admin/prompts",
        headers=admin_hdrs,
        json={
            "name": prompt_name,
            "description": "Step 6 test prompt",
            "template": "V1_GUIDE tone={{tone}}",
        },
        timeout=10.0,
    )
    assert r_create.status_code == 201, r_create.text
    assert r_create.json()["active_version"] == 1
    assert r_create.json()["version"]["variables"] == ["tone"]

    # Duplicate name -> 409
    r_dup = httpx.post(
        f"{BASE_URL}/api/admin/prompts",
        headers=admin_hdrs,
        json={"name": prompt_name, "template": "dup"},
        timeout=10.0,
    )
    assert r_dup.status_code == 409

    # 2. Create v2 (does NOT auto-promote)
    r_v2 = httpx.post(
        f"{BASE_URL}/api/admin/prompts/{prompt_name}/versions",
        headers=admin_hdrs,
        json={"template": "V2_GUIDE tone={{tone}}"},
        timeout=10.0,
    )
    assert r_v2.status_code == 201, r_v2.text
    assert r_v2.json()["version"] == 2

    r_get = httpx.get(f"{BASE_URL}/api/admin/prompts/{prompt_name}", headers=admin_hdrs, timeout=10.0)
    assert r_get.status_code == 200
    assert r_get.json()["active_version"] == 1
    assert len(r_get.json()["versions"]) == 2

    # 3. Call gateway with v1 active; verify tomato_prompt stripped upstream
    _tid, api_key = _create_team({"budget_inr": 100, "rpm": 60})
    gw_hdrs = {"Authorization": f"Bearer {api_key}", "X-Mock-Inspect": "true"}
    body = {
        "model": "mock-a-model",
        "tomato_prompt": {"name": prompt_name, "variables": {"tone": "concise"}},
        "messages": [{"role": "user", "content": "[mock_echo_system]"}],
    }
    r1 = httpx.post(f"{BASE_URL}/v1/chat/completions", headers=gw_hdrs, json=body, timeout=10.0)
    assert r1.status_code == 200, r1.text
    assert r1.headers.get("x-mock-saw-tomato-prompt") == "false"
    assert r1.headers.get("x-tomato-cache") == "MISS"
    assert "V1_GUIDE tone=concise" in r1.json()["choices"][0]["message"]["content"]

    # Exact repeat hits cache for v1
    r1_hit = httpx.post(f"{BASE_URL}/v1/chat/completions", headers=gw_hdrs, json=body, timeout=10.0)
    assert r1_hit.status_code == 200
    assert r1_hit.headers.get("x-tomato-cache") == "HIT"
    assert "V1_GUIDE tone=concise" in r1_hit.json()["choices"][0]["message"]["content"]

    # 4. Promote v2 — MUST take effect on the very next request with ZERO restart and NO v1 cache leak!
    r_prom = httpx.post(
        f"{BASE_URL}/api/admin/prompts/{prompt_name}/promote",
        headers=admin_hdrs,
        json={"version": 2},
        timeout=10.0,
    )
    assert r_prom.status_code == 200, r_prom.text
    assert r_prom.json()["previous_version"] == 1
    assert r_prom.json()["active_version"] == 2

    r2 = httpx.post(f"{BASE_URL}/v1/chat/completions", headers=gw_hdrs, json=body, timeout=10.0)
    assert r2.status_code == 200, r2.text
    assert r2.headers.get("x-tomato-cache") == "MISS"
    assert "V2_GUIDE tone=concise" in r2.json()["choices"][0]["message"]["content"]

    # 5. Missing required variable -> 400; unknown prompt -> 404
    r_miss = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers=gw_hdrs,
        json={
            "model": "mock-a-model",
            "tomato_prompt": {"name": prompt_name, "variables": {}},
            "messages": [{"role": "user", "content": "hi"}],
        },
        timeout=10.0,
    )
    assert r_miss.status_code == 400
    assert r_miss.json()["error"]["code"] == "missing_prompt_variable"

    r_404 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers=gw_hdrs,
        json={
            "model": "mock-a-model",
            "tomato_prompt": {"name": "no-such-prompt-xyz"},
            "messages": [{"role": "user", "content": "hi"}],
        },
        timeout=10.0,
    )
    assert r_404.status_code == 404
    assert r_404.json()["error"]["code"] == "prompt_not_found"

    # 6. Traces carry prompt_name + prompt_version
    t1 = _wait_for_trace(r1.headers["x-tomato-trace-id"])
    t2 = _wait_for_trace(r2.headers["x-tomato-trace-id"])
    assert t1["prompt_name"] == prompt_name and t1["prompt_version"] == 1
    assert t2["prompt_name"] == prompt_name and t2["prompt_version"] == 2
