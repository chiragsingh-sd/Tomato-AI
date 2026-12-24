from decimal import Decimal
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import httpx
import pytest

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evals.runner import evaluate_matrix_expectation, summarize_matrix_cells  # noqa: E402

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


def test_matrix_expectation_and_summary_deltas_unit():
    ok, fails = evaluate_matrix_expectation('{"decision":"approve","tier":"priority"}', {"json_equals": {"decision": "approve", "tier": "priority"}})
    assert ok and not fails
    bad, b_fails = evaluate_matrix_expectation("not json", {"json_equals": {"a": 1}})
    assert not bad and b_fails

    cells = [
        {"prompt_version": 1, "model": "mock-a-model", "accuracy": 0.5, "p95_ms": 50, "total_cost_inr": "0.10"},
        {"prompt_version": 2, "model": "mock-a-model", "accuracy": 1.0, "p95_ms": 40, "total_cost_inr": "0.12"},
        {"prompt_version": 1, "model": "mock-b-model", "accuracy": 0.5, "p95_ms": 30, "total_cost_inr": "0.05"},
        {"prompt_version": 2, "model": "mock-b-model", "accuracy": 0.75, "p95_ms": 25, "total_cost_inr": "0.06"},
    ]
    summary = summarize_matrix_cells(cells, [1, 2], ["mock-a-model", "mock-b-model"])
    assert summary["cell_count"] == 4
    assert summary["best_accuracy"]["prompt_version"] == 2
    assert summary["best_accuracy"]["model"] == "mock-a-model"
    assert summary["lowest_cost"]["model"] == "mock-b-model"
    assert summary["fastest_p95"]["p95_ms"] == 25
    assert summary["deltas_v2_minus_v1"]["mock-a-model"]["accuracy_delta"] == 0.5
    assert summary["deltas_v2_minus_v1"]["mock-b-model"]["accuracy_delta"] == 0.25


def test_eval_matrix_2x2_background_job_and_persistence():
    admin_hdrs = {"X-Admin-Key": ADMIN_KEY}
    # Admin gating + 404 check
    assert httpx.get(f"{BASE_URL}/api/admin/evals/runs", timeout=5.0).status_code == 401
    assert httpx.get(f"{BASE_URL}/api/admin/evals/runs/missing-id", headers=admin_hdrs, timeout=5.0).status_code == 404

    prompt_name = f"matrix-prompt-{uuid.uuid4().hex[:8]}"
    r_p1 = httpx.post(
        f"{BASE_URL}/api/admin/prompts",
        headers=admin_hdrs,
        json={"name": prompt_name, "template": "PROMPT_V1 mode={{policy_mode}}"},
        timeout=10.0,
    )
    assert r_p1.status_code == 201, r_p1.text
    r_p2 = httpx.post(
        f"{BASE_URL}/api/admin/prompts/{prompt_name}/versions",
        headers=admin_hdrs,
        json={"template": "PROMPT_V2 mode={{policy_mode}}"},
        timeout=10.0,
    )
    assert r_p2.status_code == 201, r_p2.text

    # Temporary pricing so matrix reports non-zero INR cost
    _psql(
        """
        INSERT INTO provider_models (provider, model_id, input_usd_per_1m, output_usd_per_1m, enabled)
        VALUES
            ('mock-a', 'mock-a-model', 1.0000, 2.0000, true),
            ('mock-b', 'mock-b-model', 0.5000, 1.0000, true)
        ON CONFLICT (provider, model_id) DO UPDATE SET
            input_usd_per_1m = EXCLUDED.input_usd_per_1m,
            output_usd_per_1m = EXCLUDED.output_usd_per_1m,
            enabled = true;
        """
    )
    try:
        r_start = httpx.post(
            f"{BASE_URL}/api/admin/evals/runs",
            headers=admin_hdrs,
            json={
                "prompt_name": prompt_name,
                "prompt_versions": [1, 2],
                "models": ["mock-a-model", "mock-b-model"],
                "dataset_name": "prompt_matrix.jsonl",
            },
            timeout=10.0,
        )
        assert r_start.status_code == 202, r_start.text
        run_id = r_start.json()["id"]
        assert r_start.json()["status"] in ("queued", "running")

        deadline = time.monotonic() + 20.0
        final = None
        while time.monotonic() < deadline:
            r_poll = httpx.get(f"{BASE_URL}/api/admin/evals/runs/{run_id}", headers=admin_hdrs, timeout=5.0)
            assert r_poll.status_code == 200
            data = r_poll.json()
            if data["status"] in ("completed", "failed"):
                final = data
                break
            time.sleep(0.25)

        assert final is not None, "eval matrix job did not finish within 20s"
        assert final["status"] == "completed", final.get("error")
        assert len(final["results"]) == 4

        by_key = {(c["prompt_version"], c["model"]): c for c in final["results"]}
        assert by_key[(1, "mock-a-model")]["accuracy"] == 0.5
        assert by_key[(1, "mock-b-model")]["accuracy"] == 0.5
        assert by_key[(2, "mock-a-model")]["accuracy"] == 1.0
        assert by_key[(2, "mock-b-model")]["accuracy"] == 0.75
        assert Decimal(by_key[(2, "mock-a-model")]["total_cost_inr"]) > Decimal("0")
        assert by_key[(2, "mock-a-model")]["total_tokens"] > 0
        assert final["summary"]["best_accuracy"]["prompt_version"] == 2
        assert final["summary"]["best_accuracy"]["model"] == "mock-a-model"
        assert final["summary"]["deltas_v2_minus_v1"]["mock-a-model"]["accuracy_delta"] == 0.5
        assert final["summary"]["deltas_v2_minus_v1"]["mock-b-model"]["accuracy_delta"] == 0.25

        # Ephemeral API key was revoked when job finished
        revoked = _psql(f"SELECT revoked_at IS NOT NULL FROM api_keys WHERE label = 'eval-run:{run_id}';")
        assert revoked == "t"

        # Persisted in list endpoint
        r_list = httpx.get(f"{BASE_URL}/api/admin/evals/runs", headers=admin_hdrs, timeout=5.0)
        assert r_list.status_code == 200
        assert any(r["id"] == run_id for r in r_list.json()["runs"])
    finally:
        _psql(
            "DELETE FROM provider_models WHERE (provider = 'mock-a' AND model_id = 'mock-a-model') "
            "OR (provider = 'mock-b' AND model_id = 'mock-b-model');"
        )
