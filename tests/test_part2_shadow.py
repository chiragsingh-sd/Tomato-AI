"""Part 2.5: Bounded async shadow traffic (G3), cost counting, and comparison report tests."""

from __future__ import annotations

import os
import subprocess
import time

import httpx

BASE_URL = os.environ.get("TOMATO_BASE_URL", "http://127.0.0.1:8080")
ADMIN_KEY = os.environ.get("TOMATO_ADMIN_KEY", "mock-admin-key-not-for-prod")
COMPOSE_CMD = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.mock.yml"]


def _psql(sql: str) -> str:
    proc = subprocess.run(
        [*COMPOSE_CMD, "exec", "-T", "postgres", "psql", "-U", "tomato", "-d", "tomato", "-At", "-c", sql],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_shadow_traffic_non_blocking_costed_and_reported() -> None:
    admin_headers = {"X-Admin-Key": ADMIN_KEY}
    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        # Ensure mock-a-model & mock-b-model have non-zero rates during test
        _psql(
            "INSERT INTO provider_models (provider, model_id, input_usd_per_1m, output_usd_per_1m, enabled) "
            "VALUES ('mock-a', 'mock-a-model', 1.0, 2.0, true), ('mock-b', 'mock-b-model', 2.0, 4.0, true) "
            "ON CONFLICT (provider, model_id) DO UPDATE SET "
            "input_usd_per_1m = EXCLUDED.input_usd_per_1m, output_usd_per_1m = EXCLUDED.output_usd_per_1m;"
        )
        team_resp = client.post(
            "/api/admin/teams",
            headers=admin_headers,
            json={"rpm": 60, "budget_inr": 100.0},
        )
        assert team_resp.status_code == 201, team_resp.text
        team_id = team_resp.json()["team_id"]
        api_key = team_resp.json()["api_key"]

        cfg_resp = client.post(
            "/api/admin/shadow/configs",
            headers=admin_headers,
            json={
                "team_id": team_id,
                "candidate_provider": "mock-b",
                "candidate_model": "mock-b-model",
                "sample_rate": 1.0,
            },
        )
        assert cfg_resp.status_code == 201, cfg_resp.text
        cfg_id = cfg_resp.json()["id"]

        try:
            chat = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "shadow test prompt"}]},
            )
            assert chat.status_code == 200, chat.text
            assert chat.headers.get("X-Tomato-Provider") == "mock-a"
            trace_id = chat.headers["X-Tomato-Trace-Id"]

            # Poll shadow report until async shadow task completes
            report = None
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                rep_resp = client.get(
                    f"/api/admin/shadow/report?team_id={team_id}",
                    headers=admin_headers,
                )
                assert rep_resp.status_code == 200, rep_resp.text
                candidate = rep_resp.json()
                if candidate["total_runs"] >= 1:
                    report = candidate
                    break
                time.sleep(0.2)

            assert report is not None, "Shadow run did not finish within 8s"
            assert report["total_runs"] == 1
            assert report["succeeded_runs"] == 1
            assert report["failed_runs"] == 0
            assert report["primary_total_cost_inr"] > 0
            assert report["shadow_total_cost_inr"] > 0
            assert len(report["by_model"]) == 1
            assert report["by_model"][0]["provider"] == "mock-b"

            # Verify both primary and :shadow rows exist in usage_ledger
            ledger_count = int(_psql(f"SELECT COUNT(*) FROM usage_ledger WHERE trace_id IN ('{trace_id}', '{trace_id}:shadow');"))
            assert ledger_count == 2
        finally:
            client.post(f"/api/admin/shadow/configs/{cfg_id}/deactivate", headers=admin_headers)
            _psql("DELETE FROM provider_models WHERE model_id IN ('mock-a-model', 'mock-b-model');")
