"""Part 2.3: Admin UI (G1) & admin API tests for teams, keys, budgets, and policies."""

from __future__ import annotations

import os
from pathlib import Path
import uuid

import httpx
import pytest

BASE_URL = os.environ.get("TOMATO_BASE_URL", "http://127.0.0.1:8080")
ROOT = Path(__file__).resolve().parents[1]


def _get_admin_key() -> str:
    for var in ("TOMATO_ADMIN_KEY", "ADMIN_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and line.startswith("ADMIN_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return "mock-admin-key-not-for-prod"


def test_admin_page_served_and_api_requires_admin_auth() -> None:
    admin_key = _get_admin_key()
    assert admin_key, "ADMIN_API_KEY must be configured in .env or environment"

    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        page = client.get("/admin")
        assert page.status_code == 200
        assert "Tomato AI Admin" in page.text
        assert "/api/admin/teams" in page.text
        assert "/api/admin/policies" in page.text

        unauth_teams = client.get("/api/admin/teams")
        assert unauth_teams.status_code == 401
        unauth_pols = client.get("/api/admin/policies")
        assert unauth_pols.status_code == 401


def test_admin_teams_budgets_keys_and_policies_flow() -> None:
    admin_key = _get_admin_key()
    assert admin_key
    headers = {"X-Admin-Key": admin_key}
    suffix = uuid.uuid4().hex[:8]
    team_name = f"admin-ui-team-{suffix}"
    policy_name = f"admin-ui-pol-{suffix}"

    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        # 1. Upsert policy via /api/admin/policies
        pol_put = client.put(
            "/api/admin/policies",
            headers=headers,
            json={
                "name": policy_name,
                "strategy": "manual",
                "candidates": [{"provider": "mock-b", "model": "mock-b-model"}],
                "description": "Created via Admin UI API",
            },
        )
        assert pol_put.status_code == 200, pol_put.text

        pol_list = client.get("/api/admin/policies", headers=headers)
        assert pol_list.status_code == 200
        assert any(p["name"] == policy_name for p in pol_list.json()["policies"])

        # 2. Create team via /api/admin/teams
        created = client.post(
            "/api/admin/teams",
            headers=headers,
            json={
                "rpm": 25,
                "budget_inr": 50.0,
                "token_budget": 10000,
                "routing_policy": policy_name,
            },
        )
        assert created.status_code == 201, created.text
        team_id = created.json()["team_id"]
        api_key = created.json()["api_key"]
        assert api_key.startswith("tmt_")

        # 3. Verify listed in /api/admin/teams and update budget/rpm via PATCH
        listed = client.get("/api/admin/teams", headers=headers)
        assert listed.status_code == 200
        match = [t for t in listed.json()["teams"] if t["id"] == team_id]
        assert len(match) == 1
        assert match[0]["rpm"] == 25
        assert match[0]["token_budget"] == 10000

        patched = client.patch(
            f"/api/admin/teams/{team_id}",
            headers=headers,
            json={"rpm": 80, "budget_inr": 120.5, "token_budget": 20000},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["rpm"] == 80
        assert patched.json()["budget_inr"] == 120.5
        assert patched.json()["token_budget"] == 20000

        # 4. Verify team key works against gateway and routes via assigned policy
        chat = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "hello admin ui"}]},
        )
        assert chat.status_code == 200, chat.text
        assert chat.json()["model"] == "mock-b-model"
