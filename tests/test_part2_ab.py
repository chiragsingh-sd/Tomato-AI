"""Part 2.4: Weighted sticky A/B routing, feedback endpoint, and comparison report tests."""

from __future__ import annotations

import os
import uuid

import httpx

BASE_URL = os.environ.get("TOMATO_BASE_URL", "http://127.0.0.1:8080")
ADMIN_KEY = os.environ.get("TOMATO_ADMIN_KEY", "mock-admin-key-not-for-prod")


def test_ab_weighted_sticky_routing_feedback_and_comparison() -> None:
    admin_headers = {"X-Admin-Key": ADMIN_KEY}
    exp_name = f"ab-exp-{uuid.uuid4().hex[:8]}"

    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        # 1. Create dedicated team via admin API
        team_resp = client.post(
            "/api/admin/teams",
            headers=admin_headers,
            json={"rpm": 200, "budget_inr": 100.0},
        )
        assert team_resp.status_code == 201, team_resp.text
        team_id = team_resp.json()["team_id"]
        api_key = team_resp.json()["api_key"]
        auth_headers = {"Authorization": f"Bearer {api_key}"}

        # 2. Create 50/50 A/B experiment scoped to this team
        exp_resp = client.post(
            "/api/admin/ab/experiments",
            headers=admin_headers,
            json={
                "name": exp_name,
                "team_id": team_id,
                "variant_a_provider": "mock-a",
                "variant_a_model": "mock-a-model",
                "weight_a": 50,
                "variant_b_provider": "mock-b",
                "variant_b_model": "mock-b-model",
                "weight_b": 50,
            },
        )
        assert exp_resp.status_code == 201, exp_resp.text
        exp_id = exp_resp.json()["id"]

        try:
            # 3. Verify stickiness for a single user
            sticky_variants = set()
            for idx in range(3):
                r = client.post(
                    "/v1/chat/completions",
                    headers={**auth_headers, "X-Tomato-User-Id": "sticky-user-42"},
                    json={"model": "auto", "messages": [{"role": "user", "content": f"sticky check {idx}"}]},
                )
                assert r.status_code == 200, r.text
                assert r.headers.get("X-Tomato-AB-Experiment") == exp_name
                sticky_variants.add(r.headers.get("X-Tomato-AB-Variant"))
            assert len(sticky_variants) == 1

            # 4. Send requests across 20 users so both A and B receive traffic
            traces_by_variant: dict[str, list[str]] = {"A": [], "B": []}
            for u in range(20):
                r = client.post(
                    "/v1/chat/completions",
                    headers={
                        **auth_headers,
                        "X-Tomato-User-Id": f"user-{u}",
                        "X-Tomato-Cache-Control": "no-cache",
                    },
                    json={"model": "auto", "messages": [{"role": "user", "content": f"ab test {u}"}]},
                )
                assert r.status_code == 200, r.text
                var = r.headers.get("X-Tomato-AB-Variant")
                assert var in ("A", "B")
                expected_prov = "mock-a" if var == "A" else "mock-b"
                assert r.headers.get("X-Tomato-Provider") == expected_prov
                traces_by_variant[var].append(r.headers["X-Tomato-Trace-Id"])

            assert len(traces_by_variant["A"]) > 0
            assert len(traces_by_variant["B"]) > 0

            # 5. Submit feedback (+1 for A, -1 for B)
            fb_a = client.post(
                "/v1/feedback",
                headers=auth_headers,
                json={"trace_id": traces_by_variant["A"][0], "score": 1, "comment": "fast and clear"},
            )
            assert fb_a.status_code == 200, fb_a.text
            assert fb_a.json()["variant"] == "A"

            fb_b = client.post(
                "/v1/feedback",
                headers=auth_headers,
                json={"trace_id": traces_by_variant["B"][0], "score": -1, "comment": "too verbose"},
            )
            assert fb_b.status_code == 200, fb_b.text
            assert fb_b.json()["variant"] == "B"

            # 6. Fetch comparison report
            comp = client.get(f"/api/admin/ab/experiments/{exp_id}/comparison", headers=admin_headers)
            assert comp.status_code == 200, comp.text
            data = comp.json()
            assert data["name"] == exp_name
            for v, expected_score, expected_pos in (("A", 1.0, 1.0), ("B", -1.0, 0.0)):
                stats = data["variants"][v]
                assert stats["requests"] >= len(traces_by_variant[v])
                assert stats["avg_latency_ms"] >= 0
                assert stats["feedback_count"] == 1
                assert stats["avg_score"] == expected_score
                assert stats["positive_rate"] == expected_pos
        finally:
            deact = client.post(
                f"/api/admin/ab/experiments/{exp_id}/deactivate",
                headers=admin_headers,
            )
            assert deact.status_code == 200
