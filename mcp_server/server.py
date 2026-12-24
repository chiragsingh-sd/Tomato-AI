"""Read-only MCP server (official Python SDK) for Tomato AI observability.

Exposes 6 strictly read-only tools backed by control-plane /api/admin/* endpoints:
- top_spending_team_yesterday
- team_spend
- provider_health
- cache_stats
- slowest_routes
- explain_trace

Supports both Streamable HTTP (protected by Bearer token) and stdio transport
against any local or live deployment URL.
"""

from __future__ import annotations

import argparse
import hmac
import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

mcp = FastMCP("tomato-ai-readonly", streamable_http_path="/mcp")


def _base_url() -> str:
    return os.getenv("TOMATO_CONTROL_PLANE_URL", os.getenv("TOMATO_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")


def _admin_key() -> str:
    return os.getenv("TOMATO_ADMIN_KEY", os.getenv("ADMIN_API_KEY", "")).strip()


def _mcp_token() -> str:
    return (os.getenv("MCP_API_TOKEN", "").strip() or _admin_key())


async def _get_admin_json(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    key = _admin_key()
    if not key:
        raise RuntimeError("ADMIN_API_KEY / TOMATO_ADMIN_KEY is not configured.")
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{_base_url()}{path}",
            headers={"X-Admin-Key": key},
            params=params,
        )
        resp.raise_for_status()
        return resp.json()


@mcp.tool()
async def top_spending_team_yesterday() -> dict[str, Any]:
    """Return which team spent the most yesterday (UTC) plus top-5 leaderboard."""
    return await _get_admin_json("/api/admin/teams/top-spend-yesterday")


@mcp.tool()
async def team_spend(team_id: int, window_hours: int = 24) -> dict[str, Any]:
    """Return spend, token usage, budget utilization, and error rate for a team."""
    data = await _get_admin_json(
        "/api/admin/metrics/overview",
        params={"team_id": int(team_id), "window_hours": int(window_hours)},
    )
    return {
        "team_id": int(team_id),
        "window_hours": data.get("window_hours"),
        "kpis": data.get("kpis"),
        "spend_by_team": data.get("spend_by_team"),
    }


@mcp.tool()
async def provider_health() -> dict[str, Any]:
    """Return circuit breaker state, failure counts, and 429 cooldowns per provider."""
    return await _get_admin_json("/api/admin/providers/health")


@mcp.tool()
async def cache_stats(team_id: int | None = None, window_hours: int = 24) -> dict[str, Any]:
    """Return semantic/exact cache hit rates, active entries, and embedder IDs."""
    params: dict[str, Any] = {"window_hours": int(window_hours)}
    if team_id is not None:
        params["team_id"] = int(team_id)
    return await _get_admin_json("/api/admin/cache/stats", params=params)


@mcp.tool()
async def slowest_routes(window_hours: int = 24, limit: int = 10) -> dict[str, Any]:
    """Return provider/model and policy routes sorted by p95 latency descending."""
    data = await _get_admin_json(
        "/api/admin/metrics/overview",
        params={"window_hours": int(window_hours)},
    )
    by_pm = sorted(
        data.get("by_provider_model", []),
        key=lambda r: float(r.get("p95_ms") or 0),
        reverse=True,
    )[: max(1, min(50, int(limit)))]
    by_pol = sorted(
        data.get("by_policy", []),
        key=lambda r: float(r.get("p95_ms") or 0),
        reverse=True,
    )[: max(1, min(50, int(limit)))]
    return {
        "window_hours": data.get("window_hours"),
        "slowest_provider_models": by_pm,
        "slowest_policies": by_pol,
    }


@mcp.tool()
async def explain_trace(trace_id: str) -> dict[str, Any]:
    """Return a sanitized explanation of a request trace (no raw prompts or PII)."""
    t = await _get_admin_json(f"/api/admin/traces/{trace_id.strip()}")
    summary_parts = [
        f"outcome={t.get('outcome')}",
        f"status={t.get('status_code')}",
        f"policy={t.get('policy_name') or 'default'}",
        f"provider={t.get('provider')}/{t.get('model_id')}",
        f"cache={t.get('cache_status')}",
        f"fallback={t.get('fallback_used')}",
        f"latency_ms={t.get('latency_ms')}",
        f"cost_inr={t.get('cost_inr')}",
    ]
    if t.get("attempts"):
        summary_parts.append(f"attempts=[{t['attempts']}]")
    if t.get("schema_repair_attempted"):
        summary_parts.append(f"schema_repaired={t.get('schema_repaired')}")
    if t.get("redacted_counts"):
        summary_parts.append(f"redacted={t['redacted_counts']}")
    return {
        "explanation": "; ".join(summary_parts),
        "trace": t,
    }


class _BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.url.path == "/health":
            return JSONResponse({"status": "ok", "service": "mcp-server"})
        expected = _mcp_token()
        if not expected:
            return JSONResponse(status_code=503, content={"detail": "MCP auth token is not configured."})
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-mcp-token", "").strip()
        if not token or not hmac.compare_digest(token, expected):
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing MCP Bearer token."})
        return await call_next(request)


def build_http_app():
    app = mcp.streamable_http_app()
    app.add_middleware(_BearerAuthMiddleware)
    return app


http_app = build_http_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Tomato AI Read-Only MCP Server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
