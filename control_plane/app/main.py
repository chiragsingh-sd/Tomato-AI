import asyncio
from contextlib import asynccontextmanager
from decimal import Decimal
import hmac
import json
import logging
from pathlib import Path
import re
import time
from typing import Literal
import uuid

import asyncpg
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import get_settings
from app.db import create_pool
from shared.keys import generate_api_key
from shared.migrate import run_migrations
from shared.seed_models import seed_provider_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("control_plane")


class EvalTeamRequest(BaseModel):
    rpm: int | None = Field(default=None, ge=1, le=1_000_000)
    budget_inr: float | None = Field(default=None, ge=0, le=9_999_999_999.99, allow_inf_nan=False)
    token_budget: int | None = Field(default=None, ge=0, le=1_000_000_000)
    blocked_topics: list[str] | None = None
    routing_policy: str | None = None
    output_guardrail_mode: Literal["off", "block", "redact"] = "off"
    blocked_output_topics: list[str] | None = None
    redact_output_secrets: bool = False


class AdminKeyRequest(BaseModel):
    label: str | None = Field(default=None, max_length=64)


class PolicyCandidate(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class EvalPolicyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    strategy: Literal["manual", "cheapest", "fastest", "best_quality"] = "manual"
    candidates: list[PolicyCandidate] = Field(default_factory=list)
    description: str = ""


class AdminTeamCreateRequest(BaseModel):
    rpm: int = Field(default=60, ge=1, le=1_000_000)
    budget_inr: float = Field(default=100.0, ge=0, le=9_999_999_999.99, allow_inf_nan=False)
    token_budget: int | None = Field(default=None, ge=0, le=1_000_000_000)
    routing_policy: str | None = None
    blocked_topics: list[str] = Field(default_factory=list)


class AdminTeamUpdateRequest(BaseModel):
    rpm: int | None = Field(default=None, ge=1, le=1_000_000)
    budget_inr: float | None = Field(default=None, ge=0, le=9_999_999_999.99, allow_inf_nan=False)
    token_budget: int | None = Field(default=None, ge=0, le=1_000_000_000)
    clear_token_budget: bool = False
    routing_policy: str | None = None
    blocked_topics: list[str] | None = None


class ABExperimentCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    team_id: int | None = None
    variant_a_provider: str = Field(min_length=1)
    variant_a_model: str = Field(min_length=1)
    weight_a: int = Field(default=50, ge=0, le=100)
    variant_b_provider: str = Field(min_length=1)
    variant_b_model: str = Field(min_length=1)
    weight_b: int = Field(default=50, ge=0, le=100)


class ShadowConfigCreateRequest(BaseModel):
    team_id: int | None = None
    candidate_provider: str = Field(min_length=1)
    candidate_model: str = Field(min_length=1)
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)


def _sanitized_validation_response(exc: ValidationError) -> JSONResponse:
    sanitized_errors = [
        {k: v for k, v in err.items() if k != "input"}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": sanitized_errors})


def _require_eval_hooks(request: Request) -> None:
    if not request.app.state.settings.eval_hooks_enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")


def _require_test_eval_routes(request: Request) -> None:
    if not request.app.state.settings.test_eval_routes_enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")


def _require_admin_auth(request: Request) -> JSONResponse | None:
    configured = request.app.state.settings.admin_api_key.strip()
    if not configured:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Admin API is disabled.", "code": "admin_api_disabled"},
        )
    provided = (request.headers.get("x-admin-key") or "").strip()
    if not provided or not hmac.compare_digest(provided, configured):
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": "Missing or invalid X-Admin-Key.", "code": "invalid_admin_key"},
        )
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.providers = settings.providers
    app.state.db_pool = await create_pool(settings.database_url)
    app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
    applied = await run_migrations(app.state.db_pool, settings.migrations_dir)
    app.state.eval_tasks = set()
    seeded = await seed_provider_models(app.state.db_pool, providers=app.state.providers)
    logger.info(
        "control_plane started eval_hooks_enabled=%s providers=%s migrations_applied=%s models_seeded=%s",
        settings.eval_hooks_enabled,
        [p.name for p in app.state.providers],
        applied,
        seeded,
    )
    try:
        yield
    finally:
        await app.state.redis.aclose()
        await app.state.db_pool.close()
        logger.info("control_plane stopped")


app = FastAPI(title="Tomato AI Control Plane", lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    async with request.app.state.db_pool.acquire() as conn:
        await conn.fetchval("SELECT 1")
    return {"status": "ok", "service": "control-plane"}


def _normalize_policy_name(raw_name: str | None) -> str | None:
    if raw_name is None:
        return None
    stripped = raw_name.strip()
    if not stripped:
        return None
    canonical = "_".join(stripped.lower().replace("-", " ").split())
    if canonical in ("cheapest", "fastest", "best_quality"):
        return canonical
    return stripped


@app.post("/api/eval/team", status_code=status.HTTP_200_OK)
async def create_eval_team(request: Request) -> JSONResponse:
    _require_eval_hooks(request)
    settings = request.app.state.settings

    # Per-IP fixed-window rate limit on the public eval hook (fails open on RedisError).
    if settings.eval_hook_ip_rpm > 0:
        xff = request.headers.get("x-forwarded-for", "")
        client_ip = (xff.split(",")[0].strip() if xff else "") or (
            request.client.host if request.client else "unknown"
        )
        bucket = int(time.time()) // 60
        ip_key = f"rpm:eval_hook:{client_ip}:{bucket}"
        try:
            redis_cli: Redis = request.app.state.redis
            cnt = await redis_cli.incr(ip_key)
            if cnt == 1:
                await redis_cli.expire(ip_key, 65)
            if cnt > settings.eval_hook_ip_rpm:
                ttl = max(1, int(await redis_cli.ttl(ip_key)))
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    headers={"Retry-After": str(ttl)},
                    content={
                        "error": {
                            "message": "Eval hook IP rate limit exceeded.",
                            "type": "rate_limit_error",
                            "param": None,
                            "code": "rate_limit_exceeded",
                        }
                    },
                )
        except RedisError:
            logger.warning("redis error in eval_hook ip limit failing open")

    raw_body = await request.body()
    if raw_body.strip():
        try:
            payload = EvalTeamRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            return _sanitized_validation_response(exc)
    else:
        payload = EvalTeamRequest()

    effective_rpm = payload.rpm if payload.rpm is not None else settings.eval_team_default_rpm
    effective_budget_inr = (
        payload.budget_inr if payload.budget_inr is not None else settings.eval_team_default_budget_inr
    )
    cap_errors = []
    if effective_rpm > settings.eval_team_max_rpm:
        cap_errors.append(
            {
                "loc": ["body", "rpm"],
                "msg": f"Input should be less than or equal to {settings.eval_team_max_rpm}",
                "type": "less_than_equal",
            }
        )
    if effective_budget_inr > settings.eval_team_max_budget_inr:
        cap_errors.append(
            {
                "loc": ["body", "budget_inr"],
                "msg": f"Input should be less than or equal to {settings.eval_team_max_budget_inr}",
                "type": "less_than_equal",
            }
        )
    if payload.token_budget is not None and payload.token_budget > settings.eval_team_max_token_budget:
        cap_errors.append(
            {
                "loc": ["body", "token_budget"],
                "msg": f"Input should be less than or equal to {settings.eval_team_max_token_budget}",
                "type": "less_than_equal",
            }
        )
    if cap_errors:
        return JSONResponse(status_code=422, content={"detail": cap_errors})

    raw_key, key_prefix, key_hash = generate_api_key()
    blocked_topics = payload.blocked_topics if payload.blocked_topics is not None else []
    blocked_output_topics = (
        payload.blocked_output_topics if payload.blocked_output_topics is not None else []
    )

    routing_policy_norm = _normalize_policy_name(payload.routing_policy)
    daily_cap = Decimal(str(settings.eval_daily_budget_cap_inr))
    async with request.app.state.db_pool.acquire() as conn:
        daily_spend = await conn.fetchval(
            """
            SELECT COALESCE(SUM(ul.cost_inr), 0)
            FROM usage_ledger ul
            JOIN teams t ON t.id = ul.team_id
            WHERE t.is_eval = true
              AND ul.created_at >= date_trunc('day', NOW())
            """
        )
        if Decimal(str(daily_spend or 0)) >= daily_cap:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"X-Should-Retry": "false"},
                content={
                    "detail": "Global daily eval budget cap exceeded.",
                    "code": "eval_daily_cap_exceeded",
                },
            )

        if routing_policy_norm is not None:
            exists = await conn.fetchval(
                "SELECT 1 FROM routing_policies WHERE name = $1",
                routing_policy_norm,
            )
            if not exists:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Unknown routing_policy '{routing_policy_norm}'."},
                )

        async with conn.transaction():
            team_id = await conn.fetchval(
                """
                INSERT INTO teams (
                    rpm,
                    budget_inr,
                    token_budget,
                    blocked_topics,
                    routing_policy,
                    output_guardrail_mode,
                    blocked_output_topics,
                    redact_output_secrets,
                    is_eval
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, true)
                RETURNING id
                """,
                effective_rpm,
                effective_budget_inr,
                payload.token_budget,
                blocked_topics,
                routing_policy_norm,
                payload.output_guardrail_mode,
                blocked_output_topics,
                payload.redact_output_secrets,
            )
            await conn.execute(
                """
                INSERT INTO api_keys (team_id, key_prefix, key_hash)
                VALUES ($1, $2, $3)
                """,
                team_id,
                key_prefix,
                key_hash,
            )

    # Never log raw API keys or key prefixes.
    logger.info("eval.team.created team_id=%s", team_id)
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"api_key": raw_key, "team_id": team_id},
    )


@app.get("/api/eval/team/{team_id}/usage")
async def get_eval_team_usage(team_id: int, request: Request) -> JSONResponse:
    _require_test_eval_routes(request)
    async with request.app.state.db_pool.acquire() as conn:
        team_row = await conn.fetchrow(
            """
            SELECT id, rpm, budget_inr, spent_inr, token_budget, tokens_used, tokens_reserved, blocked_topics
            FROM teams
            WHERE id = $1
            """,
            team_id,
        )
        if team_row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Team not found")

        agg = await conn.fetchrow(
            """
            SELECT
                COUNT(*) AS ledger_count,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(visible_completion_tokens), 0) AS visible_completion_tokens,
                COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                COALESCE(SUM(billable_output_tokens), 0) AS billable_output_tokens,
                COALESCE(SUM(cost_usd), 0) AS total_cost_usd,
                COALESCE(SUM(cost_inr), 0) AS total_cost_inr
            FROM usage_ledger
            WHERE team_id = $1
            """,
            team_id,
        )
        recent_rows = await conn.fetch(
            """
            SELECT trace_id, provider, model_id, prompt_tokens, visible_completion_tokens,
                   reasoning_tokens, billable_output_tokens, cost_usd, cost_inr
            FROM usage_ledger
            WHERE team_id = $1
            ORDER BY id DESC
            LIMIT 20
            """,
            team_id,
        )

    return JSONResponse(
        content={
            "team_id": int(team_row["id"]),
            "rpm": int(team_row["rpm"]) if team_row["rpm"] is not None else None,
            "budget_inr": str(team_row["budget_inr"]) if team_row["budget_inr"] is not None else None,
            "spent_inr": str(team_row["spent_inr"]),
            "token_budget": int(team_row["token_budget"]) if team_row["token_budget"] is not None else None,
            "tokens_used": int(team_row["tokens_used"]),
            "tokens_reserved": int(team_row["tokens_reserved"]),
            "total_tokens": int(agg["prompt_tokens"]) + int(agg["billable_output_tokens"]),
            "blocked_topics": list(team_row["blocked_topics"] or []),
            "ledger_count": int(agg["ledger_count"]),
            "prompt_tokens": int(agg["prompt_tokens"]),
            "visible_completion_tokens": int(agg["visible_completion_tokens"]),
            "reasoning_tokens": int(agg["reasoning_tokens"]),
            "billable_output_tokens": int(agg["billable_output_tokens"]),
            "total_cost_usd": str(agg["total_cost_usd"]),
            "total_cost_inr": str(agg["total_cost_inr"]),
            "rows": [
                {
                    "trace_id": r["trace_id"],
                    "provider": r["provider"],
                    "model_id": r["model_id"],
                    "prompt_tokens": int(r["prompt_tokens"]),
                    "visible_completion_tokens": int(r["visible_completion_tokens"]),
                    "reasoning_tokens": int(r["reasoning_tokens"]),
                    "billable_output_tokens": int(r["billable_output_tokens"]),
                    "cost_usd": str(r["cost_usd"]),
                    "cost_inr": str(r["cost_inr"]),
                }
                for r in recent_rows
            ],
        }
    )


@app.get("/api/admin/teams/{team_id}/keys")
async def admin_list_team_keys(team_id: int, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        exists = await conn.fetchval("SELECT 1 FROM teams WHERE id = $1", team_id)
        if not exists:
            return JSONResponse(status_code=404, content={"detail": "Team not found"})
        rows = await conn.fetch(
            """
            SELECT id, team_id, label, key_prefix, created_at, revoked_at
            FROM api_keys
            WHERE team_id = $1
            ORDER BY id ASC
            """,
            team_id,
        )
    return JSONResponse(
        content={
            "team_id": team_id,
            "keys": [
                {
                    "id": int(r["id"]),
                    "team_id": int(r["team_id"]),
                    "label": r["label"],
                    "key_prefix": r["key_prefix"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                    "revoked_at": r["revoked_at"].isoformat() if r["revoked_at"] else None,
                    "active": r["revoked_at"] is None,
                }
                for r in rows
            ],
        }
    )


@app.post("/api/admin/teams/{team_id}/keys", status_code=status.HTTP_201_CREATED)
async def admin_create_team_key(team_id: int, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    raw_body = await request.body()
    if raw_body.strip():
        try:
            payload = AdminKeyRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            return _sanitized_validation_response(exc)
    else:
        payload = AdminKeyRequest()

    raw_key, key_prefix, key_hash = generate_api_key()
    async with request.app.state.db_pool.acquire() as conn:
        exists = await conn.fetchval("SELECT 1 FROM teams WHERE id = $1", team_id)
        if not exists:
            return JSONResponse(status_code=404, content={"detail": "Team not found"})
        row = await conn.fetchrow(
            """
            INSERT INTO api_keys (team_id, label, key_prefix, key_hash)
            VALUES ($1, $2, $3, $4)
            RETURNING id, created_at
            """,
            team_id,
            payload.label,
            key_prefix,
            key_hash,
        )
    logger.info("admin.key.created team_id=%s key_id=%s", team_id, int(row["id"]))
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "id": int(row["id"]),
            "team_id": team_id,
            "label": payload.label,
            "key_prefix": key_prefix,
            "api_key": raw_key,
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        },
    )


@app.post("/api/admin/teams/{team_id}/keys/{key_id}/rotate", status_code=status.HTTP_201_CREATED)
async def admin_rotate_team_key(team_id: int, key_id: int, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    raw_body = await request.body()
    if raw_body.strip():
        try:
            payload = AdminKeyRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            return _sanitized_validation_response(exc)
        label_provided = "label" in payload.model_fields_set
    else:
        payload = AdminKeyRequest()
        label_provided = False

    raw_key, key_prefix, key_hash = generate_api_key()
    async with request.app.state.db_pool.acquire() as conn:
        async with conn.transaction():
            target = await conn.fetchrow(
                """
                SELECT id, team_id, label, revoked_at
                FROM api_keys
                WHERE id = $1
                FOR UPDATE
                """,
                key_id,
            )
            if target is None or int(target["team_id"]) != team_id:
                return JSONResponse(status_code=404, content={"detail": "API key not found"})
            if target["revoked_at"] is not None:
                return JSONResponse(
                    status_code=status.HTTP_409_CONFLICT,
                    content={"detail": "API key is already revoked.", "code": "key_already_revoked"},
                )
            new_label = payload.label if label_provided else target["label"]
            await conn.execute("UPDATE api_keys SET revoked_at = NOW() WHERE id = $1", key_id)
            created = await conn.fetchrow(
                """
                INSERT INTO api_keys (team_id, label, key_prefix, key_hash)
                VALUES ($1, $2, $3, $4)
                RETURNING id, created_at
                """,
                team_id,
                new_label,
                key_prefix,
                key_hash,
            )
    logger.info("admin.key.rotated team_id=%s old_key_id=%s new_key_id=%s", team_id, key_id, int(created["id"]))
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "id": int(created["id"]),
            "team_id": team_id,
            "label": new_label,
            "key_prefix": key_prefix,
            "api_key": raw_key,
            "created_at": created["created_at"].isoformat() if created["created_at"] else None,
            "revoked_key_id": key_id,
        },
    )


@app.delete("/api/admin/teams/{team_id}/keys/{key_id}")
async def admin_revoke_team_key(team_id: int, key_id: int, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        async with conn.transaction():
            target = await conn.fetchrow(
                """
                SELECT id, team_id, revoked_at
                FROM api_keys
                WHERE id = $1
                FOR UPDATE
                """,
                key_id,
            )
            if target is None or int(target["team_id"]) != team_id:
                return JSONResponse(status_code=404, content={"detail": "API key not found"})
            already_revoked = target["revoked_at"] is not None
            revoked_at = await conn.fetchval(
                """
                UPDATE api_keys
                SET revoked_at = COALESCE(revoked_at, NOW())
                WHERE id = $1
                RETURNING revoked_at
                """,
                key_id,
            )
    logger.info("admin.key.revoked team_id=%s key_id=%s already_revoked=%s", team_id, key_id, already_revoked)
    return JSONResponse(
        content={
            "id": key_id,
            "team_id": team_id,
            "revoked_at": revoked_at.isoformat() if revoked_at else None,
            "already_revoked": already_revoked,
        }
    )


async def _compute_cache_stats(
    conn,
    *,
    team_id: int | None = None,
    window_hours: int = 24,
) -> dict:
    clamped_hours = max(1, min(720, int(window_hours)))
    if team_id is not None:
        trace_row = await conn.fetchrow(
            """
            SELECT
                COUNT(*)::bigint AS total_requests,
                COUNT(*) FILTER (WHERE cache_status = 'HIT')::bigint AS hits_exact,
                COUNT(*) FILTER (WHERE cache_status = 'HIT_SEMANTIC')::bigint AS hits_semantic,
                COUNT(*) FILTER (WHERE cache_status = 'MISS')::bigint AS misses,
                COUNT(*) FILTER (WHERE cache_status = 'BYPASS')::bigint AS bypasses
            FROM request_traces
            WHERE created_at >= NOW() - ($1 * INTERVAL '1 hour')
              AND team_id = $2
            """,
            clamped_hours,
            int(team_id),
        )
        cache_row = await conn.fetchrow(
            """
            SELECT
                COUNT(*)::bigint AS active_entries,
                COALESCE(SUM(hit_count), 0)::bigint AS total_cached_hits
            FROM response_cache
            WHERE expires_at > NOW()
              AND team_id = $1
            """,
            int(team_id),
        )
        emb_rows = await conn.fetch(
            """
            SELECT DISTINCT embedder_id
            FROM response_cache
            WHERE expires_at > NOW()
              AND team_id = $1
            ORDER BY embedder_id
            """,
            int(team_id),
        )
    else:
        trace_row = await conn.fetchrow(
            """
            SELECT
                COUNT(*)::bigint AS total_requests,
                COUNT(*) FILTER (WHERE cache_status = 'HIT')::bigint AS hits_exact,
                COUNT(*) FILTER (WHERE cache_status = 'HIT_SEMANTIC')::bigint AS hits_semantic,
                COUNT(*) FILTER (WHERE cache_status = 'MISS')::bigint AS misses,
                COUNT(*) FILTER (WHERE cache_status = 'BYPASS')::bigint AS bypasses
            FROM request_traces
            WHERE created_at >= NOW() - ($1 * INTERVAL '1 hour')
            """,
            clamped_hours,
        )
        cache_row = await conn.fetchrow(
            """
            SELECT
                COUNT(*)::bigint AS active_entries,
                COALESCE(SUM(hit_count), 0)::bigint AS total_cached_hits
            FROM response_cache
            WHERE expires_at > NOW()
            """,
        )
        emb_rows = await conn.fetch(
            """
            SELECT DISTINCT embedder_id
            FROM response_cache
            WHERE expires_at > NOW()
            ORDER BY embedder_id
            """,
        )

    total_requests = int(trace_row["total_requests"])
    hits_exact = int(trace_row["hits_exact"])
    hits_semantic = int(trace_row["hits_semantic"])
    misses = int(trace_row["misses"])
    bypasses = int(trace_row["bypasses"])
    hits_total = hits_exact + hits_semantic
    eligible_requests = hits_total + misses
    hit_rate = round(hits_total / eligible_requests, 6) if eligible_requests > 0 else 0.0
    overall_hit_rate = round(hits_total / total_requests, 6) if total_requests > 0 else 0.0

    return {
        "window_hours": clamped_hours,
        "team_id": int(team_id) if team_id is not None else None,
        "total_requests": total_requests,
        "eligible_requests": eligible_requests,
        "hits_exact": hits_exact,
        "hits_semantic": hits_semantic,
        "hits_total": hits_total,
        "misses": misses,
        "bypasses": bypasses,
        "hit_rate": hit_rate,
        "overall_hit_rate": overall_hit_rate,
        "active_cache_entries": int(cache_row["active_entries"]),
        "total_cached_hits": int(cache_row["total_cached_hits"]),
        "embedder_ids": [str(r["embedder_id"]) for r in emb_rows],
    }


@app.get("/api/admin/cache/stats")
async def get_admin_cache_stats(
    request: Request,
    team_id: int | None = None,
    window_hours: int = 24,
):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        return JSONResponse(content=await _compute_cache_stats(conn, team_id=team_id, window_hours=window_hours))


_PROMPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
_PROMPT_VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_PROMPT_VER_REDIS_PREFIX = "prompt:ver:"


class PromptCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=500)
    template: str = Field(min_length=1, max_length=16000)
    variables: list[str] | None = None
    model_hint: str | None = Field(default=None, max_length=128)


class PromptVersionCreateRequest(BaseModel):
    template: str = Field(min_length=1, max_length=16000)
    variables: list[str] | None = None
    model_hint: str | None = Field(default=None, max_length=128)


class PromptPromoteRequest(BaseModel):
    version: int = Field(ge=1, le=1_000_000)


def _extract_prompt_vars(template: str, declared: list[str] | None) -> list[str]:
    extracted = {m.group(1) for m in _PROMPT_VAR_RE.finditer(template)}
    if declared:
        for v in declared:
            clean = str(v).strip()
            if clean:
                extracted.add(clean)
    return sorted(extracted)


async def _set_prompt_active_version_redis(request: Request, name: str, version: int) -> None:
    try:
        await request.app.state.redis.set(f"{_PROMPT_VER_REDIS_PREFIX}{name}", str(int(version)))
    except RedisError:
        logger.warning("prompt.redis_set_failed name=%s version=%s", name, version)


async def _list_prompts_impl(request: Request) -> JSONResponse:
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                p.name,
                p.description,
                p.active_version,
                p.created_at,
                p.updated_at,
                COALESCE(MAX(v.version), 0)::int AS latest_version,
                COUNT(v.id)::int AS version_count
            FROM prompts p
            LEFT JOIN prompt_versions v ON v.prompt_name = p.name
            GROUP BY p.name, p.description, p.active_version, p.created_at, p.updated_at
            ORDER BY p.name ASC
            """
        )
    return JSONResponse(
        content={
            "prompts": [
                {
                    "name": r["name"],
                    "description": r["description"],
                    "active_version": int(r["active_version"]) if r["active_version"] is not None else None,
                    "latest_version": int(r["latest_version"]),
                    "version_count": int(r["version_count"]),
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                    "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                }
                for r in rows
            ]
        }
    )


async def _create_prompt_impl(request: Request) -> JSONResponse:
    import json as _json

    raw_body = await request.body()
    try:
        payload = PromptCreateRequest.model_validate_json(raw_body)
    except ValidationError as exc:
        return _sanitized_validation_response(exc)
    name = payload.name.strip()
    if not _PROMPT_NAME_RE.match(name):
        return JSONResponse(status_code=422, content={"detail": "Invalid prompt name format."})
    vars_list = _extract_prompt_vars(payload.template, payload.variables)
    vars_json = _json.dumps(vars_list)
    try:
        async with request.app.state.db_pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    INSERT INTO prompts (name, description, active_version)
                    VALUES ($1, $2, 1)
                    RETURNING name, description, active_version, created_at, updated_at
                    """,
                    name,
                    payload.description.strip(),
                )
                v_row = await conn.fetchrow(
                    """
                    INSERT INTO prompt_versions (prompt_name, version, template, variables, model_hint)
                    VALUES ($1, 1, $2, $3::jsonb, $4)
                    RETURNING id, version, template, variables, model_hint, created_at
                    """,
                    name,
                    payload.template,
                    vars_json,
                    payload.model_hint.strip() if payload.model_hint else None,
                )
    except asyncpg.UniqueViolationError:
        return JSONResponse(status_code=409, content={"detail": f"Prompt '{name}' already exists."})
    await _set_prompt_active_version_redis(request, name, 1)
    logger.info("prompt.created name=%s version=1", name)
    return JSONResponse(
        status_code=201,
        content={
            "name": row["name"],
            "description": row["description"],
            "active_version": int(row["active_version"]),
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
            "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
            "version": {
                "id": int(v_row["id"]),
                "version": int(v_row["version"]),
                "template": v_row["template"],
                "variables": vars_list,
                "model_hint": v_row["model_hint"],
                "created_at": v_row["created_at"].isoformat() if v_row["created_at"] else None,
            },
        },
    )


async def _get_prompt_impl(request: Request, name: str) -> JSONResponse:
    import json as _json

    clean = name.strip()
    async with request.app.state.db_pool.acquire() as conn:
        p_row = await conn.fetchrow(
            "SELECT name, description, active_version, created_at, updated_at FROM prompts WHERE name = $1",
            clean,
        )
        if p_row is None:
            return JSONResponse(status_code=404, content={"detail": "Prompt not found."})
        v_rows = await conn.fetch(
            """
            SELECT id, version, template, variables, model_hint, created_at
            FROM prompt_versions
            WHERE prompt_name = $1
            ORDER BY version ASC
            """,
            clean,
        )
    versions = []
    for vr in v_rows:
        rv = vr["variables"]
        if isinstance(rv, str):
            rv = _json.loads(rv)
        versions.append(
            {
                "id": int(vr["id"]),
                "version": int(vr["version"]),
                "template": vr["template"],
                "variables": rv if isinstance(rv, list) else [],
                "model_hint": vr["model_hint"],
                "created_at": vr["created_at"].isoformat() if vr["created_at"] else None,
            }
        )
    return JSONResponse(
        content={
            "name": p_row["name"],
            "description": p_row["description"],
            "active_version": int(p_row["active_version"]) if p_row["active_version"] is not None else None,
            "created_at": p_row["created_at"].isoformat() if p_row["created_at"] else None,
            "updated_at": p_row["updated_at"].isoformat() if p_row["updated_at"] else None,
            "versions": versions,
        }
    )


async def _create_prompt_version_impl(request: Request, name: str) -> JSONResponse:
    import json as _json

    clean = name.strip()
    raw_body = await request.body()
    try:
        payload = PromptVersionCreateRequest.model_validate_json(raw_body)
    except ValidationError as exc:
        return _sanitized_validation_response(exc)
    vars_list = _extract_prompt_vars(payload.template, payload.variables)
    vars_json = _json.dumps(vars_list)
    async with request.app.state.db_pool.acquire() as conn:
        async with conn.transaction():
            p_row = await conn.fetchrow("SELECT name FROM prompts WHERE name = $1 FOR UPDATE", clean)
            if p_row is None:
                return JSONResponse(status_code=404, content={"detail": "Prompt not found."})
            next_ver = int(
                await conn.fetchval(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM prompt_versions WHERE prompt_name = $1",
                    clean,
                )
            )
            v_row = await conn.fetchrow(
                """
                INSERT INTO prompt_versions (prompt_name, version, template, variables, model_hint)
                VALUES ($1, $2, $3, $4::jsonb, $5)
                RETURNING id, version, template, variables, model_hint, created_at
                """,
                clean,
                next_ver,
                payload.template,
                vars_json,
                payload.model_hint.strip() if payload.model_hint else None,
            )
            await conn.execute("UPDATE prompts SET updated_at = NOW() WHERE name = $1", clean)
    logger.info("prompt.version_created name=%s version=%s", clean, next_ver)
    return JSONResponse(
        status_code=201,
        content={
            "prompt_name": clean,
            "id": int(v_row["id"]),
            "version": int(v_row["version"]),
            "template": v_row["template"],
            "variables": vars_list,
            "model_hint": v_row["model_hint"],
            "created_at": v_row["created_at"].isoformat() if v_row["created_at"] else None,
        },
    )


async def _promote_prompt_impl(request: Request, name: str) -> JSONResponse:
    clean = name.strip()
    raw_body = await request.body()
    try:
        payload = PromptPromoteRequest.model_validate_json(raw_body)
    except ValidationError as exc:
        return _sanitized_validation_response(exc)
    async with request.app.state.db_pool.acquire() as conn:
        async with conn.transaction():
            p_row = await conn.fetchrow("SELECT name, active_version FROM prompts WHERE name = $1 FOR UPDATE", clean)
            if p_row is None:
                return JSONResponse(status_code=404, content={"detail": "Prompt not found."})
            exists = await conn.fetchval(
                "SELECT 1 FROM prompt_versions WHERE prompt_name = $1 AND version = $2",
                clean,
                payload.version,
            )
            if exists is None:
                return JSONResponse(status_code=404, content={"detail": f"Version {payload.version} not found."})
            prev_ver = int(p_row["active_version"]) if p_row["active_version"] is not None else None
            updated = await conn.fetchrow(
                """
                UPDATE prompts
                SET active_version = $2, updated_at = NOW()
                WHERE name = $1
                RETURNING name, active_version, updated_at
                """,
                clean,
                payload.version,
            )
    await _set_prompt_active_version_redis(request, clean, payload.version)
    logger.info("prompt.promoted name=%s prev=%s active=%s", clean, prev_ver, payload.version)
    return JSONResponse(
        content={
            "name": updated["name"],
            "previous_version": prev_ver,
            "active_version": int(updated["active_version"]),
            "updated_at": updated["updated_at"].isoformat() if updated["updated_at"] else None,
        }
    )


@app.get("/api/admin/prompts")
async def admin_list_prompts(request: Request):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _list_prompts_impl(request)


@app.post("/api/admin/prompts")
async def admin_create_prompt(request: Request):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _create_prompt_impl(request)


@app.get("/api/admin/prompts/{name}")
async def admin_get_prompt(request: Request, name: str):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _get_prompt_impl(request, name)


@app.post("/api/admin/prompts/{name}/versions")
async def admin_create_prompt_version(request: Request, name: str):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _create_prompt_version_impl(request, name)


@app.post("/api/admin/prompts/{name}/promote")
async def admin_promote_prompt(request: Request, name: str):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _promote_prompt_impl(request, name)


@app.get("/api/eval/prompts")
async def eval_list_prompts(request: Request):
    _require_test_eval_routes(request)
    return await _list_prompts_impl(request)


@app.post("/api/eval/prompts")
async def eval_create_prompt(request: Request):
    _require_test_eval_routes(request)
    return await _create_prompt_impl(request)


@app.get("/api/eval/prompts/{name}")
async def eval_get_prompt(request: Request, name: str):
    _require_test_eval_routes(request)
    return await _get_prompt_impl(request, name)


@app.post("/api/eval/prompts/{name}/versions")
async def eval_create_prompt_version(request: Request, name: str):
    _require_test_eval_routes(request)
    return await _create_prompt_version_impl(request, name)


@app.post("/api/eval/prompts/{name}/promote")
async def eval_promote_prompt(request: Request, name: str):
    _require_test_eval_routes(request)
    return await _promote_prompt_impl(request, name)


_SAFE_DATASET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}\.jsonl$")


class EvalMatrixRunRequest(BaseModel):
    prompt_name: str = Field(min_length=1, max_length=64)
    prompt_versions: list[int] = Field(min_length=1, max_length=4)
    models: list[str] = Field(min_length=1, max_length=4)
    dataset_name: str = Field(default="prompt_matrix.jsonl", min_length=1, max_length=70)


def _format_eval_run_row(row, *, include_results: bool) -> dict:
    pv = row["prompt_versions"]
    models = row["models"]
    cfg = row["config"]
    summary = row["summary"]
    results = row["results"]
    if isinstance(pv, str):
        pv = json.loads(pv)
    if isinstance(models, str):
        models = json.loads(models)
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    if isinstance(summary, str):
        summary = json.loads(summary)
    if isinstance(results, str):
        results = json.loads(results)
    out = {
        "id": row["id"],
        "status": row["status"],
        "dataset_name": row["dataset_name"],
        "prompt_name": row["prompt_name"],
        "prompt_versions": pv if isinstance(pv, list) else [],
        "models": models if isinstance(models, list) else [],
        "config": cfg if isinstance(cfg, dict) else {},
        "summary": summary if isinstance(summary, dict) else None,
        "error": row["error"],
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "started_at": row["started_at"].isoformat() if row["started_at"] else None,
        "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
    }
    if include_results:
        out["results"] = results if isinstance(results, list) else []
    return out


async def _execute_eval_matrix_job(
    app: FastAPI,
    run_id: str,
    dataset_path: Path,
    prompt_name: str,
    prompt_versions: list[int],
    models: list[str],
) -> None:
    from evals.runner import classify_eval_run_outcome, run_matrix_eval_async

    settings = app.state.settings
    db_pool = app.state.db_pool
    ephemeral_key_id: int | None = None
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                "UPDATE eval_runs SET status = 'running', started_at = NOW() WHERE id = $1",
                run_id,
            )
            team_id = await conn.fetchval(
                """
                INSERT INTO teams (rpm, budget_inr, is_eval, blocked_topics, routing_policy)
                VALUES (600, 100.00, true, '{}', 'default')
                RETURNING id
                """
            )
            raw_key, key_prefix, key_hash = generate_api_key()
            ephemeral_key_id = await conn.fetchval(
                """
                INSERT INTO api_keys (team_id, key_prefix, key_hash, label)
                VALUES ($1, $2, $3, $4)
                RETURNING id
                """,
                team_id,
                key_prefix,
                key_hash,
                f"eval-run:{run_id}",
            )

        async def _cost_lookup(trace_id: str) -> tuple[Decimal, int] | None:
            async with db_pool.acquire() as conn:
                r = await conn.fetchrow(
                    """
                    SELECT
                        COALESCE(SUM(cost_inr), 0) AS cost_inr,
                        COALESCE(SUM(prompt_tokens + billable_output_tokens), 0)::bigint AS tokens
                    FROM usage_ledger
                    WHERE trace_id = $1 OR trace_id = $2
                    """,
                    trace_id,
                    f"{trace_id}:repair",
                )
            if r is None:
                return None
            return Decimal(str(r["cost_inr"])), int(r["tokens"])

        matrix = await run_matrix_eval_async(
            dataset_path=dataset_path,
            base_url=settings.gateway_internal_url,
            api_key=raw_key,
            prompt_name=prompt_name,
            prompt_versions=prompt_versions,
            models=models,
            cost_lookup_fn=_cost_lookup,
            timeout_s=30.0,
            max_cells=16,
            max_cases=50,
        )
        run_status, run_error = classify_eval_run_outcome(matrix["cells"])
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE eval_runs
                SET status = $2,
                    summary = $3::jsonb,
                    results = $4::jsonb,
                    completed_at = NOW(),
                    error = $5
                WHERE id = $1
                """,
                run_id,
                run_status,
                json.dumps(matrix["summary"]),
                json.dumps(matrix["cells"]),
                run_error,
            )
        logger.info("eval_run.finished run_id=%s status=%s cells=%s", run_id, run_status, len(matrix["cells"]))
    except Exception as exc:
        safe_err = f"{type(exc).__name__}: {str(exc)[:200]}"
        logger.warning("eval_run.failed run_id=%s err=%s", run_id, type(exc).__name__)
        try:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE eval_runs
                    SET status = 'failed', error = $2, completed_at = NOW()
                    WHERE id = $1
                    """,
                    run_id,
                    safe_err,
                )
        except Exception:
            logger.warning("eval_run.status_update_failed run_id=%s", run_id)
    finally:
        if ephemeral_key_id is not None:
            try:
                async with db_pool.acquire() as conn:
                    await conn.execute(
                        "UPDATE api_keys SET revoked_at = NOW() WHERE id = $1 AND revoked_at IS NULL",
                        ephemeral_key_id,
                    )
            except Exception:
                logger.warning("eval_run.key_revoke_failed run_id=%s", run_id)


async def _create_eval_run_impl(request: Request) -> JSONResponse:
    raw_body = await request.body()
    try:
        payload = EvalMatrixRunRequest.model_validate_json(raw_body)
    except ValidationError as exc:
        return _sanitized_validation_response(exc)
    prompt_name = payload.prompt_name.strip()
    if not _PROMPT_NAME_RE.match(prompt_name):
        return JSONResponse(status_code=422, content={"detail": "Invalid prompt_name."})
    versions = [int(v) for v in payload.prompt_versions]
    if any(v < 1 for v in versions):
        return JSONResponse(status_code=422, content={"detail": "prompt_versions must be positive integers."})
    models = [m.strip() for m in payload.models if m.strip()]
    if not models or len(versions) * len(models) > 16:
        return JSONResponse(status_code=422, content={"detail": "Matrix cells must be between 1 and 16."})
    dataset_name = payload.dataset_name.strip()
    if not _SAFE_DATASET_RE.match(dataset_name):
        return JSONResponse(status_code=400, content={"detail": "Invalid dataset_name."})
    datasets_root = Path(request.app.state.settings.evals_datasets_dir).resolve()
    dataset_path = (datasets_root / dataset_name).resolve()
    if dataset_path.parent != datasets_root:
        return JSONResponse(status_code=400, content={"detail": "Invalid dataset_name."})
    if not dataset_path.is_file():
        return JSONResponse(status_code=404, content={"detail": "Dataset not found."})

    run_id = f"run-{uuid.uuid4().hex[:12]}"
    cfg = {"max_cells": 16, "max_cases": 50}
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO eval_runs (id, status, dataset_name, prompt_name, prompt_versions, models, config)
            VALUES ($1, 'queued', $2, $3, $4::jsonb, $5::jsonb, $6::jsonb)
            RETURNING id, status, dataset_name, prompt_name, prompt_versions, models, config,
                      summary, results, error, created_at, started_at, completed_at
            """,
            run_id,
            dataset_name,
            prompt_name,
            json.dumps(versions),
            json.dumps(models),
            json.dumps(cfg),
        )
    task = asyncio.create_task(
        _execute_eval_matrix_job(
            request.app,
            run_id,
            dataset_path,
            prompt_name,
            versions,
            models,
        )
    )
    request.app.state.eval_tasks.add(task)
    task.add_done_callback(request.app.state.eval_tasks.discard)
    logger.info("eval_run.queued run_id=%s prompt=%s versions=%s models=%s", run_id, prompt_name, versions, len(models))
    return JSONResponse(status_code=202, content=_format_eval_run_row(row, include_results=False))


async def _list_eval_runs_impl(request: Request, limit: int = 25) -> JSONResponse:
    clamped = max(1, min(100, int(limit)))
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, status, dataset_name, prompt_name, prompt_versions, models, config,
                   summary, results, error, created_at, started_at, completed_at
            FROM eval_runs
            ORDER BY created_at DESC
            LIMIT $1
            """,
            clamped,
        )
    return JSONResponse(content={"runs": [_format_eval_run_row(r, include_results=False) for r in rows]})


async def _get_eval_run_impl(request: Request, run_id: str) -> JSONResponse:
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id, status, dataset_name, prompt_name, prompt_versions, models, config,
                   summary, results, error, created_at, started_at, completed_at
            FROM eval_runs
            WHERE id = $1
            """,
            run_id.strip(),
        )
    if row is None:
        return JSONResponse(status_code=404, content={"detail": "Eval run not found."})
    return JSONResponse(content=_format_eval_run_row(row, include_results=True))


def _inspect_eval_dataset(path: Path) -> dict:
    case_count = 0
    mock_only = False
    kind = "unknown"
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        case_count += 1
        if "[mock_" in line:
            mock_only = True
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            if obj.get("mock_only") is True:
                mock_only = True
            if kind == "unknown":
                if "case_id" in obj and "messages" in obj:
                    kind = "matrix"
                elif "id" in obj and "steps" in obj:
                    kind = "suite"
    return {
        "name": path.name,
        "case_count": case_count,
        "kind": kind,
        "mock_only": mock_only,
    }


def _list_eval_datasets_impl(request: Request) -> JSONResponse:
    datasets_root = Path(request.app.state.settings.evals_datasets_dir).resolve()
    items: list[dict] = []
    if datasets_root.is_dir():
        for entry in sorted(datasets_root.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_file():
                continue
            if not _SAFE_DATASET_RE.match(entry.name):
                continue
            if entry.resolve().parent != datasets_root:
                continue
            items.append(_inspect_eval_dataset(entry))
    return JSONResponse(content={"datasets": items})


@app.get("/api/admin/evals/datasets")
async def admin_list_eval_datasets(request: Request):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return _list_eval_datasets_impl(request)


@app.post("/api/admin/evals/runs", status_code=202)
async def admin_create_eval_run(request: Request):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _create_eval_run_impl(request)


@app.get("/api/admin/evals/runs")
async def admin_list_eval_runs(request: Request, limit: int = 25):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _list_eval_runs_impl(request, limit=limit)


@app.get("/api/admin/evals/runs/{run_id}")
async def admin_get_eval_run(request: Request, run_id: str):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return await _get_eval_run_impl(request, run_id)


@app.post("/api/eval/runs", status_code=202)
async def eval_create_run(request: Request):
    _require_test_eval_routes(request)
    return await _create_eval_run_impl(request)


@app.get("/api/eval/runs")
async def eval_list_runs(request: Request, limit: int = 25):
    _require_test_eval_routes(request)
    return await _list_eval_runs_impl(request, limit=limit)


@app.get("/api/eval/runs/{run_id}")
async def eval_get_run(request: Request, run_id: str):
    _require_test_eval_routes(request)
    return await _get_eval_run_impl(request, run_id)


_DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"
_ADMIN_HTML_PATH = Path(__file__).resolve().parent / "static" / "admin.html"


@app.get("/dashboard")
async def serve_dashboard():
    return FileResponse(_DASHBOARD_HTML_PATH, media_type="text/html; charset=utf-8")


@app.get("/admin")
async def serve_admin():
    return FileResponse(_ADMIN_HTML_PATH, media_type="text/html; charset=utf-8")


@app.get("/api/admin/teams")
async def admin_list_teams(request: Request, limit: int = 100) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    clamped = max(1, min(200, int(limit)))
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT t.id, t.rpm, t.budget_inr, t.spent_inr,
                   t.token_budget, t.tokens_used, t.routing_policy,
                   t.blocked_topics, t.output_guardrail_mode, t.created_at,
                   COUNT(k.id) FILTER (WHERE k.revoked_at IS NULL) AS active_key_count
            FROM teams t
            LEFT JOIN api_keys k ON k.team_id = t.id
            GROUP BY t.id
            ORDER BY t.id DESC
            LIMIT $1
            """,
            clamped,
        )
    return JSONResponse(
        content={
            "teams": [
                {
                    "id": int(r["id"]),
                    "rpm": int(r["rpm"]) if r["rpm"] is not None else None,
                    "budget_inr": float(r["budget_inr"]) if r["budget_inr"] is not None else None,
                    "spent_inr": float(r["spent_inr"] or 0),
                    "token_budget": int(r["token_budget"]) if r["token_budget"] is not None else None,
                    "tokens_used": int(r["tokens_used"] or 0),
                    "routing_policy": r["routing_policy"],
                    "blocked_topics": list(r["blocked_topics"] or []),
                    "output_guardrail_mode": r["output_guardrail_mode"],
                    "active_key_count": int(r["active_key_count"] or 0),
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in rows
            ]
        }
    )


@app.post("/api/admin/teams", status_code=status.HTTP_201_CREATED)
async def admin_create_team(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    raw_body = await request.body()
    if raw_body.strip():
        try:
            payload = AdminTeamCreateRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            return _sanitized_validation_response(exc)
    else:
        payload = AdminTeamCreateRequest()

    normalized_policy = _normalize_policy_name(payload.routing_policy)
    raw_key, key_prefix, key_hash = generate_api_key()
    async with request.app.state.db_pool.acquire() as conn:
        if normalized_policy is not None:
            pol_exists = await conn.fetchval(
                "SELECT 1 FROM routing_policies WHERE name = $1", normalized_policy
            )
            if not pol_exists:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Unknown routing policy '{normalized_policy}'."},
                )
        async with conn.transaction():
            team_id = await conn.fetchval(
                """
                INSERT INTO teams (rpm, budget_inr, token_budget, routing_policy, blocked_topics)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id
                """,
                payload.rpm,
                Decimal(f"{payload.budget_inr:.2f}"),
                payload.token_budget,
                normalized_policy,
                payload.blocked_topics,
            )
            await conn.execute(
                """
                INSERT INTO api_keys (team_id, key_prefix, key_hash, label)
                VALUES ($1, $2, $3, 'default')
                """,
                team_id,
                key_prefix,
                key_hash,
            )
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "team_id": int(team_id),
            "api_key": raw_key,
            "key_prefix": key_prefix,
        },
    )


@app.patch("/api/admin/teams/{team_id}")
async def admin_update_team(team_id: int, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        payload = AdminTeamUpdateRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow("SELECT id FROM teams WHERE id = $1", team_id)
        if row is None:
            return JSONResponse(status_code=404, content={"detail": "Team not found"})

        updates: list[str] = []
        args: list[object] = [team_id]
        idx = 2

        if payload.rpm is not None:
            updates.append(f"rpm = ${idx}")
            args.append(payload.rpm)
            idx += 1
        if payload.budget_inr is not None:
            updates.append(f"budget_inr = ${idx}")
            args.append(Decimal(f"{payload.budget_inr:.2f}"))
            idx += 1
        if payload.clear_token_budget:
            updates.append("token_budget = NULL")
        elif payload.token_budget is not None:
            updates.append(f"token_budget = ${idx}")
            args.append(payload.token_budget)
            idx += 1
        if payload.routing_policy is not None:
            norm = _normalize_policy_name(payload.routing_policy)
            if norm is None:
                updates.append("routing_policy = NULL")
            else:
                pol_exists = await conn.fetchval(
                    "SELECT 1 FROM routing_policies WHERE name = $1", norm
                )
                if not pol_exists:
                    return JSONResponse(
                        status_code=400,
                        content={"detail": f"Unknown routing policy '{norm}'."},
                    )
                updates.append(f"routing_policy = ${idx}")
                args.append(norm)
                idx += 1
        if payload.blocked_topics is not None:
            updates.append(f"blocked_topics = ${idx}")
            args.append(payload.blocked_topics)
            idx += 1

        if updates:
            await conn.execute(
                f"UPDATE teams SET {', '.join(updates)} WHERE id = $1",
                *args,
            )

        updated = await conn.fetchrow(
            """
            SELECT id, rpm, budget_inr, spent_inr, token_budget, tokens_used,
                   routing_policy, blocked_topics
            FROM teams WHERE id = $1
            """,
            team_id,
        )
    return JSONResponse(
        content={
            "id": int(updated["id"]),
            "rpm": int(updated["rpm"]) if updated["rpm"] is not None else None,
            "budget_inr": float(updated["budget_inr"]) if updated["budget_inr"] is not None else None,
            "spent_inr": float(updated["spent_inr"] or 0),
            "token_budget": int(updated["token_budget"]) if updated["token_budget"] is not None else None,
            "tokens_used": int(updated["tokens_used"] or 0),
            "routing_policy": updated["routing_policy"],
            "blocked_topics": list(updated["blocked_topics"] or []),
        }
    )


@app.get("/api/admin/policies")
async def admin_list_policies(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT name, strategy, candidates, description, updated_at
            FROM routing_policies
            ORDER BY name ASC
            """
        )
    policies = []
    for r in rows:
        cands = r["candidates"]
        if isinstance(cands, str):
            cands = json.loads(cands)
        policies.append(
            {
                "name": r["name"],
                "strategy": r["strategy"],
                "candidates": cands or [],
                "description": r["description"] or "",
                "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
            }
        )
    return JSONResponse(
        content={
            "policies": policies,
            "providers": [
                {"name": p.name, "models": list(p.models), "default_model": p.default_model}
                for p in request.app.state.providers
            ],
        }
    )


@app.put("/api/admin/policies")
async def admin_upsert_policy(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        payload = EvalPolicyRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    providers_by_name = {p.name: p for p in request.app.state.providers}
    if payload.strategy == "manual" and not payload.candidates:
        return JSONResponse(
            status_code=400,
            content={"detail": "Manual routing policies must provide at least one candidate."},
        )
    for cand in payload.candidates:
        provider = providers_by_name.get(cand.provider)
        if provider is None:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Unknown provider '{cand.provider}'."},
            )
        if cand.model not in provider.models:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"Model '{cand.model}' is not configured for provider '{cand.provider}'."
                },
            )

    candidates_json = json.dumps([c.model_dump() for c in payload.candidates])
    async with request.app.state.db_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO routing_policies (name, strategy, candidates, description, updated_at)
            VALUES ($1, $2, $3::jsonb, $4, NOW())
            ON CONFLICT (name) DO UPDATE SET
                strategy    = EXCLUDED.strategy,
                candidates  = EXCLUDED.candidates,
                description = EXCLUDED.description,
                updated_at  = NOW()
            """,
            payload.name,
            payload.strategy,
            candidates_json,
            payload.description,
        )
    return JSONResponse(
        content={
            "name": payload.name,
            "strategy": payload.strategy,
            "candidates": [c.model_dump() for c in payload.candidates],
            "description": payload.description,
        }
    )


@app.post("/api/admin/ab/experiments", status_code=status.HTTP_201_CREATED)
async def admin_create_ab_experiment(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        payload = ABExperimentCreateRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    if payload.weight_a + payload.weight_b <= 0:
        return JSONResponse(status_code=400, content={"detail": "weight_a + weight_b must be > 0"})

    providers_by_name = {p.name: p for p in request.app.state.providers}
    for label, prov_name, model_id in (
        ("variant_a", payload.variant_a_provider, payload.variant_a_model),
        ("variant_b", payload.variant_b_provider, payload.variant_b_model),
    ):
        prov = providers_by_name.get(prov_name)
        if prov is None:
            return JSONResponse(status_code=400, content={"detail": f"Unknown {label} provider '{prov_name}'"})
        if model_id not in prov.models:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Model '{model_id}' not configured for provider '{prov_name}'"},
            )

    async with request.app.state.db_pool.acquire() as conn:
        if payload.team_id is not None:
            t_ok = await conn.fetchval("SELECT 1 FROM teams WHERE id = $1", payload.team_id)
            if not t_ok:
                return JSONResponse(status_code=404, content={"detail": "Team not found"})
        try:
            exp_id = await conn.fetchval(
                """
                INSERT INTO ab_experiments (
                    name, team_id,
                    variant_a_provider, variant_a_model, weight_a,
                    variant_b_provider, variant_b_model, weight_b,
                    active
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, true)
                RETURNING id
                """,
                payload.name.strip(),
                payload.team_id,
                payload.variant_a_provider,
                payload.variant_a_model,
                payload.weight_a,
                payload.variant_b_provider,
                payload.variant_b_model,
                payload.weight_b,
            )
        except asyncpg.UniqueViolationError:
            return JSONResponse(status_code=409, content={"detail": "Experiment name already exists"})

    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={"id": int(exp_id), "name": payload.name.strip(), "active": True},
    )


@app.get("/api/admin/ab/experiments")
async def admin_list_ab_experiments(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, name, team_id, variant_a_provider, variant_a_model, weight_a,
                   variant_b_provider, variant_b_model, weight_b, active, created_at
            FROM ab_experiments
            ORDER BY id DESC
            LIMIT 50
            """
        )
    return JSONResponse(
        content={
            "experiments": [
                {
                    "id": int(r["id"]),
                    "name": r["name"],
                    "team_id": int(r["team_id"]) if r["team_id"] is not None else None,
                    "variant_a": {"provider": r["variant_a_provider"], "model": r["variant_a_model"], "weight": int(r["weight_a"])},
                    "variant_b": {"provider": r["variant_b_provider"], "model": r["variant_b_model"], "weight": int(r["weight_b"])},
                    "active": bool(r["active"]),
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in rows
            ]
        }
    )


@app.post("/api/admin/ab/experiments/{experiment_id}/deactivate")
async def admin_deactivate_ab_experiment(experiment_id: str, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        exp_id = int(experiment_id)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid experiment_id"})
    async with request.app.state.db_pool.acquire() as conn:
        updated = await conn.fetchval(
            "UPDATE ab_experiments SET active = false WHERE id = $1 RETURNING id",
            exp_id,
        )
    if updated is None:
        return JSONResponse(status_code=404, content={"detail": "Experiment not found"})
    return JSONResponse(content={"id": int(updated), "active": False})


@app.get("/api/admin/ab/experiments/{experiment_id}/comparison")
async def admin_ab_comparison(experiment_id: str, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        exp_id = int(experiment_id)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid experiment_id"})
    async with request.app.state.db_pool.acquire() as conn:
        exp = await conn.fetchrow(
            "SELECT id, name, team_id, active FROM ab_experiments WHERE id = $1",
            exp_id,
        )
        if exp is None:
            return JSONResponse(status_code=404, content={"detail": "Experiment not found"})

        trace_rows = await conn.fetch(
            """
            SELECT ab_variant AS variant,
                   COUNT(*)::int AS requests,
                   COALESCE(AVG(latency_ms), 0)::float8 AS avg_latency_ms,
                   COALESCE(SUM(cost_inr), 0)::float8 AS total_cost_inr,
                   COALESCE(AVG(cost_inr), 0)::float8 AS avg_cost_inr
            FROM request_traces
            WHERE ab_experiment_id = $1 AND ab_variant IN ('A', 'B')
            GROUP BY ab_variant
            """,
            exp_id,
        )
        fb_rows = await conn.fetch(
            """
            SELECT variant,
                   COUNT(*)::int AS feedback_count,
                   COALESCE(AVG(score), 0)::float8 AS avg_score,
                   COALESCE(AVG(CASE WHEN score > 0 THEN 1.0 ELSE 0.0 END), 0)::float8 AS positive_rate
            FROM ab_feedback
            WHERE experiment_id = $1
            GROUP BY variant
            """,
            exp_id,
        )

    variants: dict[str, dict] = {
        "A": {"requests": 0, "avg_latency_ms": 0.0, "total_cost_inr": 0.0, "avg_cost_inr": 0.0, "feedback_count": 0, "avg_score": 0.0, "positive_rate": 0.0},
        "B": {"requests": 0, "avg_latency_ms": 0.0, "total_cost_inr": 0.0, "avg_cost_inr": 0.0, "feedback_count": 0, "avg_score": 0.0, "positive_rate": 0.0},
    }
    for r in trace_rows:
        v = r["variant"]
        variants[v]["requests"] = int(r["requests"])
        variants[v]["avg_latency_ms"] = round(float(r["avg_latency_ms"]), 2)
        variants[v]["total_cost_inr"] = round(float(r["total_cost_inr"]), 6)
        variants[v]["avg_cost_inr"] = round(float(r["avg_cost_inr"]), 6)
    for r in fb_rows:
        v = r["variant"]
        variants[v]["feedback_count"] = int(r["feedback_count"])
        variants[v]["avg_score"] = round(float(r["avg_score"]), 3)
        variants[v]["positive_rate"] = round(float(r["positive_rate"]), 3)

    return JSONResponse(
        content={
            "experiment_id": int(exp["id"]),
            "name": exp["name"],
            "active": bool(exp["active"]),
            "variants": variants,
        }
    )


@app.post("/api/admin/shadow/configs", status_code=status.HTTP_201_CREATED)
async def admin_create_shadow_config(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        payload = ShadowConfigCreateRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    providers_by_name = {p.name: p for p in request.app.state.providers}
    prov = providers_by_name.get(payload.candidate_provider)
    if prov is None:
        return JSONResponse(status_code=400, content={"detail": f"Unknown provider '{payload.candidate_provider}'"})
    if payload.candidate_model not in prov.models:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Model '{payload.candidate_model}' not configured for provider '{payload.candidate_provider}'"},
        )

    async with request.app.state.db_pool.acquire() as conn:
        if payload.team_id is not None:
            t_ok = await conn.fetchval("SELECT 1 FROM teams WHERE id = $1", payload.team_id)
            if not t_ok:
                return JSONResponse(status_code=404, content={"detail": "Team not found"})
        cfg_id = await conn.fetchval(
            """
            INSERT INTO shadow_configs (team_id, candidate_provider, candidate_model, sample_rate, active)
            VALUES ($1, $2, $3, $4, true)
            RETURNING id
            """,
            payload.team_id,
            payload.candidate_provider,
            payload.candidate_model,
            Decimal(f"{payload.sample_rate:.4f}"),
        )
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "id": int(cfg_id),
            "team_id": payload.team_id,
            "candidate_provider": payload.candidate_provider,
            "candidate_model": payload.candidate_model,
            "sample_rate": payload.sample_rate,
            "active": True,
        },
    )


@app.post("/api/admin/shadow/configs/{config_id}/deactivate")
async def admin_deactivate_shadow_config(config_id: str, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        cfg_id = int(config_id)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid config_id"})
    async with request.app.state.db_pool.acquire() as conn:
        updated = await conn.fetchval(
            "UPDATE shadow_configs SET active = false WHERE id = $1 RETURNING id",
            cfg_id,
        )
    if updated is None:
        return JSONResponse(status_code=404, content={"detail": "Shadow config not found"})
    return JSONResponse(content={"id": int(updated), "active": False})


@app.get("/api/admin/shadow/report")
async def admin_shadow_report(request: Request, team_id: int | None = None) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err

    where = ""
    params: list[object] = []
    if team_id is not None:
        where = "WHERE team_id = $1"
        params.append(int(team_id))

    async with request.app.state.db_pool.acquire() as conn:
        summary = await conn.fetchrow(
            f"""
            SELECT COUNT(*)::int AS total_runs,
                   COUNT(*) FILTER (WHERE shadow_status_code = 200)::int AS succeeded_runs,
                   COUNT(*) FILTER (WHERE shadow_status_code IS DISTINCT FROM 200)::int AS failed_runs,
                   COALESCE(AVG(CASE WHEN response_match IS TRUE THEN 1.0 WHEN response_match IS FALSE THEN 0.0 END), 0)::float8 AS match_rate,
                   COALESCE(AVG(primary_latency_ms), 0)::float8 AS primary_avg_latency_ms,
                   COALESCE(AVG(shadow_latency_ms), 0)::float8 AS shadow_avg_latency_ms,
                   COALESCE(SUM(primary_cost_inr), 0)::float8 AS primary_total_cost_inr,
                   COALESCE(SUM(shadow_cost_inr), 0)::float8 AS shadow_total_cost_inr
            FROM shadow_runs
            {where}
            """,
            *params,
        )
        by_model = await conn.fetch(
            f"""
            SELECT shadow_provider, shadow_model,
                   COUNT(*)::int AS runs,
                   COUNT(*) FILTER (WHERE shadow_status_code = 200)::int AS succeeded,
                   COALESCE(AVG(shadow_latency_ms), 0)::float8 AS avg_latency_ms,
                   COALESCE(SUM(shadow_cost_inr), 0)::float8 AS total_cost_inr
            FROM shadow_runs
            {where}
            GROUP BY shadow_provider, shadow_model
            ORDER BY runs DESC
            """,
            *params,
        )

    return JSONResponse(
        content={
            "total_runs": int(summary["total_runs"]),
            "succeeded_runs": int(summary["succeeded_runs"]),
            "failed_runs": int(summary["failed_runs"]),
            "match_rate": round(float(summary["match_rate"]), 3),
            "primary_avg_latency_ms": round(float(summary["primary_avg_latency_ms"]), 2),
            "shadow_avg_latency_ms": round(float(summary["shadow_avg_latency_ms"]), 2),
            "primary_total_cost_inr": round(float(summary["primary_total_cost_inr"]), 6),
            "shadow_total_cost_inr": round(float(summary["shadow_total_cost_inr"]), 6),
            "by_model": [
                {
                    "provider": r["shadow_provider"],
                    "model": r["shadow_model"],
                    "runs": int(r["runs"]),
                    "succeeded": int(r["succeeded"]),
                    "avg_latency_ms": round(float(r["avg_latency_ms"]), 2),
                    "total_cost_inr": round(float(r["total_cost_inr"]), 6),
                }
                for r in by_model
            ],
        }
    )


async def _compute_metrics_overview(
    conn,
    *,
    team_id: int | None = None,
    window_hours: int = 24,
) -> dict:
    clamped_hours = max(1, min(720, int(window_hours)))
    where_clause = "WHERE created_at >= NOW() - ($1 * INTERVAL '1 hour')"
    params: list = [clamped_hours]
    if team_id is not None:
        params.append(int(team_id))
        where_clause += f" AND team_id = ${len(params)}"

    kpi_row = await conn.fetchrow(
        f"""
        SELECT
            COUNT(*)::bigint AS total_requests,
            COUNT(*) FILTER (WHERE status_code >= 400)::bigint AS error_count,
            COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms), 0)::float AS p50_ms,
            COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)::float AS p95_ms,
            COALESCE(SUM(cost_inr), 0)::numeric(18, 6) AS total_spend_inr,
            COALESCE(SUM(prompt_tokens + billable_output_tokens), 0)::bigint AS total_tokens,
            COUNT(*) FILTER (WHERE fallback_used = true)::bigint AS fallback_count,
            COUNT(*) FILTER (WHERE schema_repair_attempted = true)::bigint AS schema_repair_count,
            COUNT(*) FILTER (WHERE outcome = 'output_blocked')::bigint AS guardrail_block_count
        FROM request_traces
        {where_clause}
        """,
        *params,
    )

    cache_stats = await _compute_cache_stats(conn, team_id=team_id, window_hours=clamped_hours)

    total_requests = int(kpi_row["total_requests"])
    error_count = int(kpi_row["error_count"])
    fallback_count = int(kpi_row["fallback_count"])
    schema_repair_count = int(kpi_row["schema_repair_count"])
    guardrail_block_count = int(kpi_row["guardrail_block_count"])

    kpis = {
        "total_requests": total_requests,
        "error_count": error_count,
        "error_rate": round(error_count / total_requests, 6) if total_requests > 0 else 0.0,
        "p50_ms": round(float(kpi_row["p50_ms"]), 2),
        "p95_ms": round(float(kpi_row["p95_ms"]), 2),
        "total_spend_inr": str(kpi_row["total_spend_inr"]),
        "total_tokens": int(kpi_row["total_tokens"]),
        "fallback_rate": round(fallback_count / total_requests, 6) if total_requests > 0 else 0.0,
        "cache_hit_rate": cache_stats["hit_rate"],
        "cache_overall_hit_rate": cache_stats["overall_hit_rate"],
        "schema_repair_rate": round(schema_repair_count / total_requests, 6) if total_requests > 0 else 0.0,
        "guardrail_block_count": guardrail_block_count,
    }

    team_where = f"WHERE rt.created_at >= NOW() - ($1 * INTERVAL '1 hour')"
    if team_id is not None:
        team_where += " AND rt.team_id = $2"
    team_rows = await conn.fetch(
        f"""
        SELECT
            rt.team_id,
            COUNT(*)::bigint AS requests,
            COUNT(*) FILTER (WHERE rt.status_code >= 400)::bigint AS error_count,
            COALESCE(SUM(rt.cost_inr), 0)::numeric(18, 6) AS spend_inr,
            COALESCE(SUM(rt.prompt_tokens + rt.billable_output_tokens), 0)::bigint AS tokens,
            t.budget_inr,
            t.spent_inr AS spent_inr_lifetime,
            t.token_budget,
            t.tokens_used AS tokens_used_lifetime
        FROM request_traces rt
        LEFT JOIN teams t ON t.id = rt.team_id
        {team_where}
        GROUP BY rt.team_id, t.budget_inr, t.spent_inr, t.token_budget, t.tokens_used
        ORDER BY spend_inr DESC, requests DESC
        LIMIT 50
        """,
        *params,
    )
    spend_by_team = []
    for r in team_rows:
        b_inr = float(r["budget_inr"]) if r["budget_inr"] is not None else None
        s_life = float(r["spent_inr_lifetime"]) if r["spent_inr_lifetime"] is not None else 0.0
        t_bud = int(r["token_budget"]) if r["token_budget"] is not None else None
        t_life = int(r["tokens_used_lifetime"]) if r["tokens_used_lifetime"] is not None else 0
        spend_by_team.append(
            {
                "team_id": int(r["team_id"]) if r["team_id"] is not None else None,
                "requests": int(r["requests"]),
                "error_count": int(r["error_count"]),
                "spend_inr": str(r["spend_inr"]),
                "budget_inr": str(r["budget_inr"]) if r["budget_inr"] is not None else None,
                "budget_utilization": round(s_life / b_inr, 6) if (b_inr is not None and b_inr > 0) else None,
                "spent_inr_lifetime": str(r["spent_inr_lifetime"]) if r["spent_inr_lifetime"] is not None else "0",
                "tokens": int(r["tokens"]),
                "token_budget": t_bud,
                "token_utilization": round(t_life / t_bud, 6) if (t_bud is not None and t_bud > 0) else None,
                "tokens_used_lifetime": t_life,
            }
        )

    pm_rows = await conn.fetch(
        f"""
        SELECT
            provider,
            model_id,
            COUNT(*)::bigint AS requests,
            COUNT(*) FILTER (WHERE status_code >= 400)::bigint AS error_count,
            COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms), 0)::float AS p50_ms,
            COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)::float AS p95_ms,
            COALESCE(SUM(cost_inr), 0)::numeric(18, 6) AS spend_inr,
            COALESCE(SUM(prompt_tokens + billable_output_tokens), 0)::bigint AS tokens
        FROM request_traces
        {where_clause}
        GROUP BY provider, model_id
        ORDER BY requests DESC
        LIMIT 50
        """,
        *params,
    )
    by_provider_model = [
        {
            "provider": r["provider"],
            "model_id": r["model_id"],
            "requests": int(r["requests"]),
            "error_count": int(r["error_count"]),
            "p50_ms": round(float(r["p50_ms"]), 2),
            "p95_ms": round(float(r["p95_ms"]), 2),
            "spend_inr": str(r["spend_inr"]),
            "tokens": int(r["tokens"]),
        }
        for r in pm_rows
    ]

    pol_rows = await conn.fetch(
        f"""
        SELECT
            COALESCE(policy_name, 'default') AS policy_name,
            COUNT(*)::bigint AS requests,
            COUNT(*) FILTER (WHERE status_code >= 400)::bigint AS error_count,
            COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)::float AS p95_ms,
            COALESCE(SUM(cost_inr), 0)::numeric(18, 6) AS spend_inr
        FROM request_traces
        {where_clause}
        GROUP BY COALESCE(policy_name, 'default')
        ORDER BY requests DESC
        """,
        *params,
    )
    by_policy = [
        {
            "policy_name": r["policy_name"],
            "requests": int(r["requests"]),
            "error_count": int(r["error_count"]),
            "p95_ms": round(float(r["p95_ms"]), 2),
            "spend_inr": str(r["spend_inr"]),
        }
        for r in pol_rows
    ]

    prompt_rows = await conn.fetch(
        f"""
        SELECT
            prompt_name,
            prompt_version,
            COUNT(*)::bigint AS requests,
            COUNT(*) FILTER (WHERE status_code >= 400)::bigint AS error_count,
            COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)::float AS p95_ms,
            COALESCE(SUM(cost_inr), 0)::numeric(18, 6) AS spend_inr
        FROM request_traces
        {where_clause}
          AND prompt_name IS NOT NULL
        GROUP BY prompt_name, prompt_version
        ORDER BY requests DESC
        LIMIT 50
        """,
        *params,
    )
    by_prompt = [
        {
            "prompt_name": r["prompt_name"],
            "prompt_version": int(r["prompt_version"]) if r["prompt_version"] is not None else None,
            "requests": int(r["requests"]),
            "error_count": int(r["error_count"]),
            "p95_ms": round(float(r["p95_ms"]), 2),
            "spend_inr": str(r["spend_inr"]),
        }
        for r in prompt_rows
    ]

    # Strictly sanitized recent traces: NEVER select prompt_preview or response_preview.
    trace_rows = await conn.fetch(
        f"""
        SELECT
            trace_id,
            team_id,
            status_code,
            outcome,
            requested_model,
            policy_name,
            prompt_name,
            prompt_version,
            provider,
            model_id,
            cache_status,
            fallback_used,
            schema_repair_attempted,
            schema_repaired,
            is_stream,
            latency_ms,
            prompt_tokens,
            billable_output_tokens,
            cost_inr,
            error_code,
            created_at
        FROM request_traces
        {where_clause}
        ORDER BY created_at DESC, id DESC
        LIMIT 50
        """,
        *params,
    )
    recent_traces = [
        {
            "trace_id": r["trace_id"],
            "team_id": int(r["team_id"]) if r["team_id"] is not None else None,
            "status_code": int(r["status_code"]),
            "outcome": r["outcome"],
            "requested_model": r["requested_model"],
            "policy_name": r["policy_name"],
            "prompt_name": r["prompt_name"],
            "prompt_version": int(r["prompt_version"]) if r["prompt_version"] is not None else None,
            "provider": r["provider"],
            "model_id": r["model_id"],
            "cache_status": r["cache_status"],
            "fallback_used": bool(r["fallback_used"]),
            "schema_repair_attempted": bool(r["schema_repair_attempted"]),
            "schema_repaired": bool(r["schema_repaired"]),
            "is_stream": bool(r["is_stream"]),
            "latency_ms": int(r["latency_ms"]),
            "prompt_tokens": int(r["prompt_tokens"]),
            "billable_output_tokens": int(r["billable_output_tokens"]),
            "cost_inr": str(r["cost_inr"]),
            "error_code": r["error_code"],
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in trace_rows
    ]

    return {
        "window_hours": clamped_hours,
        "team_id": int(team_id) if team_id is not None else None,
        "kpis": kpis,
        "cache": cache_stats,
        "spend_by_team": spend_by_team,
        "by_provider_model": by_provider_model,
        "by_policy": by_policy,
        "by_prompt": by_prompt,
        "recent_traces": recent_traces,
    }


@app.get("/api/admin/metrics/overview")
async def admin_metrics_overview(
    request: Request,
    team_id: int | None = None,
    window_hours: int = 24,
):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        return JSONResponse(content=await _compute_metrics_overview(conn, team_id=team_id, window_hours=window_hours))


@app.get("/api/admin/teams/top-spend-yesterday")
async def admin_top_spend_yesterday(request: Request):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                team_id,
                COUNT(*)::bigint AS requests,
                COALESCE(SUM(prompt_tokens + billable_output_tokens), 0)::bigint AS tokens,
                COALESCE(SUM(cost_inr), 0)::numeric(18, 6) AS spend_inr
            FROM request_traces
            WHERE team_id IS NOT NULL
              AND created_at >= date_trunc('day', NOW() - INTERVAL '1 day')
              AND created_at < date_trunc('day', NOW())
            GROUP BY team_id
            ORDER BY spend_inr DESC, tokens DESC
            LIMIT 5
            """
        )
    top = [
        {
            "team_id": int(r["team_id"]),
            "requests": int(r["requests"]),
            "tokens": int(r["tokens"]),
            "spend_inr": str(r["spend_inr"]),
        }
        for r in rows
    ]
    return JSONResponse(
        content={
            "window": "yesterday_utc",
            "top_team": top[0] if top else None,
            "leaderboard": top,
        }
    )


def _format_admin_trace_row(row) -> dict:
    rc = row["redacted_counts"]
    if isinstance(rc, str):
        rc = json.loads(rc)
    return {
        "trace_id": row["trace_id"],
        "session_id": row["session_id"],
        "team_id": int(row["team_id"]) if row["team_id"] is not None else None,
        "status_code": int(row["status_code"]),
        "outcome": row["outcome"],
        "requested_model": row["requested_model"],
        "policy_name": row["policy_name"],
        "prompt_name": row["prompt_name"],
        "prompt_version": int(row["prompt_version"]) if row["prompt_version"] is not None else None,
        "provider": row["provider"],
        "model_id": row["model_id"],
        "cache_status": row["cache_status"],
        "fallback_used": bool(row["fallback_used"]),
        "attempts": row["attempts"],
        "schema_repair_attempted": bool(row["schema_repair_attempted"]),
        "schema_repaired": bool(row["schema_repaired"]),
        "is_stream": bool(row["is_stream"]),
        "latency_ms": int(row["latency_ms"]),
        "queue_wait_ms": int(row["queue_wait_ms"] or 0),
        "overhead_ms": int(row["overhead_ms"] or 0),
        "prompt_tokens": int(row["prompt_tokens"]),
        "billable_output_tokens": int(row["billable_output_tokens"]),
        "cost_inr": str(row["cost_inr"]),
        "error_code": row["error_code"],
        "prompt_preview": row["prompt_preview"],
        "response_preview": row["response_preview"],
        "redacted_counts": rc if isinstance(rc, dict) else {},
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
    }


_ADMIN_TRACE_COLUMNS = """
    trace_id, session_id, team_id, status_code, outcome, requested_model, policy_name,
    prompt_name, prompt_version, provider, model_id, cache_status,
    fallback_used, attempts, schema_repair_attempted, schema_repaired,
    is_stream, latency_ms, queue_wait_ms, overhead_ms, prompt_tokens,
    billable_output_tokens, cost_inr, error_code, prompt_preview,
    response_preview, redacted_counts, created_at
"""


@app.get("/api/admin/traces")
async def admin_list_traces(
    request: Request,
    limit: int = 50,
    offset: int = 0,
    team_id: int | None = None,
    session_id: str | None = None,
    provider: str | None = None,
    model_id: str | None = None,
    outcome: str | None = None,
    status_code: int | None = None,
    min_status_code: int | None = None,
    cache_status: str | None = None,
    fallback_used: bool | None = None,
    prompt_name: str | None = None,
    prompt_version: int | None = None,
    since_hours: int | None = None,
):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err

    clamped_limit = max(1, min(100, int(limit)))
    clamped_offset = max(0, int(offset))
    clauses: list[str] = []
    params: list[object] = []

    if team_id is not None:
        params.append(int(team_id))
        clauses.append(f"team_id = ${len(params)}")
    if session_id is not None and session_id.strip():
        params.append(session_id.strip())
        clauses.append(f"session_id = ${len(params)}")
    if provider is not None and provider.strip():
        params.append(provider.strip())
        clauses.append(f"provider = ${len(params)}")
    if model_id is not None and model_id.strip():
        params.append(model_id.strip())
        clauses.append(f"model_id = ${len(params)}")
    if outcome is not None and outcome.strip():
        params.append(outcome.strip())
        clauses.append(f"outcome = ${len(params)}")
    if status_code is not None:
        params.append(int(status_code))
        clauses.append(f"status_code = ${len(params)}")
    if min_status_code is not None:
        params.append(int(min_status_code))
        clauses.append(f"status_code >= ${len(params)}")
    if cache_status is not None and cache_status.strip():
        params.append(cache_status.strip().upper())
        clauses.append(f"cache_status = ${len(params)}")
    if fallback_used is not None:
        params.append(bool(fallback_used))
        clauses.append(f"fallback_used = ${len(params)}")
    if prompt_name is not None and prompt_name.strip():
        params.append(prompt_name.strip())
        clauses.append(f"prompt_name = ${len(params)}")
    if prompt_version is not None:
        params.append(int(prompt_version))
        clauses.append(f"prompt_version = ${len(params)}")
    if since_hours is not None:
        clamped_hours = max(1, min(720, int(since_hours)))
        params.append(clamped_hours)
        clauses.append(f"created_at >= NOW() - (${len(params)} * INTERVAL '1 hour')")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    count_sql = f"SELECT COUNT(*)::bigint FROM request_traces {where_sql}"
    list_params = [*params, clamped_limit, clamped_offset]
    list_sql = f"""
        SELECT {_ADMIN_TRACE_COLUMNS}
        FROM request_traces
        {where_sql}
        ORDER BY created_at DESC, id DESC
        LIMIT ${len(params) + 1}
        OFFSET ${len(params) + 2}
    """

    async with request.app.state.db_pool.acquire() as conn:
        total = int(await conn.fetchval(count_sql, *params) or 0)
        rows = await conn.fetch(list_sql, *list_params)

    return JSONResponse(
        content={
            "traces": [_format_admin_trace_row(r) for r in rows],
            "total": total,
            "limit": clamped_limit,
            "offset": clamped_offset,
            "has_more": (clamped_offset + len(rows)) < total,
        }
    )


@app.get("/api/admin/traces/{trace_id}")
async def admin_explain_trace(request: Request, trace_id: str):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            f"""
            SELECT {_ADMIN_TRACE_COLUMNS}
            FROM request_traces
            WHERE trace_id = $1
            """,
            trace_id.strip(),
        )
    if row is None:
        return JSONResponse(status_code=404, content={"detail": "Trace not found."})
    return JSONResponse(content=_format_admin_trace_row(row))


class AdminRefundAgentRequest(BaseModel):
    order_id: str = Field(min_length=1, max_length=64)
    query: str | None = Field(default=None, max_length=1000)
    model: str = Field(default="auto", min_length=1, max_length=128)
    prompt_name: str = Field(default="refund_assistant", min_length=1, max_length=64)
    session_id: str | None = Field(default=None, max_length=128)
    max_steps: int = Field(default=6, ge=1, le=10)


@app.get("/api/admin/agent/orders")
async def admin_list_agent_orders(request: Request):
    from agent.refund_agent import seed_tom_demo_orders
    from shared.redaction import redact_text

    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    await seed_tom_demo_orders(request.app.state.db_pool)
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT o.order_id, o.customer_name, o.item_name, o.amount_inr, o.status,
                   o.purchased_at, o.notes, r.id AS refund_id, r.amount_inr AS refund_amount_inr,
                   e.id AS escalation_id
            FROM mock_orders o
            LEFT JOIN mock_refunds r ON r.order_id = o.order_id
            LEFT JOIN mock_escalations e ON e.order_id = o.order_id
            ORDER BY o.order_id ASC
            """
        )
    orders = []
    for r in rows:
        safe_notes, _ = redact_text(r["notes"] or "")
        orders.append(
            {
                "order_id": r["order_id"],
                "customer_name": r["customer_name"],
                "item_name": r["item_name"],
                "amount_inr": float(r["amount_inr"]),
                "status": r["status"],
                "purchased_at": r["purchased_at"].isoformat() if r["purchased_at"] else None,
                "notes": safe_notes,
                "refund_id": str(r["refund_id"]) if r["refund_id"] is not None else None,
                "refund_amount_inr": float(r["refund_amount_inr"]) if r["refund_amount_inr"] is not None else None,
                "escalation_id": str(r["escalation_id"]) if r["escalation_id"] is not None else None,
            }
        )
    return JSONResponse(content={"orders": orders})


@app.post("/api/admin/agent/orders/reset")
async def admin_reset_agent_orders(request: Request):
    from agent.refund_agent import reset_tom_demo_orders

    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    reset_ids = await reset_tom_demo_orders(request.app.state.db_pool)
    logger.info("agent.demo_orders.reset count=%s", len(reset_ids))
    return JSONResponse(content={"status": "ok", "reset_orders": reset_ids})


async def _ensure_agent_prompt_db(request: Request, prompt_name: str, template: str) -> None:
    vars_list = _extract_prompt_vars(template, None)
    vars_json = json.dumps(vars_list)
    created = False
    async with request.app.state.db_pool.acquire() as conn:
        async with conn.transaction():
            exists = await conn.fetchval("SELECT 1 FROM prompts WHERE name = $1", prompt_name)
            if exists is not None:
                return
            try:
                await conn.execute(
                    "INSERT INTO prompts (name, description, active_version) VALUES ($1, $2, 1)",
                    prompt_name,
                    "M8 Refund-resolution reference agent system prompt",
                )
                await conn.execute(
                    """
                    INSERT INTO prompt_versions (prompt_name, version, template, variables, model_hint)
                    VALUES ($1, 1, $2, $3::jsonb, NULL)
                    """,
                    prompt_name,
                    template,
                    vars_json,
                )
                created = True
            except asyncpg.UniqueViolationError:
                created = False
    if created:
        await _set_prompt_active_version_redis(request, prompt_name, 1)


@app.post("/api/admin/agent/refund")
async def admin_run_refund_agent(request: Request):
    from agent.refund_agent import (
        DEFAULT_PROMPT_NAME,
        DEFAULT_PROMPT_TEMPLATE,
        run_refund_agent,
        seed_tom_demo_orders,
    )

    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    raw_body = await request.body()
    try:
        payload = AdminRefundAgentRequest.model_validate_json(raw_body)
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    order_id = payload.order_id.strip()
    prompt_name = payload.prompt_name.strip()
    if not _PROMPT_NAME_RE.match(prompt_name):
        return JSONResponse(status_code=422, content={"detail": "Invalid prompt_name."})

    settings = request.app.state.settings
    db_pool = request.app.state.db_pool
    await seed_tom_demo_orders(db_pool)
    if prompt_name == DEFAULT_PROMPT_NAME:
        await _ensure_agent_prompt_db(request, prompt_name, DEFAULT_PROMPT_TEMPLATE)

    ephemeral_key_id: int | None = None
    try:
        async with db_pool.acquire() as conn:
            team_id = await conn.fetchval(
                """
                INSERT INTO teams (rpm, budget_inr, is_eval, blocked_topics, routing_policy)
                VALUES (120, 25.00, true, '{}', 'default')
                RETURNING id
                """
            )
            raw_key, key_prefix, key_hash = generate_api_key()
            ephemeral_key_id = await conn.fetchval(
                """
                INSERT INTO api_keys (team_id, key_prefix, key_hash, label)
                VALUES ($1, $2, $3, $4)
                RETURNING id
                """,
                team_id,
                key_prefix,
                key_hash,
                f"refund-agent:{order_id}",
            )

        res = await run_refund_agent(
            order_id=order_id,
            user_query=payload.query or f"Please process a refund request for order {order_id}.",
            gateway_base_url=settings.gateway_internal_url,
            tomato_api_key=raw_key,
            db_pool=db_pool,
            model=payload.model.strip(),
            prompt_name=prompt_name,
            session_id=payload.session_id,
            max_steps=payload.max_steps,
        )
        res["team_id"] = int(team_id)
        if res.get("trace_ids"):
            async with db_pool.acquire() as conn:
                pv = await conn.fetchval(
                    "SELECT prompt_version FROM request_traces WHERE trace_id = $1",
                    res["trace_ids"][0],
                )
                if pv is not None:
                    res["prompt_version"] = int(pv)
        logger.info(
            "agent.refund.completed order_id=%s session_id=%s decision=%s status=%s traces=%s",
            order_id,
            res["session_id"],
            res["decision"],
            res["status"],
            len(res["trace_ids"]),
        )
        return JSONResponse(content=res)
    finally:
        if ephemeral_key_id is not None:
            try:
                async with db_pool.acquire() as conn:
                    await conn.execute(
                        "UPDATE api_keys SET revoked_at = NOW() WHERE id = $1 AND revoked_at IS NULL",
                        ephemeral_key_id,
                    )
            except Exception:
                logger.warning("agent.refund.key_revoke_failed order_id=%s", order_id)


@app.get("/api/eval/metrics/overview")
async def eval_metrics_overview(
    request: Request,
    team_id: int | None = None,
    window_hours: int = 24,
):
    _require_test_eval_routes(request)
    async with request.app.state.db_pool.acquire() as conn:
        return JSONResponse(content=await _compute_metrics_overview(conn, team_id=team_id, window_hours=window_hours))


@app.put("/api/eval/policy")
async def upsert_eval_policy(request: Request) -> JSONResponse:
    _require_test_eval_routes(request)

    raw_body = await request.body()
    try:
        payload = EvalPolicyRequest.model_validate_json(raw_body)
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    if payload.strategy == "manual" and len(payload.candidates) < 1:
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {
                        "loc": ["body", "candidates"],
                        "msg": "Manual routing policies require at least 1 candidate.",
                        "type": "too_short",
                    }
                ]
            },
        )

    by_name = {p.name: p for p in request.app.state.providers}
    for cand in payload.candidates:
        provider = by_name.get(cand.provider)
        if provider is None:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Unknown provider '{cand.provider}'."},
            )
        if cand.model not in provider.models:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"Model '{cand.model}' is not configured for provider '{cand.provider}'."
                },
            )

    candidates_json = json.dumps([c.model_dump() for c in payload.candidates])
    async with request.app.state.db_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO routing_policies (name, strategy, candidates, description, updated_at)
            VALUES ($1, $2, $3::jsonb, $4, NOW())
            ON CONFLICT (name) DO UPDATE SET
                strategy    = EXCLUDED.strategy,
                candidates  = EXCLUDED.candidates,
                description = EXCLUDED.description,
                updated_at  = NOW()
            """,
            payload.name,
            payload.strategy,
            candidates_json,
            payload.description,
        )

    logger.info("eval.policy.upserted name=%s strategy=%s candidates=%s", payload.name, payload.strategy, len(payload.candidates))
    return JSONResponse(
        content={
            "name": payload.name,
            "strategy": payload.strategy,
            "candidates": [c.model_dump() for c in payload.candidates],
            "description": payload.description,
        }
    )


@app.post("/api/admin/ab/experiments", status_code=status.HTTP_201_CREATED)
async def admin_create_ab_experiment(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        payload = ABExperimentCreateRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    if payload.weight_a + payload.weight_b <= 0:
        return JSONResponse(status_code=400, content={"detail": "weight_a + weight_b must be > 0"})

    providers_by_name = {p.name: p for p in request.app.state.providers}
    for label, prov_name, model_id in (
        ("variant_a", payload.variant_a_provider, payload.variant_a_model),
        ("variant_b", payload.variant_b_provider, payload.variant_b_model),
    ):
        prov = providers_by_name.get(prov_name)
        if prov is None:
            return JSONResponse(status_code=400, content={"detail": f"Unknown {label} provider '{prov_name}'"})
        if model_id not in prov.models:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Model '{model_id}' not configured for provider '{prov_name}'"},
            )

    async with request.app.state.db_pool.acquire() as conn:
        if payload.team_id is not None:
            t_ok = await conn.fetchval("SELECT 1 FROM teams WHERE id = $1", payload.team_id)
            if not t_ok:
                return JSONResponse(status_code=404, content={"detail": "Team not found"})
        try:
            exp_id = await conn.fetchval(
                """
                INSERT INTO ab_experiments (
                    name, team_id,
                    variant_a_provider, variant_a_model, weight_a,
                    variant_b_provider, variant_b_model, weight_b,
                    active
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, true)
                RETURNING id
                """,
                payload.name.strip(),
                payload.team_id,
                payload.variant_a_provider,
                payload.variant_a_model,
                payload.weight_a,
                payload.variant_b_provider,
                payload.variant_b_model,
                payload.weight_b,
            )
        except asyncpg.UniqueViolationError:
            return JSONResponse(status_code=409, content={"detail": "Experiment name already exists"})

    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={"id": int(exp_id), "name": payload.name.strip(), "active": True},
    )


@app.get("/api/admin/ab/experiments")
async def admin_list_ab_experiments(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, name, team_id, variant_a_provider, variant_a_model, weight_a,
                   variant_b_provider, variant_b_model, weight_b, active, created_at
            FROM ab_experiments
            ORDER BY id DESC
            LIMIT 50
            """
        )
    return JSONResponse(
        content={
            "experiments": [
                {
                    "id": int(r["id"]),
                    "name": r["name"],
                    "team_id": int(r["team_id"]) if r["team_id"] is not None else None,
                    "variant_a": {"provider": r["variant_a_provider"], "model": r["variant_a_model"], "weight": int(r["weight_a"])},
                    "variant_b": {"provider": r["variant_b_provider"], "model": r["variant_b_model"], "weight": int(r["weight_b"])},
                    "active": bool(r["active"]),
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in rows
            ]
        }
    )


@app.post("/api/admin/ab/experiments/{experiment_id}/deactivate")
async def admin_deactivate_ab_experiment(experiment_id: str, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        exp_id = int(experiment_id)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid experiment_id"})
    async with request.app.state.db_pool.acquire() as conn:
        updated = await conn.fetchval(
            "UPDATE ab_experiments SET active = false WHERE id = $1 RETURNING id",
            exp_id,
        )
    if updated is None:
        return JSONResponse(status_code=404, content={"detail": "Experiment not found"})
    return JSONResponse(content={"id": int(updated), "active": False})


@app.get("/api/admin/ab/experiments/{experiment_id}/comparison")
async def admin_ab_comparison(experiment_id: str, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        exp_id = int(experiment_id)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid experiment_id"})
    async with request.app.state.db_pool.acquire() as conn:
        exp = await conn.fetchrow(
            "SELECT id, name, team_id, active FROM ab_experiments WHERE id = $1",
            exp_id,
        )
        if exp is None:
            return JSONResponse(status_code=404, content={"detail": "Experiment not found"})

        trace_rows = await conn.fetch(
            """
            SELECT ab_variant AS variant,
                   COUNT(*)::int AS requests,
                   COALESCE(AVG(latency_ms), 0)::float8 AS avg_latency_ms,
                   COALESCE(SUM(cost_inr), 0)::float8 AS total_cost_inr,
                   COALESCE(AVG(cost_inr), 0)::float8 AS avg_cost_inr
            FROM request_traces
            WHERE ab_experiment_id = $1 AND ab_variant IN ('A', 'B')
            GROUP BY ab_variant
            """,
            exp_id,
        )
        fb_rows = await conn.fetch(
            """
            SELECT variant,
                   COUNT(*)::int AS feedback_count,
                   COALESCE(AVG(score), 0)::float8 AS avg_score,
                   COALESCE(AVG(CASE WHEN score > 0 THEN 1.0 ELSE 0.0 END), 0)::float8 AS positive_rate
            FROM ab_feedback
            WHERE experiment_id = $1
            GROUP BY variant
            """,
            exp_id,
        )

    variants: dict[str, dict] = {
        "A": {"requests": 0, "avg_latency_ms": 0.0, "total_cost_inr": 0.0, "avg_cost_inr": 0.0, "feedback_count": 0, "avg_score": 0.0, "positive_rate": 0.0},
        "B": {"requests": 0, "avg_latency_ms": 0.0, "total_cost_inr": 0.0, "avg_cost_inr": 0.0, "feedback_count": 0, "avg_score": 0.0, "positive_rate": 0.0},
    }
    for r in trace_rows:
        v = r["variant"]
        variants[v]["requests"] = int(r["requests"])
        variants[v]["avg_latency_ms"] = round(float(r["avg_latency_ms"]), 2)
        variants[v]["total_cost_inr"] = round(float(r["total_cost_inr"]), 6)
        variants[v]["avg_cost_inr"] = round(float(r["avg_cost_inr"]), 6)
    for r in fb_rows:
        v = r["variant"]
        variants[v]["feedback_count"] = int(r["feedback_count"])
        variants[v]["avg_score"] = round(float(r["avg_score"]), 3)
        variants[v]["positive_rate"] = round(float(r["positive_rate"]), 3)

    return JSONResponse(
        content={
            "experiment_id": int(exp["id"]),
            "name": exp["name"],
            "active": bool(exp["active"]),
            "variants": variants,
        }
    )


@app.post("/api/admin/shadow/configs", status_code=status.HTTP_201_CREATED)
async def admin_create_shadow_config(request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        payload = ShadowConfigCreateRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        return _sanitized_validation_response(exc)

    providers_by_name = {p.name: p for p in request.app.state.providers}
    prov = providers_by_name.get(payload.candidate_provider)
    if prov is None:
        return JSONResponse(status_code=400, content={"detail": f"Unknown provider '{payload.candidate_provider}'"})
    if payload.candidate_model not in prov.models:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Model '{payload.candidate_model}' not configured for provider '{payload.candidate_provider}'"},
        )

    async with request.app.state.db_pool.acquire() as conn:
        if payload.team_id is not None:
            t_ok = await conn.fetchval("SELECT 1 FROM teams WHERE id = $1", payload.team_id)
            if not t_ok:
                return JSONResponse(status_code=404, content={"detail": "Team not found"})
        cfg_id = await conn.fetchval(
            """
            INSERT INTO shadow_configs (team_id, candidate_provider, candidate_model, sample_rate, active)
            VALUES ($1, $2, $3, $4, true)
            RETURNING id
            """,
            payload.team_id,
            payload.candidate_provider,
            payload.candidate_model,
            Decimal(f"{payload.sample_rate:.4f}"),
        )
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "id": int(cfg_id),
            "team_id": payload.team_id,
            "candidate_provider": payload.candidate_provider,
            "candidate_model": payload.candidate_model,
            "sample_rate": payload.sample_rate,
            "active": True,
        },
    )


@app.post("/api/admin/shadow/configs/{config_id}/deactivate")
async def admin_deactivate_shadow_config(config_id: str, request: Request) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    try:
        cfg_id = int(config_id)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid config_id"})
    async with request.app.state.db_pool.acquire() as conn:
        updated = await conn.fetchval(
            "UPDATE shadow_configs SET active = false WHERE id = $1 RETURNING id",
            cfg_id,
        )
    if updated is None:
        return JSONResponse(status_code=404, content={"detail": "Shadow config not found"})
    return JSONResponse(content={"id": int(updated), "active": False})


@app.get("/api/admin/shadow/report")
async def admin_shadow_report(request: Request, team_id: int | None = None) -> JSONResponse:
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err

    where = ""
    params: list[object] = []
    if team_id is not None:
        where = "WHERE team_id = $1"
        params.append(int(team_id))

    async with request.app.state.db_pool.acquire() as conn:
        summary = await conn.fetchrow(
            f"""
            SELECT COUNT(*)::int AS total_runs,
                   COUNT(*) FILTER (WHERE shadow_status_code = 200)::int AS succeeded_runs,
                   COUNT(*) FILTER (WHERE shadow_status_code IS DISTINCT FROM 200)::int AS failed_runs,
                   COALESCE(AVG(CASE WHEN response_match IS TRUE THEN 1.0 WHEN response_match IS FALSE THEN 0.0 END), 0)::float8 AS match_rate,
                   COALESCE(AVG(primary_latency_ms), 0)::float8 AS primary_avg_latency_ms,
                   COALESCE(AVG(shadow_latency_ms), 0)::float8 AS shadow_avg_latency_ms,
                   COALESCE(SUM(primary_cost_inr), 0)::float8 AS primary_total_cost_inr,
                   COALESCE(SUM(shadow_cost_inr), 0)::float8 AS shadow_total_cost_inr
            FROM shadow_runs
            {where}
            """,
            *params,
        )
        by_model = await conn.fetch(
            f"""
            SELECT shadow_provider, shadow_model,
                   COUNT(*)::int AS runs,
                   COUNT(*) FILTER (WHERE shadow_status_code = 200)::int AS succeeded,
                   COALESCE(AVG(shadow_latency_ms), 0)::float8 AS avg_latency_ms,
                   COALESCE(SUM(shadow_cost_inr), 0)::float8 AS total_cost_inr
            FROM shadow_runs
            {where}
            GROUP BY shadow_provider, shadow_model
            ORDER BY runs DESC
            """,
            *params,
        )

    return JSONResponse(
        content={
            "total_runs": int(summary["total_runs"]),
            "succeeded_runs": int(summary["succeeded_runs"]),
            "failed_runs": int(summary["failed_runs"]),
            "match_rate": round(float(summary["match_rate"]), 3),
            "primary_avg_latency_ms": round(float(summary["primary_avg_latency_ms"]), 2),
            "shadow_avg_latency_ms": round(float(summary["shadow_avg_latency_ms"]), 2),
            "primary_total_cost_inr": round(float(summary["primary_total_cost_inr"]), 6),
            "shadow_total_cost_inr": round(float(summary["shadow_total_cost_inr"]), 6),
            "by_model": [
                {
                    "provider": r["shadow_provider"],
                    "model": r["shadow_model"],
                    "runs": int(r["runs"]),
                    "succeeded": int(r["succeeded"]),
                    "avg_latency_ms": round(float(r["avg_latency_ms"]), 2),
                    "total_cost_inr": round(float(r["total_cost_inr"]), 6),
                }
                for r in by_model
            ],
        }
    )


@app.get("/api/eval/providers")
async def list_eval_providers(request: Request) -> dict[str, list[str]]:
    _require_eval_hooks(request)
    return {"providers": [p.name for p in request.app.state.providers]}


_CB_STATE_PRECEDENCE = {"closed": 1, "half_open": 2, "open": 3}


def _decode_redis_str(raw) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)


def _parse_optional_float(raw) -> float | None:
    text = _decode_redis_str(raw)
    if text is None or text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_optional_int(raw, default: int = 0) -> int:
    text = _decode_redis_str(raw)
    if text is None or text == "":
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


async def _read_bucket_health(redis: Redis, provider: str, model_id: str, *, now: float) -> dict:
    """Read per-(provider, model) CB/cooldown Redis keys matching gateway/app/resilience.py."""
    b = f"{provider}:{model_id}"
    state_raw, failures_raw, requests_raw, open_until_raw, cooldown_raw, last_fail_raw = await redis.mget(
        f"cb:{b}:state",
        f"cb:{b}:failures",
        f"cb:{b}:requests",
        f"cb:{b}:open_until",
        f"rl:{b}:cooldown_until",
        f"cb:{b}:last_failure_ts",
    )
    state = _decode_redis_str(state_raw) or "closed"
    open_until = _parse_optional_float(open_until_raw)
    if state == "open" and open_until is not None and now >= open_until:
        state = "half_open"
    cooldown_until = _parse_optional_float(cooldown_raw)
    if cooldown_until is not None and now >= cooldown_until:
        cooldown_until = None
    return {
        "state": state,
        "consecutive_failures": _parse_optional_int(failures_raw, 0),
        "requests": _parse_optional_int(requests_raw, 0),
        "open_until": open_until,
        "cooldown_until": cooldown_until,
        "last_failure_ts": _parse_optional_float(last_fail_raw),
    }


def _rollup_provider_health(models_health: dict[str, dict], *, now: float) -> dict:
    """Roll up per-model CB/cooldown states strictly from models (ignores legacy cb:{provider}:* keys)."""
    if not models_health:
        return {
            "state": "closed",
            "consecutive_failures": 0,
            "open_until": None,
            "cooldown_until": None,
            "models": {},
        }
    worst_state = "closed"
    max_failures = 0
    future_open_untils: list[float] = []
    all_open_untils: list[float] = []
    active_cooldowns: list[float] = []
    for entry in models_health.values():
        st = entry["state"]
        if _CB_STATE_PRECEDENCE.get(st, 0) > _CB_STATE_PRECEDENCE.get(worst_state, 0):
            worst_state = st
        max_failures = max(max_failures, int(entry["consecutive_failures"]))
        ou = entry["open_until"]
        if ou is not None:
            all_open_untils.append(ou)
            if ou > now:
                future_open_untils.append(ou)
        cd = entry["cooldown_until"]
        if cd is not None and cd > now:
            active_cooldowns.append(cd)
    rolled_open_until = max(future_open_untils) if future_open_untils else (max(all_open_untils) if all_open_untils else None)
    rolled_cooldown_until = max(active_cooldowns) if active_cooldowns else None
    return {
        "state": worst_state,
        "consecutive_failures": max_failures,
        "open_until": rolled_open_until,
        "cooldown_until": rolled_cooldown_until,
        "models": models_health,
    }


async def _providers_health_payload(request: Request) -> dict[str, dict]:
    redis: Redis = request.app.state.redis
    now = time.time()
    result: dict[str, dict] = {}
    for p in request.app.state.providers:
        model_ids = list(p.models) if p.models else ([p.default_model] if p.default_model else [])
        models_health: dict[str, dict] = {}
        for model_id in model_ids:
            models_health[model_id] = await _read_bucket_health(redis, p.name, model_id, now=now)
        result[p.name] = _rollup_provider_health(models_health, now=now)
    return {"providers": result}


@app.get("/api/admin/providers/health")
async def admin_providers_health(request: Request):
    auth_err = _require_admin_auth(request)
    if auth_err is not None:
        return auth_err
    return JSONResponse(content=await _providers_health_payload(request))


@app.get("/api/eval/providers/health")
async def get_providers_health(request: Request) -> dict[str, dict]:
    _require_test_eval_routes(request)
    return await _providers_health_payload(request)


@app.post("/api/eval/providers/health/reset")
async def reset_providers_health(request: Request) -> dict[str, str]:
    _require_test_eval_routes(request)
    redis: Redis = request.app.state.redis
    keys_to_delete: list[str] = []
    for p in request.app.state.providers:
        name = p.name
        keys_to_delete.extend(
            [
                f"cb:{name}:state",
                f"cb:{name}:failures",
                f"cb:{name}:open_until",
                f"cb:{name}:probe",
                f"rl:{name}:cooldown_until",
            ]
        )
    if keys_to_delete:
        await redis.delete(*keys_to_delete)
    ewma_keys = [k async for k in redis.scan_iter(match="lat:ewma:*")]
    if ewma_keys:
        await redis.delete(*ewma_keys)
    logger.info("eval.providers.health.reset count=%s", len(request.app.state.providers))
    return {"status": "ok"}


@app.delete("/api/eval/cache")
async def clear_eval_cache(request: Request) -> dict[str, str]:
    _require_test_eval_routes(request)
    async with request.app.state.db_pool.acquire() as conn:
        await conn.execute("DELETE FROM response_cache")
    logger.info("eval.cache.cleared")
    return {"status": "ok"}


@app.get("/api/eval/cache/stats")
async def get_eval_cache_stats(
    request: Request,
    team_id: int | None = None,
    window_hours: int = 24,
) -> dict:
    _require_test_eval_routes(request)
    async with request.app.state.db_pool.acquire() as conn:
        return await _compute_cache_stats(conn, team_id=team_id, window_hours=window_hours)


@app.get("/api/eval/traces")
async def list_eval_traces(
    request: Request,
    team_id: int | None = None,
    trace_id: str | None = None,
    limit: int = 50,
) -> dict[str, list[dict]]:
    _require_test_eval_routes(request)
    clamped_limit = max(1, min(100, int(limit)))
    clauses: list[str] = []
    params: list = []
    if team_id is not None:
        params.append(int(team_id))
        clauses.append(f"team_id = ${len(params)}")
    if trace_id is not None and trace_id.strip():
        params.append(trace_id.strip())
        clauses.append(f"trace_id = ${len(params)}")
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(clamped_limit)
    sql = f"""
        SELECT
            trace_id,
            team_id,
            status_code,
            outcome,
            requested_model,
            policy_name,
            prompt_name,
            prompt_version,
            provider,
            model_id,
            cache_status,
            fallback_used,
            attempts,
            is_stream,
            latency_ms,
            prompt_tokens,
            billable_output_tokens,
            cost_inr,
            error_code,
            schema_repair_attempted,
            schema_repaired,
            prompt_preview,
            response_preview,
            redacted_counts,
            created_at
        FROM request_traces
        {where_sql}
        ORDER BY created_at DESC, id DESC
        LIMIT ${len(params)}
    """
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(sql, *params)

    traces: list[dict] = []
    for row in rows:
        rc = row["redacted_counts"]
        if isinstance(rc, str):
            import json as _json
            rc = _json.loads(rc)
        traces.append(
            {
                "trace_id": row["trace_id"],
                "team_id": row["team_id"],
                "status_code": int(row["status_code"]),
                "outcome": row["outcome"],
                "requested_model": row["requested_model"],
                "policy_name": row["policy_name"],
                "prompt_name": row["prompt_name"],
                "prompt_version": int(row["prompt_version"]) if row["prompt_version"] is not None else None,
                "provider": row["provider"],
                "model_id": row["model_id"],
                "cache_status": row["cache_status"],
                "fallback_used": bool(row["fallback_used"]),
                "attempts": row["attempts"],
                "is_stream": bool(row["is_stream"]),
                "latency_ms": int(row["latency_ms"]),
                "prompt_tokens": int(row["prompt_tokens"]),
                "billable_output_tokens": int(row["billable_output_tokens"]),
                "cost_inr": str(row["cost_inr"]),
                "error_code": row["error_code"],
                "schema_repair_attempted": bool(row["schema_repair_attempted"]),
                "schema_repaired": bool(row["schema_repaired"]),
                "prompt_preview": row["prompt_preview"],
                "response_preview": row["response_preview"],
                "redacted_counts": rc if isinstance(rc, dict) else {},
                "created_at": row["created_at"].isoformat() if row["created_at"] else None,
            }
        )
    return {"traces": traces}


@app.delete("/api/eval/traces")
async def clear_eval_traces(request: Request) -> dict[str, str]:
    _require_test_eval_routes(request)
    async with request.app.state.db_pool.acquire() as conn:
        await conn.execute("DELETE FROM request_traces")
    logger.info("eval.traces.cleared")
    return {"status": "ok"}
