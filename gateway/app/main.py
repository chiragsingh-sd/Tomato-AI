import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import logging
import os
import random
import re
import time
from typing import Any
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from redis.asyncio import Redis
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.adapters import OpenAICompatibleAdapter, ProviderAdapter
from app.adapters.openai_compat import normalize_completion_body
from app.cache import (
    ResponseCache,
    build_embedder,
    compute_cache_key,
    compute_scope_hash,
    is_cache_eligible,
    is_cacheable_response,
    parse_cache_bypass,
)
from app.config import get_settings
from app.db import create_pool
from app.errors import openai_error
from app.limits import (
    RateLimiter,
    find_blocked_topic,
    parse_usd_to_inr_rate,
    quantize_usd,
    usd_to_inr,
)
from app.moderation import (
    HeuristicModerationProvider,
    parse_fail_mode,
    rolling_window_tail_size,
    safe_check_non_stream,
)
from app.prompts import (
    InvalidPromptReferenceError,
    MissingPromptVariableError,
    PromptNotFoundError,
    PromptRegistryClient,
    parse_prompt_reference,
)
from app.resilience import (
    CircuitBreakerStore,
    LatencyTracker,
    ModelConcurrencyLimiter,
    classify_status,
    compute_backoff_seconds,
)
from app.schema_validation import (
    build_repair_payload,
    parse_json_schema_format,
    validate_json_output,
)
from app.routing import (
    Candidate,
    StrategyModelRow,
    build_candidate_chain,
    build_candidates_from_policy,
    default_chain,
    filter_passthrough_headers,
    normalize_policy_name,
    parse_allow_fallback,
    parse_chaos_fail_providers,
    rank_strategy_candidates,
)
from app.tracing import TraceEmitter, sanitize_session_id
from shared.keys import hash_api_key
from shared.pricing import calculate_cost_usd, extract_billable_tokens
from shared.redaction import (
    extract_prompt_text,
    extract_response_text,
    merge_redaction_counts,
    redact_text,
    redact_messages,
)


@dataclass(frozen=True)
class TeamContext:
    team_id: int
    key_id: int
    routing_policy: str | None
    rpm: int | None
    budget_inr: Decimal | None
    spent_inr: Decimal
    blocked_topics: list[str]
    output_guardrail_mode: str = "off"
    blocked_output_topics: list[str] = None  # type: ignore[assignment]
    redact_output_secrets: bool = False
    is_eval: bool = False
    token_budget: int | None = None
    tokens_used: int = 0
    tokens_reserved: int = 0

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
# Prevent httpx/httpcore from ever logging headers or URLs at debug level.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("gateway")

_UNSAFE_LOG_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_STREAM_ERROR_CODES = frozenset({"upstream_stream_truncated", "upstream_stream_interrupted"})
_STREAM_PREVIEW_BUFFER_MAX = 2048


def _sanitize_for_log(value: str, max_len: int = 64) -> str:
    return _UNSAFE_LOG_CHARS.sub("", value)[:max_len]


_SHADOW_SEMAPHORE = asyncio.Semaphore(4)
_SHADOW_TASKS: set[asyncio.Task[Any]] = set()


async def _run_shadow_call(
    *,
    db_pool,
    usd_to_inr_rate: Decimal,
    adapter: ProviderAdapter,
    shadow_provider: str,
    shadow_model: str,
    payload: dict[str, Any],
    trace_id: str,
    team_id: int,
    primary_provider: str,
    primary_model: str,
    primary_latency_ms: int,
    primary_cost_inr: Decimal,
    primary_text: str | None,
) -> None:
    """Execute one bounded, non-blocking shadow call and record cost + comparison."""
    acquired = False
    try:
        try:
            await asyncio.wait_for(_SHADOW_SEMAPHORE.acquire(), timeout=0.05)
            acquired = True
        except asyncio.TimeoutError:
            logger.info("shadow.dropped_saturated trace_id=%s", trace_id)
            return

        shadow_payload = dict(payload)
        shadow_payload["model"] = shadow_model
        shadow_payload["stream"] = False
        shadow_payload.pop("stream_options", None)

        t0 = time.monotonic()
        result = await adapter.chat_completion(
            payload=shadow_payload,
            resolved_model=shadow_model,
            passthrough_headers={},
            request_timeout_seconds=5.0,
        )
        shadow_latency_ms = max(0, int((time.monotonic() - t0) * 1000))

        shadow_prompt_tokens = 0
        shadow_billable_tokens = 0
        shadow_cost_inr = Decimal("0")
        response_match: bool | None = None
        error_code: str | None = None

        if result.status_code == 200 and isinstance(result.body, dict):
            usage = result.body.get("usage") if isinstance(result.body.get("usage"), dict) else None
            shadow_prompt_tokens, shadow_billable_tokens, shadow_cost_inr = await _record_usage_ledger(
                db_pool,
                usd_to_inr_rate,
                f"{trace_id}:shadow",
                team_id,
                shadow_provider,
                shadow_model,
                usage,
            )
            shadow_text = extract_response_text(result.body)
            if primary_text is not None and shadow_text is not None:
                response_match = primary_text.strip() == shadow_text.strip()
        else:
            error_code = result.error_code or f"http_{result.status_code}"

        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO shadow_runs (
                    trace_id, team_id,
                    primary_provider, primary_model, primary_latency_ms, primary_cost_inr,
                    shadow_provider, shadow_model, shadow_status_code, shadow_latency_ms,
                    shadow_prompt_tokens, shadow_billable_output_tokens, shadow_cost_inr,
                    response_match, error_code
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                ON CONFLICT (trace_id) DO NOTHING
                """,
                trace_id,
                team_id,
                primary_provider,
                primary_model,
                primary_latency_ms,
                primary_cost_inr,
                shadow_provider,
                shadow_model,
                result.status_code,
                shadow_latency_ms,
                shadow_prompt_tokens,
                shadow_billable_tokens,
                shadow_cost_inr,
                response_match,
                error_code,
            )
    except Exception:
        logger.warning("shadow.call_failed trace_id=%s", trace_id, exc_info=True)
    finally:
        if acquired:
            _SHADOW_SEMAPHORE.release()


def _tomato_headers(
    trace_id: str,
    provider_name: str | None = None,
    fallback: bool = False,
    attempts: list[str] | None = None,
    cache_status: str = "MISS",
    guardrail_status: str | None = None,
    ab_experiment_name: str | None = None,
    ab_variant: str | None = None,
) -> dict[str, str]:
    headers = {"X-Tomato-Trace-Id": trace_id}
    if provider_name is not None:
        headers["X-Tomato-Provider"] = provider_name
        headers["X-Tomato-Cache"] = cache_status
        headers["X-Tomato-Fallback"] = "true" if fallback else "false"
    if attempts is not None:
        headers["X-Tomato-Attempts"] = ",".join(attempts)
    if guardrail_status is not None:
        headers["X-Tomato-Guardrail"] = guardrail_status
    if ab_experiment_name is not None:
        headers["X-Tomato-AB-Experiment"] = ab_experiment_name
    if ab_variant is not None:
        headers["X-Tomato-AB-Variant"] = ab_variant
    return headers


def _with_headers(resp: JSONResponse, headers: dict[str, str]) -> JSONResponse:
    for key, value in headers.items():
        resp.headers[key] = value
    return resp


def _attach_x_tomato(
    body: dict[str, Any],
    *,
    resolved_model: str,
    provider_name: str,
    fallback: bool,
    cache_status: str,
    trace_id: str,
    attempts: list[str],
) -> dict[str, Any]:
    existing_id = body.get("id")
    keep_id = existing_id if isinstance(existing_id, str) and existing_id.startswith("chatcmpl-") else None
    clean = normalize_completion_body(body, resolved_model, completion_id=keep_id)
    clean["x_tomato"] = {
        "provider": provider_name,
        "model": resolved_model,
        "fallback": bool(fallback),
        "cache": cache_status,
        "trace_id": trace_id,
        "attempts": list(attempts),
    }
    return clean


def _validate_tool_message_sequence(messages: Any) -> str | None:
    """Reject orphan role='tool' messages that lack a preceding assistant tool_calls block."""
    if not isinstance(messages, list):
        return None
    pending_ids: set[str] | None = None
    saw_tool_calls = False
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant" and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
            saw_tool_calls = True
            ids = {
                str(tc["id"]).strip()
                for tc in msg["tool_calls"]
                if isinstance(tc, dict) and isinstance(tc.get("id"), str) and str(tc["id"]).strip()
            }
            pending_ids = ids if ids else None
            continue
        if role == "tool":
            if not saw_tool_calls:
                return f"Message at index {idx} has role 'tool' without a preceding assistant message containing 'tool_calls'."
            tc_id = msg.get("tool_call_id")
            if pending_ids is not None and isinstance(tc_id, str) and tc_id.strip() and tc_id.strip() not in pending_ids:
                return f"Message at index {idx} has role 'tool' with 'tool_call_id' that does not match a preceding assistant tool call."
            continue
        saw_tool_calls = False
        pending_ids = None
    return None


def _is_empty_reasoning_length(body: Any) -> bool:
    if not isinstance(body, dict):
        return False
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    ch0 = choices[0]
    if not isinstance(ch0, dict) or ch0.get("finish_reason") != "length":
        return False
    msg = ch0.get("message")
    if not isinstance(msg, dict) or msg.get("tool_calls"):
        return False
    content = msg.get("content")
    return content is None or (isinstance(content, str) and not content.strip())


def _extract_sse_error_code(sse_bytes: bytes) -> str | None:
    if not sse_bytes.startswith(b"data: "):
        return None
    raw = sse_bytes[6:].strip()
    if raw == b"[DONE]":
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
        code = obj["error"].get("code")
        return str(code) if code is not None else "stream_error"
    return None


def _extract_sse_delta_text(sse_bytes: bytes) -> str:
    if not sse_bytes.startswith(b"data: "):
        return ""
    raw = sse_bytes[6:].strip()
    if raw == b"[DONE]":
        return ""
    try:
        obj = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(obj, dict):
        return ""
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if isinstance(content, str):
        return content
    return ""


def _extract_sse_delta_tool_args(sse_bytes: bytes) -> str:
    if not sse_bytes.startswith(b"data: "):
        return ""
    raw = sse_bytes[6:].strip()
    if raw == b"[DONE]":
        return ""
    try:
        obj = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(obj, dict):
        return ""
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return ""
    tcs = delta.get("tool_calls")
    if not isinstance(tcs, list):
        return ""
    parts: list[str] = []
    for tc in tcs:
        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
            args = tc["function"].get("arguments")
            if isinstance(args, str) and args:
                parts.append(args)
    return "".join(parts)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    providers = settings.providers
    provider_names = [p.name for p in providers]
    if settings.default_provider not in provider_names:
        raise ValueError(
            f"DEFAULT_PROVIDER '{settings.default_provider}' is not in PROVIDERS_CONFIG: {provider_names}"
        )

    app.state.settings = settings
    app.state.reasoning_retry_count = 0
    app.state.usd_to_inr_rate = parse_usd_to_inr_rate(settings.usd_to_inr_rate)
    app.state.output_guardrail_fail_mode = parse_fail_mode(settings.output_guardrail_fail_mode)
    app.state.moderation = HeuristicModerationProvider()
    app.state.providers = providers
    app.state.db_pool = await create_pool(settings.database_url)
    embedder = build_embedder(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        dim=settings.embedding_dim,
        timeout_ms=settings.embedding_timeout_ms,
        base_url=settings.embedding_base_url,
        gemini_api_key=settings.gemini_api_key,
    )
    app.state.embedder = embedder
    app.state.cache = ResponseCache(
        db_pool=app.state.db_pool,
        embedder=embedder,
        ttl_seconds=settings.cache_ttl_seconds,
        similarity_threshold=settings.cache_similarity_threshold,
        embed_timeout_ms=settings.embedding_timeout_ms,
    )
    app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
    app.state.prompts = PromptRegistryClient(app.state.db_pool, app.state.redis)
    app.state.tracer = TraceEmitter(
        app.state.redis,
        enabled=settings.traces_enabled,
        stream_key=settings.traces_stream_key,
        stream_maxlen=settings.traces_stream_maxlen,
        include_previews=settings.traces_include_previews,
        preview_max_chars=settings.traces_preview_max_chars,
    )
    app.state.rate_limiter = RateLimiter(app.state.redis)
    app.state.cb = CircuitBreakerStore(
        redis=app.state.redis,
        failure_threshold=settings.cb_failure_threshold,
        min_request_volume=settings.cb_min_request_volume,
        recovery_timeout_seconds=settings.cb_recovery_timeout_seconds,
        probe_ttl_seconds=settings.cb_probe_ttl_seconds,
        half_open_max_probes=settings.cb_half_open_max_probes,
        half_open_success_threshold=settings.cb_half_open_success_threshold,
        default_cooldown_seconds=settings.rate_limit_default_cooldown_seconds,
        max_cooldown_seconds=settings.rate_limit_max_cooldown_seconds,
    )
    app.state.concurrency = ModelConcurrencyLimiter(
        max_concurrent=settings.model_max_concurrency,
        queue_wait_seconds=settings.model_queue_wait_seconds,
    )
    app.state.latency_tracker = LatencyTracker(
        redis=app.state.redis,
        alpha=settings.latency_ewma_alpha,
        min_samples=settings.fastest_min_samples,
        ttl_seconds=settings.latency_ewma_ttl_seconds,
    )

    # One shared adapter (and underlying httpx.AsyncClient) per configured provider.
    app.state.adapters = {
        p.name: OpenAICompatibleAdapter(
            p,
            timeout_seconds=settings.provider_request_timeout_seconds,
            connect_timeout_seconds=settings.provider_connect_timeout_seconds,
            stream_read_timeout_seconds=settings.provider_stream_read_timeout_seconds,
        )
        for p in providers
    }
    logger.info(
        "gateway started default_provider=%s providers=%s",
        settings.default_provider,
        provider_names,
    )
    try:
        yield
    finally:
        await app.state.embedder.aclose()
        for adapter in app.state.adapters.values():
            await adapter.close()
        await app.state.redis.aclose()
        await app.state.db_pool.close()
        logger.info("gateway stopped")


app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    error_type = "authentication_error" if exc.status_code == 401 else "invalid_request_error"
    code = "invalid_api_key" if exc.status_code == 401 else None
    return openai_error(exc.status_code, str(exc.detail), error_type=error_type, code=code)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, _exc: RequestValidationError) -> JSONResponse:
    return openai_error(400, "Invalid request payload.", error_type="invalid_request_error")


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    trace_id = str(uuid.uuid4())
    logger.exception("unhandled gateway error trace_id=%s", trace_id)
    resp = openai_error(500, "Internal server error.", error_type="server_error", code="internal_error")
    return _with_headers(resp, _tomato_headers(trace_id))


def _extract_bearer_token(auth_header: str | None) -> str | None:
    if not auth_header:
        return None
    parts = auth_header.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


async def _authenticate(request: Request) -> tuple[TeamContext | None, JSONResponse | None]:
    """Validate Authorization Bearer token against Postgres and return (TeamContext, error).

    Releases the DB connection immediately so no transaction is held during upstream calls.
    Never caches misses (or hits), so newly created keys work immediately.
    """
    raw_token = _extract_bearer_token(request.headers.get("authorization"))
    if not raw_token:
        return (
            None,
            openai_error(
                status_code=401,
                message="Missing or invalid Authorization header.",
                error_type="authentication_error",
                code="invalid_api_key",
            ),
        )

    key_hash = hash_api_key(raw_token)
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT ak.id AS key_id, ak.team_id, t.routing_policy, t.rpm, t.budget_inr, t.spent_inr, t.blocked_topics,
                   t.output_guardrail_mode, t.blocked_output_topics, t.redact_output_secrets, t.is_eval,
                   t.token_budget, t.tokens_used, t.tokens_reserved
            FROM api_keys ak
            JOIN teams t ON t.id = ak.team_id
            WHERE ak.key_hash = $1 AND ak.revoked_at IS NULL
            """,
            key_hash,
        )

    if row is None:
        return (
            None,
            openai_error(
                status_code=401,
                message="Invalid API key.",
                error_type="authentication_error",
                code="invalid_api_key",
            ),
        )
    return (
        TeamContext(
            team_id=int(row["team_id"]),
            key_id=int(row["key_id"]),
            routing_policy=row["routing_policy"],
            rpm=int(row["rpm"]) if row["rpm"] is not None else None,
            budget_inr=Decimal(str(row["budget_inr"])) if row["budget_inr"] is not None else None,
            spent_inr=Decimal(str(row["spent_inr"])) if row["spent_inr"] is not None else Decimal("0"),
            blocked_topics=list(row["blocked_topics"] or []),
            output_guardrail_mode=str(row["output_guardrail_mode"] or "off"),
            blocked_output_topics=list(row["blocked_output_topics"] or []),
            redact_output_secrets=bool(row["redact_output_secrets"]),
            is_eval=bool(row["is_eval"]),
            token_budget=int(row["token_budget"]) if row["token_budget"] is not None else None,
            tokens_used=int(row["tokens_used"] or 0),
            tokens_reserved=int(row["tokens_reserved"] or 0),
        ),
        None,
    )


async def _is_eval_daily_cap_exceeded(db_pool, daily_cap_inr: Decimal) -> bool:
    """Check global daily eval spend + active reservations against EVAL_DAILY_BUDGET_CAP_INR."""
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT
                COALESCE((
                    SELECT SUM(ul.cost_inr)
                    FROM usage_ledger ul
                    JOIN teams t ON t.id = ul.team_id
                    WHERE t.is_eval = true
                      AND ul.created_at >= date_trunc('day', NOW())
                ), 0) AS daily_spend,
                COALESCE((
                    SELECT SUM(reserved_inr)
                    FROM teams
                    WHERE is_eval = true
                ), 0) AS daily_reserved
            """
        )
    total = Decimal(str(row["daily_spend"] or 0)) + Decimal(str(row["daily_reserved"] or 0))
    return total >= daily_cap_inr


async def _estimate_reservation(
    db_pool,
    usd_to_inr_rate: Decimal,
    candidates: list[Candidate],
    payload: dict[str, Any],
    prompt_text: str,
) -> tuple[Decimal, int]:
    """Estimate conservative upper-bound (cost_inr, tokens) to reserve atomically before provider calls."""
    raw_max = payload.get("max_completion_tokens")
    if raw_max is None:
        raw_max = payload.get("max_tokens")
    if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
        est_out_tokens = raw_max
    else:
        est_out_tokens = 128

    est_in_tokens = max(1, len(prompt_text) // 4) + 8
    est_tokens = est_in_tokens + est_out_tokens

    if not candidates:
        return Decimal("0"), est_tokens
    pairs = [(c.provider.name, c.model) for c in candidates]
    providers_list = [p for p, _ in pairs]
    models_list = [m for _, m in pairs]
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT input_usd_per_1m, output_usd_per_1m
            FROM provider_models
            WHERE (provider, model_id) IN (
                SELECT * FROM unnest($1::text[], $2::text[])
            )
            """,
            providers_list,
            models_list,
        )
    if not rows:
        return Decimal("0"), est_tokens
    max_in_rate = max(Decimal(str(r["input_usd_per_1m"])) for r in rows)
    max_out_rate = max(Decimal(str(r["output_usd_per_1m"])) for r in rows)

    est_cost_usd = quantize_usd(
        (Decimal(est_in_tokens) * max_in_rate + Decimal(est_out_tokens) * max_out_rate)
        / Decimal("1000000")
    )
    return usd_to_inr(est_cost_usd, usd_to_inr_rate), est_tokens


async def _reserve_budgets(
    db_pool,
    team_id: int,
    reserve_inr: Decimal,
    reserve_tokens: int,
) -> tuple[bool, str | None]:
    """Atomically reserve both INR and token budgets in a single SQL UPDATE on teams."""
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE teams
            SET reserved_inr = reserved_inr + $1,
                tokens_reserved = tokens_reserved + $2
            WHERE id = $3
              AND (
                  budget_inr IS NULL
                  OR (
                      spent_inr + reserved_inr < budget_inr
                      AND spent_inr + reserved_inr + $1 <= budget_inr
                  )
              )
              AND (
                  token_budget IS NULL
                  OR (
                      tokens_used + tokens_reserved < token_budget
                      AND tokens_used + tokens_reserved + $2 <= token_budget
                  )
              )
            RETURNING id
            """,
            reserve_inr,
            reserve_tokens,
            team_id,
        )
        if row is not None:
            return True, None
        state = await conn.fetchrow(
            """
            SELECT budget_inr, spent_inr, reserved_inr, token_budget, tokens_used, tokens_reserved
            FROM teams
            WHERE id = $1
            """,
            team_id,
        )
    if state is not None and state["budget_inr"] is not None:
        b_inr = Decimal(str(state["budget_inr"]))
        s_inr = Decimal(str(state["spent_inr"] or 0))
        r_inr = Decimal(str(state["reserved_inr"] or 0))
        if s_inr + r_inr >= b_inr or s_inr + r_inr + reserve_inr > b_inr:
            return False, "budget_exceeded"
    if state is not None and state["token_budget"] is not None:
        t_bud = int(state["token_budget"])
        t_used = int(state["tokens_used"] or 0)
        t_res = int(state["tokens_reserved"] or 0)
        if t_used + t_res >= t_bud or t_used + t_res + reserve_tokens > t_bud:
            return False, "token_budget_exceeded"
    return False, "budget_exceeded"


async def _release_reservation(
    db_pool,
    team_id: int,
    reserve_inr: Decimal,
    reserve_tokens: int = 0,
) -> None:
    """Release unused INR and token reservations atomically (never drops below zero)."""
    if reserve_inr <= 0 and reserve_tokens <= 0:
        return
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE teams
                SET reserved_inr = GREATEST(0, reserved_inr - $1),
                    tokens_reserved = GREATEST(0, tokens_reserved - $2)
                WHERE id = $3
                """,
                reserve_inr,
                reserve_tokens,
                team_id,
            )
    except Exception:
        logger.warning("budget.release_failed team_id=%s", team_id, exc_info=True)


async def _record_usage_ledger(
    db_pool,
    usd_to_inr_rate: Decimal,
    trace_id: str,
    team_id: int,
    provider_name: str,
    model_id: str,
    usage: dict[str, Any] | None,
    release_reserve_inr: Decimal = Decimal("0"),
    release_reserve_tokens: int = 0,
) -> tuple[int, int, Decimal]:
    """Persist one usage_ledger row (deduped by UNIQUE trace_id), increment teams.spent_inr
    and teams.tokens_used, and release reservations atomically in the same transaction.

    Returns (prompt_tokens, billable_output_tokens, cost_inr) for trace reuse.
    """
    if not isinstance(usage, dict):
        await _release_reservation(db_pool, team_id, release_reserve_inr, release_reserve_tokens)
        return (0, 0, Decimal("0"))
    try:
        tokens = extract_billable_tokens(usage)
        actual_tokens = tokens.prompt_tokens + tokens.billable_output_tokens
        async with db_pool.acquire() as conn:
            price_row = await conn.fetchrow(
                """
                SELECT input_usd_per_1m, output_usd_per_1m
                FROM provider_models
                WHERE provider = $1 AND model_id = $2
                """,
                provider_name,
                model_id,
            )
            if price_row is None:
                logger.warning(
                    "usage.price_missing trace_id=%s provider=%s model=%s",
                    trace_id,
                    provider_name,
                    _sanitize_for_log(model_id),
                )
                in_rate = Decimal("0")
                out_rate = Decimal("0")
            else:
                in_rate = Decimal(str(price_row["input_usd_per_1m"]))
                out_rate = Decimal(str(price_row["output_usd_per_1m"]))

            cost_usd = quantize_usd(calculate_cost_usd(usage, in_rate, out_rate))
            cost_inr = usd_to_inr(cost_usd, usd_to_inr_rate)

            async with conn.transaction():
                inserted_id = await conn.fetchval(
                    """
                    INSERT INTO usage_ledger (
                        trace_id,
                        team_id,
                        provider,
                        model_id,
                        prompt_tokens,
                        visible_completion_tokens,
                        reasoning_tokens,
                        billable_output_tokens,
                        cost_usd,
                        cost_inr
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    ON CONFLICT (trace_id) DO NOTHING
                    RETURNING id
                    """,
                    trace_id,
                    team_id,
                    provider_name,
                    model_id,
                    tokens.prompt_tokens,
                    tokens.visible_completion_tokens,
                    tokens.reasoning_tokens,
                    tokens.billable_output_tokens,
                    cost_usd,
                    cost_inr,
                )
                if inserted_id is not None:
                    await conn.execute(
                        """
                        UPDATE teams
                        SET spent_inr = spent_inr + $1,
                            reserved_inr = GREATEST(0, reserved_inr - $2),
                            tokens_used = tokens_used + $3,
                            tokens_reserved = GREATEST(0, tokens_reserved - $4)
                        WHERE id = $5
                        """,
                        cost_inr,
                        release_reserve_inr,
                        actual_tokens,
                        release_reserve_tokens,
                        team_id,
                    )
                elif release_reserve_inr > 0 or release_reserve_tokens > 0:
                    await conn.execute(
                        """
                        UPDATE teams
                        SET reserved_inr = GREATEST(0, reserved_inr - $1),
                            tokens_reserved = GREATEST(0, tokens_reserved - $2)
                        WHERE id = $3
                        """,
                        release_reserve_inr,
                        release_reserve_tokens,
                        team_id,
                    )
        return (tokens.prompt_tokens, tokens.billable_output_tokens, cost_inr)
    except Exception:
        logger.warning("usage.record_failed trace_id=%s team_id=%s", trace_id, team_id, exc_info=True)
        await _release_reservation(db_pool, team_id, release_reserve_inr, release_reserve_tokens)
        return (0, 0, Decimal("0"))


async def _lookup_policy(request: Request, policy_name: str):
    async with request.app.state.db_pool.acquire() as conn:
        return await conn.fetchrow(
            "SELECT name, strategy, candidates FROM routing_policies WHERE name = $1",
            policy_name,
        )


async def _load_strategy_models(db_pool) -> list[StrategyModelRow]:
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT provider, model_id, supports_stream, supports_tools, supports_json,
                   input_usd_per_1m, output_usd_per_1m, enabled, quality_tier, latency_prior_ms
            FROM provider_models
            WHERE enabled = true
            """
        )
    return [
        StrategyModelRow(
            provider=str(r["provider"]),
            model_id=str(r["model_id"]),
            supports_stream=bool(r["supports_stream"]),
            supports_tools=bool(r["supports_tools"]),
            supports_json=bool(r["supports_json"]),
            input_usd_per_1m=Decimal(str(r["input_usd_per_1m"])),
            output_usd_per_1m=Decimal(str(r["output_usd_per_1m"])),
            enabled=bool(r["enabled"]),
            quality_tier=int(r["quality_tier"]),
            latency_prior_ms=int(r["latency_prior_ms"]),
        )
        for r in rows
    ]


def _log_attempt(
    trace_id: str,
    team_id: int,
    provider_name: str,
    model: str,
    attempt_num: int,
    status: int | str,
    outcome: str,
    latency_ms: int,
    cb_state: str,
) -> None:
    logger.info(
        "chat.attempt trace_id=%s team_id=%s provider=%s model=%s attempt=%s status=%s outcome=%s latency_ms=%s cb_state=%s",
        trace_id,
        team_id,
        provider_name,
        _sanitize_for_log(model),
        attempt_num,
        status,
        outcome,
        latency_ms,
        cb_state,
    )


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    async with request.app.state.db_pool.acquire() as conn:
        await conn.fetchval("SELECT 1")
    raw_commit = (os.getenv("GIT_COMMIT") or "").strip()
    commit = (
        raw_commit
        if raw_commit and raw_commit != "unknown"
        else ((os.getenv("RENDER_GIT_COMMIT") or "").strip() or "unknown")
    )
    return {
        "status": "ok",
        "service": "gateway",
        "commit": commit,
    }


@app.get("/v1/models")
async def list_models(request: Request):
    _team, auth_error = await _authenticate(request)
    if auth_error is not None:
        return auth_error

    model_ids: list[str] = ["auto"]
    seen: set[str] = {"auto"}
    for provider in request.app.state.providers:
        for model_id in provider.models:
            if model_id not in seen:
                seen.add(model_id)
                model_ids.append(model_id)

    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": 0,
                "owned_by": "tomato-ai",
            }
            for model_id in model_ids
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    trace_id = str(uuid.uuid4())
    session_id = sanitize_session_id(request.headers.get("x-tomato-session-id"))
    req_start = time.monotonic()
    phase_ms: dict[str, float] = {"auth": 0.0, "rl": 0.0, "redact": 0.0, "reserve": 0.0, "cache": 0.0, "post": 0.0}
    settings = request.app.state.settings
    cb: CircuitBreakerStore = request.app.state.cb
    tracer: TraceEmitter = request.app.state.tracer

    _t_auth = time.perf_counter()
    team, auth_error = await _authenticate(request)
    phase_ms["auth"] = (time.perf_counter() - _t_auth) * 1000.0
    if auth_error is not None or team is None:
        return _with_headers(auth_error, _tomato_headers(trace_id))
    team_id = team.team_id
    team_policy = team.routing_policy

    try:
        allow_fallback = parse_allow_fallback(request.headers.get("x-tomato-allow-fallback"))
    except ValueError as exc:
        return _with_headers(
            openai_error(400, str(exc), error_type="invalid_request_error", param="X-Tomato-Allow-Fallback"),
            _tomato_headers(trace_id),
        )

    try:
        cache_bypass = parse_cache_bypass(
            request.headers.get("x-tomato-cache-control"),
            request.headers.get("cache-control"),
        )
    except ValueError as exc:
        return _with_headers(
            openai_error(400, str(exc), error_type="invalid_request_error", param="X-Tomato-Cache-Control"),
            _tomato_headers(trace_id),
        )

    try:
        chaos_fail_providers = parse_chaos_fail_providers(request.headers.get("x-tomato-chaos"))
    except ValueError as exc:
        return _with_headers(
            openai_error(400, str(exc), error_type="invalid_request_error", param="X-Tomato-Chaos"),
            _tomato_headers(trace_id),
        )

    try:
        payload = await request.json()
    except (json.JSONDecodeError, ValueError):
        return _with_headers(
            openai_error(400, "Request body must be valid JSON.", error_type="invalid_request_error"),
            _tomato_headers(trace_id),
        )

    if not isinstance(payload, dict):
        return _with_headers(
            openai_error(400, "Request body must be a JSON object.", error_type="invalid_request_error"),
            _tomato_headers(trace_id),
        )

    raw_model = payload.get("model")
    if raw_model is not None and not isinstance(raw_model, str):
        return _with_headers(
            openai_error(400, "'model' must be a string.", error_type="invalid_request_error", param="model"),
            _tomato_headers(trace_id),
        )

    raw_stream = payload.get("stream", False)
    if not isinstance(raw_stream, bool):
        return _with_headers(
            openai_error(400, "'stream' must be a boolean.", error_type="invalid_request_error", param="stream"),
            _tomato_headers(trace_id),
        )

    tool_seq_err = _validate_tool_message_sequence(payload.get("messages"))
    if tool_seq_err is not None:
        return _with_headers(
            openai_error(
                status_code=400,
                message=tool_seq_err,
                error_type="invalid_request_error",
                param="messages",
                code="invalid_tool_message_sequence",
            ),
            _tomato_headers(trace_id),
        )

    json_schema, schema_err = parse_json_schema_format(payload)
    if schema_err is not None:
        return _with_headers(
            openai_error(
                status_code=400,
                message=schema_err,
                error_type="invalid_request_error",
                param="response_format",
                code="invalid_json_schema",
            ),
            _tomato_headers(trace_id),
        )
    # Streaming requests pass through without JSON-schema buffering/validation.
    active_json_schema = json_schema if not raw_stream else None

    # Resolve optional Tomato prompt registry reference and ALWAYS strip tomato_prompt before upstream/cache.
    resolved_prompt_name: str | None = None
    resolved_prompt_version: int | None = None
    rendered_prompt_text: str | None = None
    try:
        prompt_ref = parse_prompt_reference(
            payload,
            request.headers.get("x-tomato-prompt"),
            request.headers.get("x-tomato-prompt-version"),
        )
    except InvalidPromptReferenceError as exc:
        return _with_headers(
            openai_error(400, str(exc), error_type="invalid_request_error", param="tomato_prompt", code="invalid_prompt_reference"),
            _tomato_headers(trace_id),
        )
    if "tomato_prompt" in payload:
        payload = {k: v for k, v in payload.items() if k != "tomato_prompt"}
    if prompt_ref is not None:
        try:
            prompt_rec, rendered_prompt_text = await request.app.state.prompts.resolve(prompt_ref)
        except PromptNotFoundError as exc:
            return _with_headers(
                openai_error(404, str(exc), error_type="invalid_request_error", param="tomato_prompt", code="prompt_not_found"),
                _tomato_headers(trace_id),
            )
        except MissingPromptVariableError as exc:
            return _with_headers(
                openai_error(400, str(exc), error_type="invalid_request_error", param="tomato_prompt", code="missing_prompt_variable"),
                _tomato_headers(trace_id),
            )
        resolved_prompt_name = prompt_rec.prompt_name
        resolved_prompt_version = prompt_rec.version
        orig_msgs = payload.get("messages")
        new_msgs = [{"role": "system", "content": rendered_prompt_text}]
        if isinstance(orig_msgs, list):
            new_msgs.extend(orig_msgs)
        payload = {**payload, "messages": new_msgs}

    guardrail_mode = team.output_guardrail_mode
    guardrail_active = guardrail_mode != "off"
    if raw_stream and guardrail_mode == "redact":
        return _with_headers(
            openai_error(
                status_code=422,
                message="Streaming responses are not supported when output_guardrail_mode is 'redact'.",
                error_type="invalid_request_error",
                code="output_guardrail_stream_unsupported",
            ),
            _tomato_headers(trace_id, guardrail_status="BLOCKED"),
        )

    raw_prompt_text = extract_prompt_text(payload.get("messages"))
    req_model_for_trace = raw_model if raw_model else "auto"
    header_policy_raw = request.headers.get("x-tomato-policy")
    resolved_policy_name = (
        normalize_policy_name(header_policy_raw)
        or normalize_policy_name(team_policy)
        or "default"
    )

    # Check order: RPM (per key) -> blocked_topics -> redact PII -> budget (before any upstream call).
    rate_limiter: RateLimiter = request.app.state.rate_limiter
    _t_rl = time.perf_counter()
    allowed, retry_after_s, rl_remaining, rl_reset_s = await rate_limiter.check_rpm_with_info(
        team.key_id, team.rpm
    )
    phase_ms["rl"] = (time.perf_counter() - _t_rl) * 1000.0
    rl_headers: dict[str, str] = {}
    if team.rpm is not None:
        rl_headers = {
            "X-RateLimit-Limit-Requests": str(team.rpm),
            "X-RateLimit-Remaining-Requests": str(max(0, rl_remaining)),
            "X-RateLimit-Reset-Requests": str(max(1, rl_reset_s)),
        }
    if not allowed:
        logger.info("chat.rejected trace_id=%s team_id=%s outcome=rpm_limit", trace_id, team_id)
        await tracer.emit_trace(
            trace_id=trace_id,
            session_id=session_id,
            team_id=team_id,
            status_code=429,
            outcome="rpm_limited",
            requested_model=req_model_for_trace,
            policy_name=resolved_policy_name,
            prompt_name=resolved_prompt_name,
            prompt_version=resolved_prompt_version,
            is_stream=raw_stream,
            latency_ms=int((time.monotonic() - req_start) * 1000),
            error_code="rate_limit_exceeded",
            raw_prompt=raw_prompt_text,
        )
        hdrs = {**_tomato_headers(trace_id), **rl_headers, "Retry-After": str(max(1, retry_after_s))}
        return _with_headers(
            openai_error(
                status_code=429,
                message="API key rate limit (RPM) exceeded.",
                error_type="rate_limit_error",
                code="rate_limit_exceeded",
            ),
            hdrs,
        )

    matched_topic = find_blocked_topic(payload.get("messages"), team.blocked_topics)
    if matched_topic is not None:
        # Never log prompt contents or matched user text.
        logger.info("chat.rejected trace_id=%s team_id=%s outcome=blocked_topic", trace_id, team_id)
        await tracer.emit_trace(
            trace_id=trace_id,
            session_id=session_id,
            team_id=team_id,
            status_code=400,
            outcome="blocked_topic",
            requested_model=req_model_for_trace,
            policy_name=resolved_policy_name,
            prompt_name=resolved_prompt_name,
            prompt_version=resolved_prompt_version,
            is_stream=raw_stream,
            latency_ms=int((time.monotonic() - req_start) * 1000),
            error_code="content_policy_violation",
            raw_prompt=raw_prompt_text,
        )
        return _with_headers(
            openai_error(
                status_code=400,
                message="Request violates team content policy (blocked topic).",
                error_type="invalid_request_error",
                code="content_policy_violation",
            ),
            _tomato_headers(trace_id),
        )

    # Redact PII/secrets across EVERY message (including tool results & tool call args)
    # BEFORE anything leaves the gateway (providers, cache, embeddings, logs, traces).
    _t_red = time.perf_counter()
    redacted_messages, input_redacted_counts = redact_messages(payload.get("messages"))
    phase_ms["redact"] = (time.perf_counter() - _t_red) * 1000.0
    if input_redacted_counts:
        payload = {**payload, "messages": redacted_messages}
        raw_prompt_text = extract_prompt_text(payload.get("messages"))

    # Enforce global daily eval cap on EVERY gateway request from an eval team.
    if team.is_eval:
        daily_cap = Decimal(str(settings.eval_daily_budget_cap_inr))
        if await _is_eval_daily_cap_exceeded(request.app.state.db_pool, daily_cap):
            logger.info("chat.rejected trace_id=%s team_id=%s outcome=eval_daily_cap_exceeded", trace_id, team_id)
            await tracer.emit_trace(
                trace_id=trace_id,
                session_id=session_id,
                team_id=team_id,
                status_code=429,
                outcome="eval_daily_cap_exceeded",
                requested_model=req_model_for_trace,
                policy_name=resolved_policy_name,
                prompt_name=resolved_prompt_name,
                prompt_version=resolved_prompt_version,
                is_stream=raw_stream,
                latency_ms=int((time.monotonic() - req_start) * 1000),
                error_code="eval_daily_cap_exceeded",
                raw_prompt=raw_prompt_text,
                extra_redacted_counts=input_redacted_counts or None,
            )
            hdrs = _tomato_headers(trace_id)
            hdrs["X-Should-Retry"] = "false"
            return _with_headers(
                openai_error(
                    status_code=429,
                    message="Global daily eval budget cap exceeded.",
                    error_type="insufficient_quota",
                    code="eval_daily_cap_exceeded",
                ),
                hdrs,
            )

    # Zero-budget fast-path before cache / policy / upstream / circuit breakers.
    if team.token_budget is not None and (team.tokens_used + team.tokens_reserved) >= team.token_budget:
        logger.info("chat.rejected trace_id=%s team_id=%s outcome=token_budget_exceeded", trace_id, team_id)
        await tracer.emit_trace(
            trace_id=trace_id,
            session_id=session_id,
            team_id=team_id,
            status_code=429,
            outcome="token_budget_exceeded",
            requested_model=req_model_for_trace,
            policy_name=resolved_policy_name,
            prompt_name=resolved_prompt_name,
            prompt_version=resolved_prompt_version,
            is_stream=raw_stream,
            latency_ms=int((time.monotonic() - req_start) * 1000),
            error_code="token_budget_exceeded",
            raw_prompt=raw_prompt_text,
            extra_redacted_counts=input_redacted_counts or None,
        )
        hdrs = _tomato_headers(trace_id)
        hdrs["X-Should-Retry"] = "false"
        return _with_headers(
            openai_error(
                status_code=429,
                message="Team token budget exceeded.",
                error_type="insufficient_quota",
                code="token_budget_exceeded",
            ),
            hdrs,
        )

    # Resolve routing policy directly from Postgres (no stale caching) and release immediately.
    is_stream = raw_stream
    needs_tools = bool(payload.get("tools")) or payload.get("tool_choice") is not None
    resp_fmt = payload.get("response_format")
    needs_json = isinstance(resp_fmt, dict) and resp_fmt.get("type") in ("json_object", "json_schema")

    policy_row = None
    if header_policy_raw is not None and header_policy_raw.strip():
        policy_name = normalize_policy_name(header_policy_raw) or header_policy_raw.strip()
        policy_row = await _lookup_policy(request, policy_name)
        if policy_row is None:
            return _with_headers(
                openai_error(
                    400,
                    f"Unknown routing policy '{_sanitize_for_log(policy_name)}'.",
                    error_type="invalid_request_error",
                    param="X-Tomato-Policy",
                ),
                _tomato_headers(trace_id),
            )
    elif team_policy:
        norm_team_policy = normalize_policy_name(team_policy) or team_policy
        policy_row = await _lookup_policy(request, norm_team_policy)

    if policy_row is not None:
        resolved_policy_name = str(policy_row["name"])
        strategy = str(policy_row["strategy"] or "manual")
        if strategy in ("cheapest", "fastest", "best_quality"):
            model_rows = await _load_strategy_models(request.app.state.db_pool)
            latency_stats = None
            if strategy == "fastest":
                pairs = [(r.provider, r.model_id) for r in model_rows]
                latency_stats = await request.app.state.latency_tracker.get_all(pairs)
            policy_candidates = rank_strategy_candidates(
                strategy=strategy,
                model_rows=model_rows,
                providers=request.app.state.providers,
                latency_stats=latency_stats,
                min_samples=settings.fastest_min_samples,
                is_stream=is_stream,
                needs_tools=needs_tools,
                needs_json=needs_json,
            )
            if not policy_candidates:
                await tracer.emit_trace(
                    trace_id=trace_id,
                    session_id=session_id,
                    team_id=team_id,
                    status_code=400,
                    outcome="no_capable_model",
                    requested_model=req_model_for_trace,
                    policy_name=resolved_policy_name,
                    prompt_name=resolved_prompt_name,
                    prompt_version=resolved_prompt_version,
                    is_stream=is_stream,
                    latency_ms=int((time.monotonic() - req_start) * 1000),
                    error_code="no_capable_model",
                    raw_prompt=raw_prompt_text,
                    extra_redacted_counts=input_redacted_counts or None,
                )
                return _with_headers(
                    openai_error(
                        400,
                        f"No enabled model matches capabilities required for policy '{resolved_policy_name}'.",
                        error_type="invalid_request_error",
                        code="no_capable_model",
                    ),
                    _tomato_headers(trace_id),
                )
        else:
            policy_candidates = build_candidates_from_policy(
                policy_row["candidates"],
                request.app.state.providers,
                settings.default_provider,
            )
    else:
        policy_candidates = default_chain(request.app.state.providers, settings.default_provider)

    requested_model = raw_model if raw_model else "auto"
    candidates = build_candidate_chain(
        requested_model=requested_model,
        policy_candidates=policy_candidates,
        providers=request.app.state.providers,
        allow_fallback=allow_fallback,
    )

    ab_experiment_id: int | None = None
    ab_experiment_name: str | None = None
    ab_variant: str | None = None
    if requested_model == "auto":
        try:
            async with request.app.state.db_pool.acquire() as conn:
                ab_row = await conn.fetchrow(
                    """
                    SELECT id, name, variant_a_provider, variant_a_model, weight_a,
                           variant_b_provider, variant_b_model, weight_b
                    FROM ab_experiments
                    WHERE active = true
                      AND (team_id = $1 OR team_id IS NULL)
                      AND (weight_a + weight_b) > 0
                    ORDER BY team_id NULLS LAST, id DESC
                    LIMIT 1
                    """,
                    team_id,
                )
        except Exception:
            ab_row = None
        if ab_row is not None:
            total_w = int(ab_row["weight_a"]) + int(ab_row["weight_b"])
            sticky_key = (
                (request.headers.get("x-tomato-user-id") or "").strip()
                or f"key:{team.key_id}"
            )
            bucket = (
                int(
                    hashlib.sha256(f"{ab_row['id']}:{sticky_key}".encode("utf-8")).hexdigest()[:8],
                    16,
                )
                % total_w
            )
            chosen_variant = "A" if bucket < int(ab_row["weight_a"]) else "B"
            chosen_prov_name = (
                ab_row["variant_a_provider"] if chosen_variant == "A" else ab_row["variant_b_provider"]
            )
            chosen_model = (
                ab_row["variant_a_model"] if chosen_variant == "A" else ab_row["variant_b_model"]
            )
            prov_obj = next((p for p in request.app.state.providers if p.name == chosen_prov_name), None)
            if prov_obj is not None and chosen_model in prov_obj.models:
                ab_experiment_id = int(ab_row["id"])
                ab_experiment_name = str(ab_row["name"])
                ab_variant = chosen_variant
                primary = Candidate(provider=prov_obj, model=chosen_model)
                if allow_fallback:
                    candidates = [primary] + [
                        c for c in candidates if not (c.provider.name == chosen_prov_name and c.model == chosen_model)
                    ]
                else:
                    candidates = [primary]
    if chaos_fail_providers and allow_fallback:
        if all(c.provider.name in chaos_fail_providers for c in candidates):
            existing_names = {c.provider.name for c in candidates}
            for prov in request.app.state.providers:
                if prov.name not in existing_names and prov.name not in chaos_fail_providers:
                    candidates.append(Candidate(provider=prov, model=prov.default_model))
    first_provider_name = candidates[0].provider.name

    passthrough_headers = filter_passthrough_headers(request.headers, settings.allow_mock_headers)

    # Bypass cache lookup and store when output guardrails, X-Tomato-Chaos, or PII redaction fired,
    # or for non-stream ineligible requests (temperature > 0, tools, tool_choice, n != 1).
    effective_cache_bypass = (
        cache_bypass
        or guardrail_active
        or bool(chaos_fail_providers)
        or bool(input_redacted_counts)
    )
    cache_eligible = is_cache_eligible(
        payload=payload,
        is_stream=is_stream,
        allow_mock_headers=settings.allow_mock_headers,
        passthrough_headers=passthrough_headers,
    )
    cache_status = "BYPASS" if (effective_cache_bypass or (not is_stream and not cache_eligible)) else "MISS"
    cache: ResponseCache = request.app.state.cache
    prompt_scope = (
        (resolved_prompt_name, resolved_prompt_version, rendered_prompt_text)
        if resolved_prompt_name is not None and resolved_prompt_version is not None and rendered_prompt_text is not None
        else None
    )
    scope_hash = compute_scope_hash(requested_model, candidates, payload, prompt_scope=prompt_scope)
    cache_key = compute_cache_key(team_id, scope_hash, payload.get("messages"))

    # Atomically reserve estimated INR and token budgets in ONE SQL UPDATE before cache/provider calls.
    # Released immediately on cache hits, errors, disconnects, or settled with actual usage.
    reserved_inr = Decimal("0")
    reserved_tokens = 0
    reservation_closed = True
    if team.budget_inr is not None or team.token_budget is not None:
        _t_res = time.perf_counter()
        est_inr, est_tokens = await _estimate_reservation(
            request.app.state.db_pool,
            request.app.state.usd_to_inr_rate,
            candidates,
            payload,
            raw_prompt_text,
        )
        reserved_inr = est_inr if team.budget_inr is not None else Decimal("0")
        reserved_tokens = est_tokens if team.token_budget is not None else 0
        admitted, reject_code = await _reserve_budgets(
            request.app.state.db_pool,
            team_id,
            reserved_inr,
            reserved_tokens,
        )
        phase_ms["reserve"] = (time.perf_counter() - _t_res) * 1000.0
        if not admitted:
            err_code = reject_code or "budget_exceeded"
            err_msg = (
                "Team token budget exceeded."
                if err_code == "token_budget_exceeded"
                else "Team budget exceeded."
            )
            logger.info("chat.rejected trace_id=%s team_id=%s outcome=%s", trace_id, team_id, err_code)
            await tracer.emit_trace(
                trace_id=trace_id,
                session_id=session_id,
                team_id=team_id,
                status_code=429,
                outcome=err_code,
                requested_model=requested_model,
                policy_name=resolved_policy_name,
                prompt_name=resolved_prompt_name,
                prompt_version=resolved_prompt_version,
                is_stream=is_stream,
                latency_ms=int((time.monotonic() - req_start) * 1000),
                error_code=err_code,
                raw_prompt=raw_prompt_text,
                extra_redacted_counts=input_redacted_counts or None,
            )
            hdrs = _tomato_headers(trace_id)
            hdrs["X-Should-Retry"] = "false"
            return _with_headers(
                openai_error(
                    status_code=429,
                    message=err_msg,
                    error_type="insufficient_quota",
                    code=err_code,
                ),
                hdrs,
            )
        reservation_closed = False

    async def _release_once() -> None:
        nonlocal reservation_closed
        if not reservation_closed:
            reservation_closed = True
            await _release_reservation(
                request.app.state.db_pool,
                team_id,
                reserved_inr,
                reserved_tokens,
            )

    async def _run_with_reservation():
        nonlocal reservation_closed

        # Cache check runs strictly AFTER RPM -> blocked_topics -> redact -> daily cap -> budget reservation.
        if settings.cache_enabled and not effective_cache_bypass and cache_eligible:
            _t_cache = time.perf_counter()
            hit = await cache.lookup(team_id, scope_hash, cache_key, payload.get("messages"))
            phase_ms["cache"] = (time.perf_counter() - _t_cache) * 1000.0
            if hit is not None:
                await _release_once()
                logger.info(
                    "chat.cache trace_id=%s team_id=%s provider=%s status=%s",
                    trace_id,
                    team_id,
                    hit.provider,
                    hit.status,
                )
                await tracer.emit_trace(
                    trace_id=trace_id,
                    session_id=session_id,
                    team_id=team_id,
                    status_code=200,
                    outcome="cache_hit_semantic" if hit.status == "HIT_SEMANTIC" else "cache_hit",
                    requested_model=requested_model,
                    policy_name=resolved_policy_name,
                    prompt_name=resolved_prompt_name,
                    prompt_version=resolved_prompt_version,
                    provider=hit.provider,
                    model_id=hit.model_id,
                    cache_status=hit.status,
                    fallback_used=False,
                    attempts="cache",
                    is_stream=False,
                    latency_ms=int((time.monotonic() - req_start) * 1000),
                    raw_prompt=raw_prompt_text,
                    raw_response=extract_response_text(hit.response_body),
                )
                hit_body = _attach_x_tomato(
                    hit.response_body,
                    resolved_model=hit.model_id,
                    provider_name=hit.provider,
                    fallback=False,
                    cache_status=hit.status,
                    trace_id=trace_id,
                    attempts=["cache"],
                )
                return _with_headers(
                    JSONResponse(status_code=200, content=hit_body),
                    {
                        **_tomato_headers(
                            trace_id,
                            hit.provider,
                            fallback=False,
                            attempts=["cache"],
                            cache_status=hit.status,
                            guardrail_status="OFF",
                        ),
                        **rl_headers,
                    },
                )

        deadline = time.monotonic() + settings.total_request_deadline_seconds
        attempts: list[str] = []
        attempted_statuses: list[int] = []
        skipped_only = True
        fallback_used = False
        last_provider_name = first_provider_name
        last_was_timeout = False
        attempt_num = 0
        queue_wait_ms = 0
        upstream_ms = 0
        concurrency: ModelConcurrencyLimiter = request.app.state.concurrency
        non_chaos_candidates = [c for c in candidates if c.provider.name not in chaos_fail_providers]
        cand_schedule: list[tuple[Candidate, bool]] = [(c, False) for c in candidates]
        did_cooldown_wait = False
        did_lrf_probe = False

        def _provider_concurrency_limit(prov) -> int:
            if prov.max_concurrency is not None:
                return int(prov.max_concurrency)
            if prov.name.lower().startswith("mock") or prov.kind.lower() == "mock":
                return 0  # unlimited for mock providers
            return settings.model_max_concurrency

        def _timing_headers(total_ms_val: int) -> dict[str, str]:
            oh = max(0, total_ms_val - upstream_ms - queue_wait_ms)
            phase_hdr = ",".join(f"{k}={phase_ms[k]:.2f}" for k in ("auth", "rl", "redact", "reserve", "cache", "post"))
            return {
                "X-Tomato-Queue-Wait-Ms": str(queue_wait_ms),
                "X-Tomato-Overhead-Ms": str(oh),
                "X-Tomato-Phase-Ms": phase_hdr,
            }

        idx_sched = 0
        while idx_sched < len(cand_schedule):
            candidate, force_probe = cand_schedule[idx_sched]
            idx_sched += 1
            provider = candidate.provider
            resolved_model = candidate.model
            adapter: ProviderAdapter = request.app.state.adapters[provider.name]

            if provider.name in chaos_fail_providers:
                # Per-request chaos hook: works on real providers, skips cache, never trips shared CB
                # unless CHAOS_AFFECTS_SHARED_CB=true.
                if settings.chaos_affects_shared_cb:
                    await cb.record_failure(provider.name, is_probe=False, model=resolved_model)
                attempts.append(f"{provider.name}:chaos_fail")
                attempted_statuses.append(503)
                fallback_used = True
                last_provider_name = provider.name
                _log_attempt(
                    trace_id,
                    team_id,
                    provider.name,
                    resolved_model,
                    attempt_num,
                    "chaos",
                    "chaos_fail",
                    0,
                    "mutated" if settings.chaos_affects_shared_cb else "untouched",
                )
                continue

            remaining = deadline - time.monotonic()
            if remaining <= 0.1:
                last_was_timeout = True
                attempts.append(f"{provider.name}:deadline")
                break

            if force_probe:
                decision = "probe"
            else:
                decision = await cb.allow_request(provider.name, model=resolved_model)
            if decision in ("cb_open", "cb_probe_busy", "cooldown"):
                attempts.append(f"{provider.name}:{decision}")
                fallback_used = True
                _log_attempt(
                    trace_id,
                    team_id,
                    provider.name,
                    resolved_model,
                    attempt_num,
                    "skip",
                    decision,
                    0,
                    decision,
                )
                if idx_sched == len(cand_schedule) and skipped_only and non_chaos_candidates:
                    rem_wait = min(settings.cooldown_wait_max_seconds, max(0.0, deadline - time.monotonic() - 0.5))
                    if not did_cooldown_wait and rem_wait > 0.05:
                        did_cooldown_wait = True
                        earliest = await cb.get_earliest_wait_seconds(
                            [(c.provider.name, c.model) for c in non_chaos_candidates]
                        )
                        if earliest is not None and 0.0 < earliest <= rem_wait:
                            wt0 = time.monotonic()
                            await asyncio.sleep(earliest + 0.05)
                            queue_wait_ms += max(0, int((time.monotonic() - wt0) * 1000))
                            cand_schedule.extend((c, False) for c in non_chaos_candidates)
                            continue
                    if not did_lrf_probe and (deadline - time.monotonic()) > 0.5:
                        did_lrf_probe = True
                        lrf = await cb.pick_least_recently_failed(
                            [(c.provider.name, c.model) for c in non_chaos_candidates]
                        )
                        if lrf is not None:
                            lrf_cand = next(
                                (c for c in non_chaos_candidates if c.provider.name == lrf[0] and c.model == lrf[1]),
                                non_chaos_candidates[0],
                            )
                            cand_schedule.append((lrf_cand, True))
                continue

            conc_wait = min(settings.model_queue_wait_seconds, max(0.0, deadline - time.monotonic() - 0.2))
            got_slot, waited_ms, used_sem = await concurrency.acquire_timed(
                provider.name,
                resolved_model,
                timeout_seconds=conc_wait,
                max_concurrent=_provider_concurrency_limit(provider),
            )
            queue_wait_ms += waited_ms
            if not got_slot:
                attempts.append(f"{provider.name}:concurrency_busy")
                fallback_used = True
                _log_attempt(
                    trace_id,
                    team_id,
                    provider.name,
                    resolved_model,
                    attempt_num,
                    "skip",
                    "concurrency_busy",
                    waited_ms,
                    decision,
                )
                continue

            skipped_only = False
            is_probe = decision == "probe"
            last_provider_name = provider.name
            max_retries = 0 if is_probe else max(0, settings.max_retries_per_provider)
            conc_held = used_sem

            def _release_conc_once() -> None:
                nonlocal conc_held
                if conc_held:
                    conc_held = False
                    concurrency.release(provider.name, resolved_model)

            stream_handed_off = False
            for retry_idx in range(max_retries + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0.1:
                    last_was_timeout = True
                    attempts.append(f"{provider.name}:deadline")
                    break

                attempt_num += 1
                attempt_timeout = min(settings.provider_request_timeout_seconds, remaining)
                t0 = time.monotonic()

                if not is_stream:
                    result = await adapter.chat_completion(
                        payload=payload,
                        resolved_model=resolved_model,
                        passthrough_headers=passthrough_headers,
                        request_timeout_seconds=attempt_timeout,
                    )
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    upstream_ms += latency_ms
                    status_kind = classify_status(result.status_code)

                    if status_kind == "ok":
                        _t_post = time.perf_counter()
                        cb_state = await cb.record_success(provider.name, is_probe=is_probe, model=resolved_model)
                        await request.app.state.latency_tracker.record(provider.name, resolved_model, latency_ms)
                        attempts.append(f"{provider.name}:{result.status_code}")
                        used_fallback = fallback_used or (provider.name != first_provider_name)
                        prompt_tokens = 0
                        billable_output_tokens = 0
                        cost_inr = Decimal("0")
                        response_body = result.body
                        guardrail_hdr = "OFF"
                        extra_redacted_counts: dict[str, int] | None = None
                        schema_repair_attempted = False
                        schema_repaired = False
                        reasoning_retries = 0
                        pending_cache_store: BackgroundTask | None = None
                        final_headers = dict(result.headers)
                        if isinstance(result.body, dict):
                            usage_dict = result.body.get("usage")
                            prompt_tokens, billable_output_tokens, cost_inr = await _record_usage_ledger(
                                request.app.state.db_pool,
                                request.app.state.usd_to_inr_rate,
                                trace_id,
                                team_id,
                                provider.name,
                                resolved_model,
                                usage_dict,
                                release_reserve_inr=reserved_inr if not reservation_closed else Decimal("0"),
                                release_reserve_tokens=reserved_tokens if not reservation_closed else 0,
                            )
                            reservation_closed = True
                            # If content is empty with finish_reason="length" due to reasoning starvation,
                            # retry ONCE: prefer ANOTHER MODEL OF THE SAME PROVIDER first, then another
                            # provider (also honoring chaos exclusions), and last resort reasoning_effort="none".
                            if _is_empty_reasoning_length(response_body) and not active_json_schema:
                                alt_cands = [
                                    c for c in non_chaos_candidates
                                    if (c.provider.name, c.model) != (provider.name, resolved_model)
                                ]
                                alt_cands.sort(key=lambda c: 0 if c.provider.name == provider.name else 1)
                                retry_plan: tuple[Candidate, dict[str, Any]] | None = None
                                if alt_cands:
                                    retry_plan = (alt_cands[0], payload)
                                elif "gemini" in provider.name.lower():
                                    retry_plan = (candidate, {**payload, "reasoning_effort": "none"})
                                if retry_plan is not None and (deadline - time.monotonic()) > 1.0:
                                    alt, alt_payload = retry_plan
                                    alt_adapter = request.app.state.adapters.get(alt.provider.name)
                                    if alt_adapter is not None:
                                        rt0 = time.monotonic()
                                        reasoning_retries += 1
                                        request.app.state.reasoning_retry_count = (
                                            getattr(request.app.state, "reasoning_retry_count", 0) + 1
                                        )
                                        alt_res = await alt_adapter.chat_completion(
                                            payload=alt_payload,
                                            resolved_model=alt.model,
                                            passthrough_headers=passthrough_headers,
                                            request_timeout_seconds=min(
                                                settings.provider_request_timeout_seconds,
                                                max(0.5, deadline - time.monotonic()),
                                            ),
                                        )
                                        upstream_ms += int((time.monotonic() - rt0) * 1000)
                                        attempts.append(f"{alt.provider.name}:reasoning_retry:{alt_res.status_code}")
                                        if (
                                            classify_status(alt_res.status_code) == "ok"
                                            and isinstance(alt_res.body, dict)
                                            and not _is_empty_reasoning_length(alt_res.body)
                                        ):
                                            a_pt, a_bot, a_cost = await _record_usage_ledger(
                                                request.app.state.db_pool,
                                                request.app.state.usd_to_inr_rate,
                                                f"{trace_id}:reasoning_retry",
                                                team_id,
                                                alt.provider.name,
                                                alt.model,
                                                alt_res.body.get("usage"),
                                                release_reserve_inr=Decimal("0"),
                                                release_reserve_tokens=0,
                                            )
                                            prompt_tokens += a_pt
                                            billable_output_tokens += a_bot
                                            cost_inr += a_cost
                                            response_body = alt_res.body
                                            final_headers = dict(alt_res.headers)
                                            provider = alt.provider
                                            resolved_model = alt.model
                            if active_json_schema is not None:
                                is_valid_json, schema_err_summary, bad_content = validate_json_output(
                                    result.body, active_json_schema
                                )
                                if not is_valid_json:
                                    schema_repair_attempted = True
                                    repair_payload = build_repair_payload(
                                        payload,
                                        bad_content,
                                        schema_err_summary or "schema mismatch",
                                    )
                                    repair_timeout = min(
                                        settings.provider_request_timeout_seconds,
                                        max(0.5, deadline - time.monotonic()),
                                    )
                                    repair_t0 = time.monotonic()
                                    repair_result = await adapter.chat_completion(
                                        payload=repair_payload,
                                        resolved_model=resolved_model,
                                        passthrough_headers=passthrough_headers,
                                        request_timeout_seconds=repair_timeout,
                                    )
                                    repair_latency_ms = int((time.monotonic() - repair_t0) * 1000)
                                    attempts.append(f"{provider.name}:repair:{repair_result.status_code}")
                                    if isinstance(repair_result.body, dict):
                                        r_pt, r_bot, r_cost = await _record_usage_ledger(
                                            request.app.state.db_pool,
                                            request.app.state.usd_to_inr_rate,
                                            f"{trace_id}:repair",
                                            team_id,
                                            provider.name,
                                            resolved_model,
                                            repair_result.body.get("usage"),
                                            release_reserve_inr=Decimal("0"),
                                            release_reserve_tokens=0,
                                        )
                                        prompt_tokens += r_pt
                                        billable_output_tokens += r_bot
                                        cost_inr += r_cost
                                    repair_valid = False
                                    if classify_status(repair_result.status_code) == "ok" and isinstance(
                                        repair_result.body, dict
                                    ):
                                        repair_valid, _, _ = validate_json_output(
                                            repair_result.body, active_json_schema
                                        )
                                    if repair_valid:
                                        schema_repaired = True
                                        response_body = repair_result.body
                                        final_headers = dict(repair_result.headers)
                                        await request.app.state.latency_tracker.record(
                                            provider.name, resolved_model, repair_latency_ms
                                        )
                                    else:
                                        _log_attempt(
                                            trace_id,
                                            team_id,
                                            provider.name,
                                            resolved_model,
                                            attempt_num,
                                            422,
                                            "schema_validation_failed",
                                            repair_latency_ms,
                                            cb_state,
                                        )
                                        await tracer.emit_trace(
                                            trace_id=trace_id,
                                            session_id=session_id,
                                            team_id=team_id,
                                            status_code=422,
                                            outcome="schema_validation_failed",
                                            requested_model=requested_model,
                                            policy_name=resolved_policy_name,
                                            prompt_name=resolved_prompt_name,
                                            prompt_version=resolved_prompt_version,
                                            provider=provider.name,
                                            model_id=resolved_model,
                                            cache_status=cache_status,
                                            fallback_used=used_fallback,
                                            attempts=",".join(attempts),
                                            is_stream=False,
                                            latency_ms=int((time.monotonic() - req_start) * 1000),
                                            prompt_tokens=prompt_tokens,
                                            billable_output_tokens=billable_output_tokens,
                                            cost_inr=cost_inr,
                                            error_code="schema_validation_failed",
                                            schema_repair_attempted=True,
                                            schema_repaired=False,
                                            raw_prompt=raw_prompt_text,
                                            extra_redacted_counts=input_redacted_counts or None,
                                        )
                                        fail_hdrs = _tomato_headers(
                                            trace_id,
                                            provider.name,
                                            fallback=used_fallback,
                                            attempts=attempts,
                                            cache_status=cache_status,
                                            guardrail_status=guardrail_hdr,
                                        )
                                        fail_hdrs["X-Tomato-Schema-Repaired"] = "false"
                                        _release_conc_once()
                                        return _with_headers(
                                            openai_error(
                                                status_code=422,
                                                message="Assistant output failed JSON schema validation after repair retry.",
                                                error_type="invalid_request_error",
                                                code="schema_validation_failed",
                                            ),
                                            fail_hdrs,
                                        )
                            if guardrail_active:
                                verdict = await safe_check_non_stream(
                                    request.app.state.moderation,
                                    response_body,
                                    mode=guardrail_mode,
                                    blocked_output_topics=team.blocked_output_topics,
                                    redact_output_secrets=team.redact_output_secrets,
                                    fail_mode=request.app.state.output_guardrail_fail_mode,
                                    trace_id=trace_id,
                                    team_id=team_id,
                                )
                                guardrail_hdr = verdict.header_value
                                if verdict.action == "error_closed":
                                    _log_attempt(
                                        trace_id,
                                        team_id,
                                        provider.name,
                                        resolved_model,
                                        attempt_num,
                                        503,
                                        "moderation_error",
                                        latency_ms,
                                        cb_state,
                                    )
                                    await tracer.emit_trace(
                                        trace_id=trace_id,
                                        session_id=session_id,
                                        team_id=team_id,
                                        status_code=503,
                                        outcome="moderation_error",
                                        requested_model=requested_model,
                                        policy_name=resolved_policy_name,
                                        prompt_name=resolved_prompt_name,
                                        prompt_version=resolved_prompt_version,
                                        provider=provider.name,
                                        model_id=resolved_model,
                                        cache_status=cache_status,
                                        fallback_used=used_fallback,
                                        attempts=",".join(attempts),
                                        is_stream=False,
                                        latency_ms=int((time.monotonic() - req_start) * 1000),
                                        prompt_tokens=prompt_tokens,
                                        billable_output_tokens=billable_output_tokens,
                                        cost_inr=cost_inr,
                                        error_code="moderation_unavailable",
                                        schema_repair_attempted=schema_repair_attempted,
                                        schema_repaired=schema_repaired,
                                        raw_prompt=raw_prompt_text,
                                        extra_redacted_counts=input_redacted_counts or None,
                                    )
                                    _release_conc_once()
                                    return _with_headers(
                                        openai_error(
                                            status_code=503,
                                            message="Output moderation service unavailable.",
                                            error_type="server_error",
                                            code="moderation_unavailable",
                                        ),
                                        _tomato_headers(
                                            trace_id,
                                            provider.name,
                                            fallback=used_fallback,
                                            attempts=attempts,
                                            cache_status=cache_status,
                                            guardrail_status="BLOCKED",
                                        ),
                                    )
                                if verdict.action == "block":
                                    _log_attempt(
                                        trace_id,
                                        team_id,
                                        provider.name,
                                        resolved_model,
                                        attempt_num,
                                        422,
                                        "output_blocked",
                                        latency_ms,
                                        cb_state,
                                    )
                                    await tracer.emit_trace(
                                        trace_id=trace_id,
                                        session_id=session_id,
                                        team_id=team_id,
                                        status_code=422,
                                        outcome="output_blocked",
                                        requested_model=requested_model,
                                        policy_name=resolved_policy_name,
                                        prompt_name=resolved_prompt_name,
                                        prompt_version=resolved_prompt_version,
                                        provider=provider.name,
                                        model_id=resolved_model,
                                        cache_status=cache_status,
                                        fallback_used=used_fallback,
                                        attempts=",".join(attempts),
                                        is_stream=False,
                                        latency_ms=int((time.monotonic() - req_start) * 1000),
                                        prompt_tokens=prompt_tokens,
                                        billable_output_tokens=billable_output_tokens,
                                        cost_inr=cost_inr,
                                        error_code="output_policy_violation",
                                        schema_repair_attempted=schema_repair_attempted,
                                        schema_repaired=schema_repaired,
                                        raw_prompt=raw_prompt_text,
                                        raw_response="[BLOCKED_BY_OUTPUT_GUARDRAIL]",
                                        extra_redacted_counts=merge_redaction_counts(
                                            input_redacted_counts,
                                            verdict.redacted_counts or {},
                                        )
                                        or None,
                                    )
                                    _release_conc_once()
                                    return _with_headers(
                                        openai_error(
                                            status_code=422,
                                            message="Response blocked by team output policy.",
                                            error_type="invalid_request_error",
                                            code="output_policy_violation",
                                        ),
                                        _tomato_headers(
                                            trace_id,
                                            provider.name,
                                            fallback=used_fallback,
                                            attempts=attempts,
                                            cache_status=cache_status,
                                            guardrail_status="BLOCKED",
                                        ),
                                    )
                                if verdict.action == "redact" and verdict.redacted_body is not None:
                                    response_body = verdict.redacted_body
                                    extra_redacted_counts = verdict.redacted_counts
                            elif (
                                settings.cache_enabled
                                and not effective_cache_bypass
                                and cache_eligible
                                and not schema_repair_attempted
                                and is_cacheable_response(response_body)
                            ):
                                pending_cache_store = BackgroundTask(
                                    cache.store,
                                    team_id=team_id,
                                    scope_hash=scope_hash,
                                    cache_key=cache_key,
                                    messages=payload.get("messages"),
                                    response_body=response_body,
                                    provider=provider.name,
                                    model_id=resolved_model,
                                    prompt_tokens=prompt_tokens,
                                    billable_output_tokens=billable_output_tokens,
                                )
                        _log_attempt(
                            trace_id,
                            team_id,
                            provider.name,
                            resolved_model,
                            attempt_num,
                            result.status_code,
                            "ok",
                            latency_ms,
                            cb_state,
                        )
                        total_ms = int((time.monotonic() - req_start) * 1000)
                        overhead_ms = max(0, total_ms - upstream_ms - queue_wait_ms)
                        await _release_once()
                        await tracer.emit_trace(
                            trace_id=trace_id,
                            session_id=session_id,
                            team_id=team_id,
                            status_code=result.status_code,
                            outcome="ok",
                            requested_model=requested_model,
                            policy_name=resolved_policy_name,
                            prompt_name=resolved_prompt_name,
                            prompt_version=resolved_prompt_version,
                            provider=provider.name,
                            model_id=resolved_model,
                            cache_status=cache_status,
                            fallback_used=used_fallback,
                            attempts=",".join(attempts),
                            is_stream=False,
                            latency_ms=total_ms,
                            queue_wait_ms=queue_wait_ms,
                            overhead_ms=overhead_ms,
                            prompt_tokens=prompt_tokens,
                            billable_output_tokens=billable_output_tokens,
                            cost_inr=cost_inr,
                            schema_repair_attempted=schema_repair_attempted,
                            schema_repaired=schema_repaired,
                            ab_experiment_id=ab_experiment_id,
                            ab_variant=ab_variant,
                            raw_prompt=raw_prompt_text,
                            raw_response=extract_response_text(response_body),
                            extra_redacted_counts=merge_redaction_counts(
                                input_redacted_counts,
                                extra_redacted_counts or {},
                            )
                            or None,
                        )
                        try:
                            async with request.app.state.db_pool.acquire() as conn:
                                shadow_cfg = await conn.fetchrow(
                                    """
                                    SELECT candidate_provider, candidate_model, sample_rate
                                    FROM shadow_configs
                                    WHERE active = true AND (team_id = $1 OR team_id IS NULL)
                                    ORDER BY team_id NULLS LAST, id DESC
                                    LIMIT 1
                                    """,
                                    team_id,
                                )
                        except Exception:
                            shadow_cfg = None
                        if shadow_cfg is not None:
                            s_prov = str(shadow_cfg["candidate_provider"])
                            s_mod = str(shadow_cfg["candidate_model"])
                            s_rate = float(shadow_cfg["sample_rate"])
                            s_adapter = request.app.state.adapters.get(s_prov)
                            if (
                                s_adapter is not None
                                and s_prov not in chaos_fail_providers
                                and random.random() < s_rate
                            ):
                                task = asyncio.create_task(
                                    _run_shadow_call(
                                        db_pool=request.app.state.db_pool,
                                        usd_to_inr_rate=request.app.state.usd_to_inr_rate,
                                        adapter=s_adapter,
                                        shadow_provider=s_prov,
                                        shadow_model=s_mod,
                                        payload=payload,
                                        trace_id=trace_id,
                                        team_id=team_id,
                                        primary_provider=provider.name,
                                        primary_model=resolved_model,
                                        primary_latency_ms=int((time.monotonic() - req_start) * 1000),
                                        primary_cost_inr=cost_inr,
                                        primary_text=extract_response_text(response_body),
                                    )
                                )
                                _SHADOW_TASKS.add(task)
                                task.add_done_callback(_SHADOW_TASKS.discard)

                        phase_ms["post"] = max(0.0, (time.perf_counter() - _t_post) * 1000.0)
                        resp_headers = {
                            **_tomato_headers(
                                trace_id,
                                provider.name,
                                fallback=used_fallback,
                                attempts=attempts,
                                cache_status=cache_status,
                                guardrail_status=guardrail_hdr,
                                ab_experiment_name=ab_experiment_name,
                                ab_variant=ab_variant,
                            ),
                            **_timing_headers(total_ms),
                            **final_headers,
                        }
                        if schema_repaired:
                            resp_headers["X-Tomato-Schema-Repaired"] = "true"
                        if reasoning_retries > 0:
                            resp_headers["X-Tomato-Reasoning-Retries"] = str(reasoning_retries)
                        _release_conc_once()
                        if isinstance(response_body, dict):
                            response_body = _attach_x_tomato(
                                response_body,
                                resolved_model=resolved_model,
                                provider_name=provider.name,
                                fallback=used_fallback,
                                cache_status=cache_status,
                                trace_id=trace_id,
                                attempts=attempts,
                            )
                        return _with_headers(
                            JSONResponse(
                                status_code=result.status_code,
                                content=response_body,
                                background=pending_cache_store,
                            ),
                            resp_headers,
                        )

                    if status_kind == "client_error":
                        # Non-retryable client error: never retry, never fall back, never trip CB.
                        if is_probe:
                            await cb.release_probe(provider.name, model=resolved_model)
                        _release_conc_once()
                        await _release_once()
                        cb_state = await cb.get_state(provider.name, model=resolved_model)
                        attempts.append(f"{provider.name}:{result.status_code}")
                        _log_attempt(
                            trace_id,
                            team_id,
                            provider.name,
                            resolved_model,
                            attempt_num,
                            result.status_code,
                            "client_error",
                            latency_ms,
                            cb_state,
                        )
                        await tracer.emit_trace(
                            trace_id=trace_id,
                            session_id=session_id,
                            team_id=team_id,
                            status_code=result.status_code,
                            outcome="client_error",
                            requested_model=requested_model,
                            policy_name=resolved_policy_name,
                            prompt_name=resolved_prompt_name,
                            prompt_version=resolved_prompt_version,
                            provider=provider.name,
                            model_id=resolved_model,
                            cache_status=cache_status,
                            fallback_used=False,
                            attempts=",".join(attempts),
                            is_stream=False,
                            latency_ms=int((time.monotonic() - req_start) * 1000),
                            error_code=result.error_code,
                            raw_prompt=raw_prompt_text,
                            extra_redacted_counts=input_redacted_counts or None,
                        )
                        resp_headers = _tomato_headers(trace_id, provider.name, fallback=False, attempts=attempts)
                        return _with_headers(
                            openai_error(
                                status_code=result.status_code,
                                message=result.error_message or "Request rejected by upstream provider.",
                                error_type=result.error_type or "invalid_request_error",
                                param=result.error_param,
                                code=result.error_code,
                            ),
                            resp_headers,
                        )

                    if status_kind == "rate_limit":
                        cooldown_s = await cb.record_rate_limit(
                            provider.name,
                            result.retry_after,
                            is_probe=is_probe,
                            model=resolved_model,
                        )
                        cb_state = await cb.get_state(provider.name, model=resolved_model)
                        attempts.append(f"{provider.name}:429")
                        attempted_statuses.append(429)
                        last_was_timeout = False
                        fallback_used = True
                        _log_attempt(
                            trace_id,
                            team_id,
                            provider.name,
                            resolved_model,
                            attempt_num,
                            429,
                            f"cooldown_{cooldown_s}s",
                            latency_ms,
                            cb_state,
                        )
                        break  # 0 retries on 429; immediately fall back.

                    # Transient failure
                    cb_state, _ = await cb.record_failure(provider.name, is_probe=is_probe, model=resolved_model)
                    is_timeout = result.error_code == "upstream_timeout" or result.status_code == 504
                    last_was_timeout = is_timeout
                    outcome = "timeout" if is_timeout else str(result.status_code)
                    attempts.append(f"{provider.name}:{outcome}")
                    attempted_statuses.append(result.status_code)
                    _log_attempt(
                        trace_id,
                        team_id,
                        provider.name,
                        resolved_model,
                        attempt_num,
                        result.status_code,
                        outcome,
                        latency_ms,
                        cb_state,
                    )
                    if not is_probe and retry_idx < max_retries:
                        backoff = compute_backoff_seconds(settings.retry_base_backoff_ms, retry_idx)
                        if (deadline - time.monotonic()) >= backoff + 0.25:
                            await asyncio.sleep(backoff)
                            continue
                    fallback_used = True
                    break

                # --- Streaming path: peek first SSE chunk before committing ---
                usage_sink: dict[str, Any] = {}
                error_result, sse_iter, close_upstream = await adapter.open_stream(
                    payload=payload,
                    resolved_model=resolved_model,
                    passthrough_headers=passthrough_headers,
                    request_timeout_seconds=attempt_timeout,
                    stream_read_timeout_seconds=settings.provider_stream_read_timeout_seconds,
                    usage_sink=usage_sink,
                )
                if error_result is not None or sse_iter is None or close_upstream is None:
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    status_code = error_result.status_code if error_result else 502
                    status_kind = classify_status(status_code)

                    if status_kind == "client_error":
                        if is_probe:
                            await cb.release_probe(provider.name, model=resolved_model)
                        _release_conc_once()
                        await _release_once()
                        cb_state = await cb.get_state(provider.name, model=resolved_model)
                        attempts.append(f"{provider.name}:{status_code}")
                        _log_attempt(
                            trace_id,
                            team_id,
                            provider.name,
                            resolved_model,
                            attempt_num,
                            status_code,
                            "client_error",
                            latency_ms,
                            cb_state,
                        )
                        await tracer.emit_trace(
                            trace_id=trace_id,
                            session_id=session_id,
                            team_id=team_id,
                            status_code=status_code,
                            outcome="client_error",
                            requested_model=requested_model,
                            policy_name=resolved_policy_name,
                            prompt_name=resolved_prompt_name,
                            prompt_version=resolved_prompt_version,
                            provider=provider.name,
                            model_id=resolved_model,
                            cache_status=cache_status,
                            fallback_used=False,
                            attempts=",".join(attempts),
                            is_stream=True,
                            latency_ms=int((time.monotonic() - req_start) * 1000),
                            error_code=error_result.error_code if error_result else None,
                            raw_prompt=raw_prompt_text,
                            extra_redacted_counts=input_redacted_counts or None,
                        )
                        resp_headers = _tomato_headers(trace_id, provider.name, fallback=False, attempts=attempts)
                        return _with_headers(
                            openai_error(
                                status_code=status_code,
                                message=(error_result.error_message if error_result else None) or "Request rejected.",
                                error_type=(error_result.error_type if error_result else None) or "invalid_request_error",
                                param=error_result.error_param if error_result else None,
                                code=error_result.error_code if error_result else None,
                            ),
                            resp_headers,
                        )

                    if status_kind == "rate_limit":
                        cooldown_s = await cb.record_rate_limit(
                            provider.name,
                            error_result.retry_after if error_result else None,
                            is_probe=is_probe,
                            model=resolved_model,
                        )
                        cb_state = await cb.get_state(provider.name, model=resolved_model)
                        attempts.append(f"{provider.name}:429")
                        attempted_statuses.append(429)
                        last_was_timeout = False
                        fallback_used = True
                        _log_attempt(
                            trace_id,
                            team_id,
                            provider.name,
                            resolved_model,
                            attempt_num,
                            429,
                            f"cooldown_{cooldown_s}s",
                            latency_ms,
                            cb_state,
                        )
                        break

                    cb_state, _ = await cb.record_failure(provider.name, is_probe=is_probe, model=resolved_model)
                    is_timeout = (error_result is not None and error_result.error_code == "upstream_timeout") or status_code == 504
                    last_was_timeout = is_timeout
                    outcome = "timeout" if is_timeout else str(status_code)
                    attempts.append(f"{provider.name}:{outcome}")
                    attempted_statuses.append(status_code)
                    _log_attempt(
                        trace_id,
                        team_id,
                        provider.name,
                        resolved_model,
                        attempt_num,
                        status_code,
                        outcome,
                        latency_ms,
                        cb_state,
                    )
                    if not is_probe and retry_idx < max_retries:
                        backoff = compute_backoff_seconds(settings.retry_base_backoff_ms, retry_idx)
                        if (deadline - time.monotonic()) >= backoff + 0.25:
                            await asyncio.sleep(backoff)
                            continue
                    fallback_used = True
                    break

                # Peek the first chunk under the remaining TTFB budget.
                peek_budget = max(0.1, min(settings.provider_request_timeout_seconds, deadline - time.monotonic()))
                try:
                    first_chunk = await asyncio.wait_for(sse_iter.__anext__(), timeout=peek_budget)
                except (asyncio.TimeoutError, StopAsyncIteration) as exc:
                    await close_upstream()
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    cb_state, _ = await cb.record_failure(provider.name, is_probe=is_probe, model=resolved_model)
                    is_timeout = isinstance(exc, asyncio.TimeoutError)
                    last_was_timeout = is_timeout
                    outcome = "timeout" if is_timeout else "drop_before_first"
                    attempts.append(f"{provider.name}:{outcome}")
                    attempted_statuses.append(504 if is_timeout else 502)
                    _log_attempt(
                        trace_id,
                        team_id,
                        provider.name,
                        resolved_model,
                        attempt_num,
                        504 if is_timeout else 502,
                        outcome,
                        latency_ms,
                        cb_state,
                    )
                    if not is_probe and retry_idx < max_retries:
                        backoff = compute_backoff_seconds(settings.retry_base_backoff_ms, retry_idx)
                        if (deadline - time.monotonic()) >= backoff + 0.25:
                            await asyncio.sleep(backoff)
                            continue
                    fallback_used = True
                    break

                first_err_code = _extract_sse_error_code(first_chunk)
                if first_err_code in _STREAM_ERROR_CODES:
                    await close_upstream()
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    cb_state, _ = await cb.record_failure(provider.name, is_probe=is_probe, model=resolved_model)
                    last_was_timeout = False
                    attempts.append(f"{provider.name}:drop_before_first")
                    attempted_statuses.append(502)
                    _log_attempt(
                        trace_id,
                        team_id,
                        provider.name,
                        resolved_model,
                        attempt_num,
                        502,
                        "drop_before_first",
                        latency_ms,
                        cb_state,
                    )
                    if not is_probe and retry_idx < max_retries:
                        backoff = compute_backoff_seconds(settings.retry_base_backoff_ms, retry_idx)
                        if (deadline - time.monotonic()) >= backoff + 0.25:
                            await asyncio.sleep(backoff)
                            continue
                    fallback_used = True
                    break

                # Valid first chunk received — commit to this provider!
                latency_ms = int((time.monotonic() - t0) * 1000)
                upstream_ms += latency_ms
                cb_state = await cb.record_success(provider.name, is_probe=is_probe, model=resolved_model)
                await request.app.state.latency_tracker.record(provider.name, resolved_model, latency_ms)
                attempts.append(f"{provider.name}:200")
                used_fallback = fallback_used or (provider.name != first_provider_name)
                _log_attempt(
                    trace_id,
                    team_id,
                    provider.name,
                    resolved_model,
                    attempt_num,
                    200,
                    "stream_commit",
                    latency_ms,
                    cb_state,
                )

                stream_state: dict[str, Any] = {
                    "outcome": "stream_ok",
                    "error_code": None,
                    "preview_parts": [],
                    "preview_len": 0,
                    "blocked": False,
                    "content_tail": "",
                    "tool_tail": "",
                }
                stream_tail_size = (
                    rolling_window_tail_size(team.blocked_output_topics) if guardrail_active else 0
                )
                _output_block_sse = (
                    b'data: {"error":{"message":"Response blocked by team output policy.",'
                    b'"type":"invalid_request_error","param":null,"code":"output_policy_violation"}}\n\n'
                )

                async def _check_stream_guardrail(chunk_bytes: bytes) -> bool:
                    if not guardrail_active:
                        return False
                    delta_c = _extract_sse_delta_text(chunk_bytes)
                    delta_t = _extract_sse_delta_tool_args(chunk_bytes)
                    if not delta_c and not delta_t:
                        return False
                    try:
                        if delta_c:
                            win_c = stream_state["content_tail"] + delta_c
                            if await request.app.state.moderation.check_stream_window(
                                win_c,
                                blocked_output_topics=team.blocked_output_topics,
                                redact_output_secrets=team.redact_output_secrets,
                            ):
                                return True
                            stream_state["content_tail"] = win_c[-stream_tail_size:]
                        if delta_t:
                            win_t = stream_state["tool_tail"] + delta_t
                            if await request.app.state.moderation.check_stream_window(
                                win_t,
                                blocked_output_topics=team.blocked_output_topics,
                                redact_output_secrets=team.redact_output_secrets,
                            ):
                                return True
                            stream_state["tool_tail"] = win_t[-stream_tail_size:]
                    except Exception as exc:
                        logger.warning(
                            "moderation.stream_error trace_id=%s team_id=%s fail_mode=%s error_type=%s",
                            trace_id,
                            team_id,
                            request.app.state.output_guardrail_fail_mode,
                            exc.__class__.__name__,
                        )
                        if request.app.state.output_guardrail_fail_mode == "closed":
                            return True
                    return False

                def _append_stream_preview(chunk_bytes: bytes) -> None:
                    if not settings.traces_enabled or not settings.traces_include_previews:
                        return
                    if stream_state["preview_len"] >= _STREAM_PREVIEW_BUFFER_MAX:
                        return
                    delta = _extract_sse_delta_text(chunk_bytes)
                    if not delta:
                        return
                    remaining_buf = _STREAM_PREVIEW_BUFFER_MAX - stream_state["preview_len"]
                    piece = delta[:remaining_buf]
                    stream_state["preview_parts"].append(piece)
                    stream_state["preview_len"] += len(piece)

                recorded_usage = False
                stream_reserve_inr = reserved_inr if not reservation_closed else Decimal("0")
                stream_reserve_tokens = reserved_tokens if not reservation_closed else 0
                reservation_closed = True

                async def settle_stream_once(
                    sink=usage_sink,
                    prov_name: str = provider.name,
                    mod_id: str = resolved_model,
                    used_fb: bool = used_fallback,
                    attempts_str: str = ",".join(attempts),
                    c_status: str = cache_status,
                    reserve_amt: Decimal = stream_reserve_inr,
                    reserve_toks: int = stream_reserve_tokens,
                ) -> None:
                    nonlocal recorded_usage
                    if recorded_usage:
                        return
                    recorded_usage = True
                    p_tok, o_tok, c_inr = await _record_usage_ledger(
                        request.app.state.db_pool,
                        request.app.state.usd_to_inr_rate,
                        trace_id,
                        team_id,
                        prov_name,
                        mod_id,
                        sink.get("usage"),
                        release_reserve_inr=reserve_amt,
                        release_reserve_tokens=reserve_toks,
                    )
                    stream_preview = (
                        "[BLOCKED_BY_OUTPUT_GUARDRAIL]"
                        if stream_state["blocked"]
                        else "".join(stream_state["preview_parts"])
                        if stream_state["preview_parts"]
                        else None
                    )
                    total_ms_s = int((time.monotonic() - req_start) * 1000)
                    overhead_ms_s = max(0, total_ms_s - upstream_ms - queue_wait_ms)
                    await tracer.emit_trace(
                        trace_id=trace_id,
                        session_id=session_id,
                        team_id=team_id,
                        status_code=200,
                        outcome=stream_state["outcome"],
                        requested_model=requested_model,
                        policy_name=resolved_policy_name,
                        prompt_name=resolved_prompt_name,
                        prompt_version=resolved_prompt_version,
                        provider=prov_name,
                        model_id=mod_id,
                        cache_status=c_status,
                        fallback_used=used_fb,
                        attempts=attempts_str,
                        is_stream=True,
                        latency_ms=total_ms_s,
                        queue_wait_ms=queue_wait_ms,
                        overhead_ms=overhead_ms_s,
                        prompt_tokens=p_tok,
                        billable_output_tokens=o_tok,
                        cost_inr=c_inr,
                        error_code=stream_state["error_code"],
                        ab_experiment_id=ab_experiment_id,
                        ab_variant=ab_variant,
                        raw_prompt=raw_prompt_text,
                        raw_response=stream_preview,
                        extra_redacted_counts=input_redacted_counts or None,
                    )

                async def stream_with_disconnect_guard(
                    initial_chunk: bytes = first_chunk,
                    iterator=sse_iter,
                    closer=close_upstream,
                    prov_name: str = provider.name,
                ):
                    try:
                        if await _check_stream_guardrail(initial_chunk):
                            stream_state["outcome"] = "output_blocked"
                            stream_state["error_code"] = "output_policy_violation"
                            stream_state["blocked"] = True
                            yield _output_block_sse
                            return
                        if initial_chunk.strip() == b"data: [DONE]":
                            await settle_stream_once()
                        _append_stream_preview(initial_chunk)
                        yield initial_chunk
                        async for chunk in iterator:
                            if await request.is_disconnected():
                                # Client-initiated disconnect is NOT a provider failure.
                                stream_state["outcome"] = "stream_disconnected"
                                logger.info(
                                    "chat.completions stream_disconnected trace_id=%s provider=%s",
                                    trace_id,
                                    prov_name,
                                )
                                break
                            err_code = _extract_sse_error_code(chunk)
                            if err_code in _STREAM_ERROR_CODES:
                                stream_state["outcome"] = "stream_interrupted"
                                stream_state["error_code"] = err_code
                                await cb.record_failure(prov_name, is_probe=False, model=resolved_model)
                                yield chunk
                                break
                            if await _check_stream_guardrail(chunk):
                                stream_state["outcome"] = "output_blocked"
                                stream_state["error_code"] = "output_policy_violation"
                                stream_state["blocked"] = True
                                yield _output_block_sse
                                break
                            if chunk.strip() == b"data: [DONE]":
                                # Settle real usage and release reservation BEFORE the response finishes.
                                await settle_stream_once()
                            _append_stream_preview(chunk)
                            yield chunk
                    except (asyncio.CancelledError, GeneratorExit):
                        stream_state["outcome"] = "stream_disconnected"
                        logger.info(
                            "chat.completions stream_cancelled trace_id=%s provider=%s",
                            trace_id,
                            prov_name,
                        )
                        raise
                    finally:
                        await closer()

                async def finalize_stream(closer=close_upstream, rel_conc=_release_conc_once) -> None:
                    try:
                        await closer()
                    finally:
                        rel_conc()
                        await settle_stream_once()

                stream_handed_off = True
                stream_headers = {
                    **_tomato_headers(
                        trace_id,
                        provider.name,
                        fallback=used_fallback,
                        attempts=attempts,
                        cache_status=cache_status,
                        guardrail_status="STREAM_ACTIVE" if guardrail_active else "OFF",
                        ab_experiment_name=ab_experiment_name,
                        ab_variant=ab_variant,
                    ),
                    **_timing_headers(int((time.monotonic() - req_start) * 1000)),
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                }
                return StreamingResponse(
                    stream_with_disconnect_guard(),
                    media_type="text/event-stream",
                    headers=stream_headers,
                    background=BackgroundTask(finalize_stream),
                )

            if not stream_handed_off:
                _release_conc_once()

        # All candidates failed or were skipped.
        # Upstream exhaustion NEVER returns 429 — 429 is reserved strictly for team RPM/budget limits.
        await _release_once()
        retry_after_s = 2
        if non_chaos_candidates:
            ew = await cb.get_earliest_wait_seconds([(c.provider.name, c.model) for c in non_chaos_candidates])
            if ew is not None and ew > 0:
                retry_after_s = max(1, min(30, int(ew) + 1))

        if skipped_only or (attempted_statuses and all(s == 429 for s in attempted_statuses)):
            final_status = 503
            final_type = "server_error"
            final_code = "providers_busy"
            final_msg = "All upstream providers are currently busy or cooling down."
        elif last_was_timeout:
            final_status = 504
            final_type = "server_error"
            final_code = "upstream_timeout"
            final_msg = "All upstream providers timed out before the request deadline."
        else:
            final_status = 502
            final_type = "server_error"
            final_code = "upstream_error"
            final_msg = "All upstream providers failed to complete the request."

        final_outcome = (
            "providers_busy"
            if final_code == "providers_busy"
            else "timeout"
            if last_was_timeout
            else "upstream_error"
        )
        total_fail_ms = int((time.monotonic() - req_start) * 1000)
        await tracer.emit_trace(
            trace_id=trace_id,
            session_id=session_id,
            team_id=team_id,
            status_code=final_status,
            outcome=final_outcome,
            requested_model=requested_model,
            policy_name=resolved_policy_name,
            prompt_name=resolved_prompt_name,
            prompt_version=resolved_prompt_version,
            provider=last_provider_name,
            cache_status=cache_status,
            fallback_used=fallback_used and len(candidates) > 1,
            attempts=",".join(attempts),
            is_stream=is_stream,
            latency_ms=total_fail_ms,
            queue_wait_ms=queue_wait_ms,
            overhead_ms=max(0, total_fail_ms - upstream_ms - queue_wait_ms),
            error_code=final_code,
            raw_prompt=raw_prompt_text,
            extra_redacted_counts=input_redacted_counts or None,
        )

        resp_headers = {
            **_tomato_headers(
                trace_id,
                last_provider_name,
                fallback=fallback_used and len(candidates) > 1,
                attempts=attempts,
            ),
            **_timing_headers(total_fail_ms),
        }
        if final_status == 503:
            resp_headers["Retry-After"] = str(retry_after_s)
        return _with_headers(
            openai_error(
                status_code=final_status,
                message=final_msg,
                error_type=final_type,
                code=final_code,
            ),
            resp_headers,
        )

    try:
        resp = await _run_with_reservation()
        for rk, rv in rl_headers.items():
            if rk not in resp.headers:
                resp.headers[rk] = rv
        return resp
    finally:
        await _release_once()


@app.post("/v1/feedback")
async def submit_feedback(request: Request) -> JSONResponse:
    trace_id = str(uuid.uuid4())
    team, auth_err = await _authenticate(request)
    if auth_err is not None or team is None:
        return _with_headers(
            auth_err or openai_error(401, "Invalid API key.", error_type="authentication_error", code="invalid_api_key"),
            _tomato_headers(trace_id),
        )

    try:
        body = await request.json()
    except ValueError:
        return openai_error(400, "Invalid JSON body.", error_type="invalid_request_error", code="invalid_json")
    if not isinstance(body, dict):
        return openai_error(400, "Body must be a JSON object.", error_type="invalid_request_error", code="invalid_body")

    target_trace_id = body.get("trace_id")
    if not isinstance(target_trace_id, str) or not target_trace_id.strip():
        return openai_error(400, "'trace_id' is required.", error_type="invalid_request_error", param="trace_id")
    target_trace_id = target_trace_id.strip()

    score = body.get("score")
    if isinstance(score, bool) or not isinstance(score, int) or score < -1 or score > 5:
        return openai_error(400, "'score' must be an integer between -1 and 5.", error_type="invalid_request_error", param="score")

    comment_raw = body.get("comment")
    comment_redacted: str | None = None
    if comment_raw is not None:
        if not isinstance(comment_raw, str):
            return openai_error(400, "'comment' must be a string.", error_type="invalid_request_error", param="comment")
        comment_redacted, _ = redact_text(comment_raw[:500])

    trace_row = None
    async with request.app.state.db_pool.acquire() as conn:
        for _ in range(5):
            trace_row = await conn.fetchrow(
                """
                SELECT ab_experiment_id, ab_variant
                FROM request_traces
                WHERE trace_id = $1 AND team_id = $2
                """,
                target_trace_id,
                team.team_id,
            )
            if trace_row is not None:
                break
            await asyncio.sleep(0.1)

        if trace_row is None:
            return openai_error(404, "Trace not found for this team.", error_type="invalid_request_error", code="trace_not_found")
        if trace_row["ab_experiment_id"] is None or trace_row["ab_variant"] not in ("A", "B"):
            return openai_error(400, "Trace is not associated with an A/B experiment.", error_type="invalid_request_error", code="not_ab_trace")

        await conn.execute(
            """
            INSERT INTO ab_feedback (trace_id, team_id, experiment_id, variant, score, comment)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (trace_id) DO UPDATE SET
                score = EXCLUDED.score,
                comment = EXCLUDED.comment
            """,
            target_trace_id,
            team.team_id,
            int(trace_row["ab_experiment_id"]),
            trace_row["ab_variant"],
            score,
            comment_redacted,
        )

    return JSONResponse(
        content={
            "trace_id": target_trace_id,
            "experiment_id": int(trace_row["ab_experiment_id"]),
            "variant": trace_row["ab_variant"],
            "score": score,
        }
    )
