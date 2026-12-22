import asyncio
from contextlib import asynccontextmanager
import json
import logging
import re
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.adapters import OpenAICompatibleAdapter, ProviderAdapter
from app.config import get_settings
from app.db import create_pool
from app.errors import openai_error
from shared.keys import hash_api_key
from shared.providers import ProviderConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
# Prevent httpx/httpcore from ever logging headers or URLs at debug level.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("gateway")

_UNSAFE_LOG_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_ALLOWED_PASSTHROUGH_HEADERS = frozenset(
    {
        "x-mock-delay-ms",
        "x-mock-force-tool",
        "x-mock-quirk",
        "x-mock-inspect",
    }
)


def _sanitize_for_log(value: str, max_len: int = 64) -> str:
    return _UNSAFE_LOG_CHARS.sub("", value)[:max_len]


def _tomato_headers(trace_id: str, provider_name: str | None = None) -> dict[str, str]:
    headers = {"X-Tomato-Trace-Id": trace_id}
    if provider_name is not None:
        headers["X-Tomato-Provider"] = provider_name
        headers["X-Tomato-Cache"] = "MISS"
        headers["X-Tomato-Fallback"] = "false"
    return headers


def _with_headers(resp: JSONResponse, headers: dict[str, str]) -> JSONResponse:
    for key, value in headers.items():
        resp.headers[key] = value
    return resp


def _resolve_provider_and_model(
    requested_model: str,
    providers: list[ProviderConfig],
    default_provider_name: str,
) -> tuple[ProviderConfig, str]:
    """Select provider by exact model-owner match (or provider name), else default.

    No fallback/policy logic in Stage 2A.
    """
    by_name = {p.name: p for p in providers}
    if requested_model in by_name:
        provider = by_name[requested_model]
        return provider, provider.default_model

    for provider in providers:
        if requested_model in provider.models:
            return provider, requested_model

    default_provider = by_name[default_provider_name]
    return default_provider, default_provider.default_model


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
    app.state.providers = providers
    app.state.db_pool = await create_pool(settings.database_url)

    # One shared adapter (and underlying httpx.AsyncClient) per configured provider.
    app.state.adapters = {
        p.name: OpenAICompatibleAdapter(p, timeout_seconds=settings.upstream_timeout_seconds)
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
        for adapter in app.state.adapters.values():
            await adapter.close()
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


async def _authenticate(request: Request) -> tuple[int | None, JSONResponse | None]:
    """Validate Authorization Bearer token against Postgres.

    Releases the DB connection immediately so no transaction is held during upstream calls.
    Never caches misses (or hits), so newly created keys work immediately.
    """
    raw_token = _extract_bearer_token(request.headers.get("authorization"))
    if not raw_token:
        return None, openai_error(
            status_code=401,
            message="Missing or invalid Authorization header.",
            error_type="authentication_error",
            code="invalid_api_key",
        )

    key_hash = hash_api_key(raw_token)
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT team_id
            FROM api_keys
            WHERE key_hash = $1 AND revoked_at IS NULL
            """,
            key_hash,
        )

    if row is None:
        return None, openai_error(
            status_code=401,
            message="Invalid API key.",
            error_type="authentication_error",
            code="invalid_api_key",
        )
    return int(row["team_id"]), None


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    async with request.app.state.db_pool.acquire() as conn:
        await conn.fetchval("SELECT 1")
    return {"status": "ok", "service": "gateway"}


@app.get("/v1/models")
async def list_models(request: Request):
    _team_id, auth_error = await _authenticate(request)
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
    team_id, auth_error = await _authenticate(request)
    if auth_error is not None:
        return _with_headers(auth_error, _tomato_headers(trace_id))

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
            openai_error(
                400,
                "'model' must be a string.",
                error_type="invalid_request_error",
                param="model",
            ),
            _tomato_headers(trace_id),
        )

    raw_stream = payload.get("stream", False)
    if not isinstance(raw_stream, bool):
        return _with_headers(
            openai_error(
                400,
                "'stream' must be a boolean.",
                error_type="invalid_request_error",
                param="stream",
            ),
            _tomato_headers(trace_id),
        )

    requested_model = raw_model if raw_model else "auto"
    is_stream = raw_stream
    provider, resolved_model = _resolve_provider_and_model(
        requested_model,
        request.app.state.providers,
        request.app.state.settings.default_provider,
    )
    adapter: ProviderAdapter = request.app.state.adapters[provider.name]
    response_headers = _tomato_headers(trace_id, provider.name)

    passthrough_headers = (
        {
            k: v
            for k, v in request.headers.items()
            if k.lower() in _ALLOWED_PASSTHROUGH_HEADERS
        }
        if request.app.state.settings.allow_mock_headers
        else {}
    )

    # Never log API keys, provider keys, or message contents.
    logger.info(
        "chat.completions trace_id=%s team_id=%s provider=%s model=%s stream=%s",
        trace_id,
        team_id,
        provider.name,
        _sanitize_for_log(resolved_model),
        is_stream,
    )

    if not is_stream:
        result = await adapter.chat_completion(
            payload=payload,
            resolved_model=resolved_model,
            passthrough_headers=passthrough_headers,
        )
        if result.error_type is not None:
            return _with_headers(
                openai_error(
                    status_code=result.status_code,
                    message=result.error_message or "Upstream error.",
                    error_type=result.error_type,
                    param=result.error_param,
                    code=result.error_code,
                ),
                response_headers,
            )
        merged_headers = {**response_headers, **result.headers}
        return _with_headers(
            JSONResponse(status_code=result.status_code, content=result.body),
            merged_headers,
        )

    error_result, sse_iter, close_upstream = await adapter.open_stream(
        payload=payload,
        resolved_model=resolved_model,
        passthrough_headers=passthrough_headers,
    )
    if error_result is not None or sse_iter is None or close_upstream is None:
        return _with_headers(
            openai_error(
                status_code=error_result.status_code if error_result else 502,
                message=(error_result.error_message if error_result else None) or "Upstream error.",
                error_type=(error_result.error_type if error_result else None) or "server_error",
                param=error_result.error_param if error_result else None,
                code=error_result.error_code if error_result else "upstream_error",
            ),
            response_headers,
        )

    async def stream_with_disconnect_guard():
        try:
            async for chunk in sse_iter:
                if await request.is_disconnected():
                    logger.info(
                        "chat.completions stream_disconnected trace_id=%s provider=%s",
                        trace_id,
                        provider.name,
                    )
                    break
                yield chunk
        except (asyncio.CancelledError, GeneratorExit):
            logger.info(
                "chat.completions stream_cancelled trace_id=%s provider=%s",
                trace_id,
                provider.name,
            )
            raise
        finally:
            await close_upstream()

    stream_headers = {
        **response_headers,
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        stream_with_disconnect_guard(),
        media_type="text/event-stream",
        headers=stream_headers,
        background=BackgroundTask(close_upstream),
    )
