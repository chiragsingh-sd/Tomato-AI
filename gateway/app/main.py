from contextlib import asynccontextmanager
import json
import logging
import re

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_settings
from app.db import create_pool
from app.errors import openai_error
from shared.keys import hash_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
# Prevent httpx/httpcore from ever logging headers or URLs at debug level.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("gateway")

_UNSAFE_LOG_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def _sanitize_for_log(value: str, max_len: int = 64) -> str:
    return _UNSAFE_LOG_CHARS.sub("", value)[:max_len]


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

    # One shared httpx.AsyncClient per configured provider.
    timeout = httpx.Timeout(settings.upstream_timeout_seconds, connect=10.0)
    app.state.provider_clients = {
        p.name: httpx.AsyncClient(base_url=p.url, timeout=timeout)
        for p in providers
    }
    logger.info("gateway started default_provider=%s providers=%s", settings.default_provider, provider_names)
    try:
        yield
    finally:
        for client in app.state.provider_clients.values():
            await client.aclose()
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
    logger.exception("unhandled gateway error")
    return openai_error(500, "Internal server error.", error_type="server_error", code="internal_error")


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

    model_ids = ["auto"] + [p.name for p in request.app.state.providers]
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
    team_id, auth_error = await _authenticate(request)
    if auth_error is not None:
        return auth_error

    try:
        payload = await request.json()
    except (json.JSONDecodeError, ValueError):
        return openai_error(400, "Request body must be valid JSON.", error_type="invalid_request_error")

    if not isinstance(payload, dict):
        return openai_error(400, "Request body must be a JSON object.", error_type="invalid_request_error")

    raw_model = payload.get("model")
    if raw_model is not None and not isinstance(raw_model, str):
        return openai_error(
            400,
            "'model' must be a string.",
            error_type="invalid_request_error",
            param="model",
        )
    model = raw_model if raw_model else "auto"
    is_stream = bool(payload.get("stream", False))
    provider_name = request.app.state.settings.default_provider
    client: httpx.AsyncClient = request.app.state.provider_clients[provider_name]

    # Never log API keys or message contents.
    logger.info(
        "chat.completions team_id=%s provider=%s model=%s stream=%s",
        team_id,
        provider_name,
        _sanitize_for_log(model),
        is_stream,
    )

    if not is_stream:
        try:
            upstream_resp = await client.post("/v1/chat/completions", json=payload)
        except httpx.HTTPError:
            logger.warning("upstream request failed provider=%s", provider_name)
            return openai_error(
                status_code=502,
                message=f"Upstream provider '{provider_name}' is unavailable.",
                error_type="server_error",
                code="upstream_error",
            )

        if upstream_resp.status_code >= 400:
            err_type = "invalid_request_error" if upstream_resp.status_code < 500 else "server_error"
            return openai_error(
                status_code=upstream_resp.status_code,
                message=f"Upstream provider '{provider_name}' returned status {upstream_resp.status_code}.",
                error_type=err_type,
                code="upstream_error",
            )
        try:
            body = upstream_resp.json()
        except ValueError:
            logger.warning("upstream returned invalid json provider=%s", provider_name)
            return openai_error(
                status_code=502,
                message=f"Upstream provider '{provider_name}' returned invalid JSON.",
                error_type="server_error",
                code="upstream_error",
            )
        return JSONResponse(status_code=upstream_resp.status_code, content=body)

    # Streaming path: open the upstream stream and inspect status before returning SSE response.
    req = client.build_request("POST", "/v1/chat/completions", json=payload)
    try:
        upstream_resp = await client.send(req, stream=True)
    except httpx.HTTPError:
        logger.warning("upstream stream failed provider=%s", provider_name)
        return openai_error(
            status_code=502,
            message=f"Upstream provider '{provider_name}' is unavailable.",
            error_type="server_error",
            code="upstream_error",
        )

    if upstream_resp.status_code >= 400:
        await upstream_resp.aclose()
        err_type = "invalid_request_error" if upstream_resp.status_code < 500 else "server_error"
        return openai_error(
            status_code=upstream_resp.status_code,
            message=f"Upstream provider '{provider_name}' returned status {upstream_resp.status_code}.",
            error_type=err_type,
            code="upstream_error",
        )

    closed = False

    async def close_upstream() -> None:
        nonlocal closed
        if not closed:
            closed = True
            await upstream_resp.aclose()

    async def stream_bytes():
        try:
            async for chunk in upstream_resp.aiter_bytes():
                yield chunk
        finally:
            await close_upstream()

    return StreamingResponse(
        stream_bytes(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        background=BackgroundTask(close_upstream),
    )
