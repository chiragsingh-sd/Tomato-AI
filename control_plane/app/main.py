from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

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
    blocked_topics: list[str] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.providers = settings.providers
    app.state.db_pool = await create_pool(settings.database_url)
    applied = await run_migrations(app.state.db_pool, settings.migrations_dir)
    seeded = await seed_provider_models(app.state.db_pool)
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
        await app.state.db_pool.close()
        logger.info("control_plane stopped")


app = FastAPI(title="Tomato AI Control Plane", lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    async with request.app.state.db_pool.acquire() as conn:
        await conn.fetchval("SELECT 1")
    return {"status": "ok", "service": "control-plane"}


@app.post("/api/eval/team", status_code=status.HTTP_201_CREATED)
async def create_eval_team(request: Request) -> JSONResponse:
    if not request.app.state.settings.eval_hooks_enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    raw_body = await request.body()
    if raw_body.strip():
        try:
            payload = EvalTeamRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            sanitized_errors = [
                {k: v for k, v in err.items() if k != "input"}
                for err in exc.errors()
            ]
            return JSONResponse(status_code=422, content={"detail": sanitized_errors})
    else:
        payload = EvalTeamRequest()

    raw_key, key_prefix, key_hash = generate_api_key()
    blocked_topics = payload.blocked_topics if payload.blocked_topics is not None else []

    async with request.app.state.db_pool.acquire() as conn:
        async with conn.transaction():
            team_id = await conn.fetchval(
                """
                INSERT INTO teams (rpm, budget_inr, blocked_topics)
                VALUES ($1, $2, $3)
                RETURNING id
                """,
                payload.rpm,
                payload.budget_inr,
                blocked_topics,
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
    return JSONResponse(status_code=status.HTTP_201_CREATED, content={"api_key": raw_key})


@app.get("/api/eval/providers")
async def list_eval_providers(request: Request) -> dict[str, list[str]]:
    if not request.app.state.settings.eval_hooks_enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    return {"providers": [p.name for p in request.app.state.providers]}
