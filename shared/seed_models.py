"""Idempotent seed script for provider_models (Dec 2026 list prices).

Run automatically by control_plane on startup and callable via:
    python -m shared.seed_models
"""

import asyncio
import logging
import os

import asyncpg

logger = logging.getLogger("seed_models")

# Dec 2026 list prices (USD per 1M tokens).
# NOTE: gemini-3.8-flash is $0.75/$3.75 through 31 Dec 2026 and doubles to
# $1.50/$7.50 on 1 Jan 2027 — update this table before/on that date.
DEFAULT_MODEL_SEEDS: tuple[tuple[str, str, bool, bool, bool, float, float, str | None, bool], ...] = (
    # (provider, model_id, supports_stream, supports_tools, supports_json, in_usd, out_usd, reasoning_effort, enabled)
    ("groq", "openai/gpt-oss-20b", True, True, True, 0.1700, 0.3600, "low", True),
    ("groq", "openai/gpt-oss-120b", True, True, True, 0.3300, 0.7100, "low", True),
    ("gemini", "gemini-3.1-flash-lite", True, True, True, 0.2500, 1.5000, "low", True),
    ("gemini", "gemini-3.8-flash", True, True, True, 0.7500, 3.7500, "low", True),
)


async def seed_provider_models(pool: asyncpg.Pool) -> int:
    """Upsert default provider_models rows; returns count of rows upserted."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.executemany(
                """
                INSERT INTO provider_models (
                    provider,
                    model_id,
                    supports_stream,
                    supports_tools,
                    supports_json,
                    input_usd_per_1m,
                    output_usd_per_1m,
                    reasoning_effort_default,
                    enabled
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT (provider, model_id) DO UPDATE SET
                    supports_stream          = EXCLUDED.supports_stream,
                    supports_tools           = EXCLUDED.supports_tools,
                    supports_json            = EXCLUDED.supports_json,
                    input_usd_per_1m         = EXCLUDED.input_usd_per_1m,
                    output_usd_per_1m        = EXCLUDED.output_usd_per_1m,
                    reasoning_effort_default = EXCLUDED.reasoning_effort_default,
                    enabled                  = EXCLUDED.enabled
                """,
                DEFAULT_MODEL_SEEDS,
            )
    logger.info("seeded provider_models count=%s", len(DEFAULT_MODEL_SEEDS))
    return len(DEFAULT_MODEL_SEEDS)


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    database_url = os.environ["DATABASE_URL"]
    pool = await asyncpg.create_pool(dsn=database_url, min_size=1, max_size=2)
    try:
        await seed_provider_models(pool)
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(_main())
