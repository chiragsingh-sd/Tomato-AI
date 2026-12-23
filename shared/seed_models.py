"""Idempotent seed script for provider_models (Dec 2026 list prices + cold-start priors).

Run automatically by control_plane on startup and callable via:
    python -m shared.seed_models
"""

import asyncio
from collections.abc import Sequence
import logging
import os

import asyncpg

from shared.providers import ProviderConfig

logger = logging.getLogger("seed_models")

# Dec 2026 list prices (USD per 1M tokens) plus configurable cold-start priors
# (quality_tier 1..100 and latency_prior_ms; priors only, not live benchmarks).
# NOTE: gemini-3.8-flash is $0.75/$3.75 through 31 Dec 2026 and doubles to
# $1.50/$7.50 on 1 Jan 2027 — update this table before/on that date.
# (provider, model_id, supports_stream, supports_tools, supports_json, in_usd, out_usd, reasoning_effort, enabled, quality_tier, latency_prior_ms)
ModelSeedRow = tuple[str, str, bool, bool, bool, float, float, str | None, bool, int, int]

DEFAULT_MODEL_SEEDS: tuple[ModelSeedRow, ...] = (
    ("groq", "openai/gpt-oss-20b", True, True, True, 0.1700, 0.3600, "low", True, 70, 180),
    ("groq", "openai/gpt-oss-120b", True, True, True, 0.3300, 0.7100, "low", True, 90, 350),
    ("gemini", "gemini-3.1-flash-lite", True, True, True, 0.2500, 1.5000, "low", True, 75, 260),
    ("gemini", "gemini-3.8-flash", True, True, True, 0.7500, 3.7500, "low", True, 95, 420),
)

# Offline-only strategy test models seeded ONLY when mock-a / mock-b are configured.
# Leaves mock-a-model and mock-b-model untouched for existing Stage 1-6B tests.
MOCK_STRATEGY_MODEL_SEEDS: tuple[ModelSeedRow, ...] = (
    ("mock-a", "mock-a-cheap", True, True, True, 0.1000, 0.2000, None, True, 40, 800),
    ("mock-b", "mock-b-fast", True, True, True, 0.5000, 1.0000, None, True, 60, 120),
    ("mock-a", "mock-a-pro", True, True, True, 2.0000, 4.0000, None, True, 95, 600),
)


async def seed_provider_models(
    pool: asyncpg.Pool,
    providers: Sequence[ProviderConfig] | None = None,
) -> int:
    """Upsert default provider_models rows; returns count of rows upserted."""
    rows_to_seed: list[ModelSeedRow] = list(DEFAULT_MODEL_SEEDS)
    if providers:
        names = {p.name for p in providers}
        if {"mock-a", "mock-b"}.issubset(names):
            rows_to_seed.extend(MOCK_STRATEGY_MODEL_SEEDS)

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
                    enabled,
                    quality_tier,
                    latency_prior_ms
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                ON CONFLICT (provider, model_id) DO UPDATE SET
                    supports_stream          = EXCLUDED.supports_stream,
                    supports_tools           = EXCLUDED.supports_tools,
                    supports_json            = EXCLUDED.supports_json,
                    input_usd_per_1m         = EXCLUDED.input_usd_per_1m,
                    output_usd_per_1m        = EXCLUDED.output_usd_per_1m,
                    reasoning_effort_default = EXCLUDED.reasoning_effort_default,
                    enabled                  = EXCLUDED.enabled,
                    quality_tier             = EXCLUDED.quality_tier,
                    latency_prior_ms         = EXCLUDED.latency_prior_ms
                """,
                rows_to_seed,
            )
    logger.info("seeded provider_models count=%s", len(rows_to_seed))
    return len(rows_to_seed)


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
