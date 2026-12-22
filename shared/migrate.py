"""Minimal async SQL migration runner using a Postgres advisory lock."""

import asyncio
import logging
import os
from pathlib import Path

import asyncpg

logger = logging.getLogger("migrate")

# Fixed 64-bit key for coordinating migration runs across replicas.
_ADVISORY_LOCK_KEY = 7_281_942_001


async def run_migrations(pool: asyncpg.Pool, migrations_dir: str | Path) -> list[str]:
    """Apply unapplied *.sql files in sorted order; returns filenames applied."""
    directory = Path(migrations_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Migrations directory not found: {directory}")

    sql_files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix == ".sql")
    applied_now: list[str] = []

    async with pool.acquire() as conn:
        await conn.execute("SELECT pg_advisory_lock($1)", _ADVISORY_LOCK_KEY)
        try:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename   TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            existing_rows = await conn.fetch("SELECT filename FROM schema_migrations")
            already_applied = {row["filename"] for row in existing_rows}

            for sql_path in sql_files:
                if sql_path.name in already_applied:
                    continue
                sql_text = sql_path.read_text(encoding="utf-8")
                async with conn.transaction():
                    await conn.execute(sql_text)
                    await conn.execute(
                        "INSERT INTO schema_migrations (filename) VALUES ($1)",
                        sql_path.name,
                    )
                applied_now.append(sql_path.name)
                logger.info("migration applied filename=%s", sql_path.name)
        finally:
            if not conn.is_closed():
                try:
                    await conn.execute("SELECT pg_advisory_unlock($1)", _ADVISORY_LOCK_KEY)
                except Exception:
                    logger.warning("failed to release migration advisory lock", exc_info=True)

    return applied_now


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    database_url = os.environ["DATABASE_URL"]
    migrations_dir = os.getenv("MIGRATIONS_DIR", "/app/migrations")
    pool = await asyncpg.create_pool(dsn=database_url, min_size=1, max_size=2)
    try:
        applied = await run_migrations(pool, migrations_dir)
        logger.info("migrations complete newly_applied=%s", applied)
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(_main())
