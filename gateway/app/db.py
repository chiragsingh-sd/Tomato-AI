import asyncpg

from shared.db_url import create_pg_pool


async def create_pool(database_url: str) -> asyncpg.Pool:
    return await create_pg_pool(database_url, min_size=1, max_size=10)
