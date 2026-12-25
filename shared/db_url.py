"""Postgres DSN normalization and asyncpg pool helper for direct & Neon PgBouncer URLs."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

if TYPE_CHECKING:
    import asyncpg


def normalize_asyncpg_dsn(database_url: str) -> tuple[str, dict[str, object]]:
    """Strip libpq-only query params (e.g. channel_binding) and configure SSL/PgBouncer."""
    parts = urlsplit(database_url.strip())
    query_pairs = parse_qsl(parts.query, keep_blank_values=True)
    kept: list[tuple[str, str]] = []
    ssl_arg: str | None = None
    for k, v in query_pairs:
        lk = k.lower()
        if lk == "channel_binding":
            continue
        if lk == "sslmode":
            if v.lower() in ("require", "verify-ca", "verify-full"):
                ssl_arg = "require"
            elif v.lower() == "disable":
                ssl_arg = None
            continue
        kept.append((k, v))

    clean_dsn = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment)
    )
    kwargs: dict[str, object] = {
        "statement_cache_size": 0,
        "max_inactive_connection_lifetime": 60.0,
    }
    if ssl_arg is not None:
        kwargs["ssl"] = ssl_arg
    return clean_dsn, kwargs


async def create_pg_pool(
    database_url: str,
    *,
    min_size: int = 1,
    max_size: int = 5,
) -> "asyncpg.Pool":
    import asyncpg

    dsn, kwargs = normalize_asyncpg_dsn(database_url)
    env_min = os.getenv("DB_POOL_MIN_SIZE")
    env_max = os.getenv("DB_POOL_MAX_SIZE")
    eff_min = int(env_min) if env_min else min_size
    eff_max = max(eff_min, int(env_max) if env_max else max_size)
    return await asyncpg.create_pool(
        dsn=dsn,
        min_size=eff_min,
        max_size=eff_max,
        **kwargs,
    )
