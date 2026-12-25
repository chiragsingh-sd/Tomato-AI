"""Async Redis Streams consumer worker persisting redacted request traces to Postgres.

Guarantees:
- Creates consumer group at id='0' (MKSTREAM) so traces queued before boot are consumed.
- Drains pending entries ('0') on startup and periodically reclaims idle entries via XAUTOCLAIM.
- Caps deliveries per message (default 5) via XPENDING so poison pills are safely XACKed.
- Recreates the consumer group automatically on NOGROUP.
- Idempotent inserts via ON CONFLICT (trace_id) DO NOTHING.
- Never logs raw message payloads, prompts, or secrets.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import logging
import os
from pathlib import Path
import signal
import socket
import time
from typing import Any

import asyncpg
from pydantic_settings import BaseSettings
from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError

from shared.db_url import create_pg_pool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("trace_worker")

_HEARTBEAT_PATH = Path("/tmp/trace_worker_heartbeat")


def _touch_heartbeat() -> None:
    _HEARTBEAT_PATH.write_text(f"{time.time():.3f}", encoding="utf-8")


class WorkerSettings(BaseSettings):
    database_url: str
    redis_url: str = "redis://redis:6379/0"
    traces_stream_key: str = "tomato:traces"
    traces_consumer_group: str = "trace-writers"
    traces_consumer_name: str = f"{socket.gethostname()}-{os.getpid()}"
    traces_batch_size: int = 50
    traces_block_ms: int = 1000
    traces_claim_idle_ms: int = 30000
    traces_claim_interval_seconds: float = 10.0
    traces_max_deliveries: int = 5


async def ensure_consumer_group(redis: Redis, stream_key: str, group: str) -> None:
    try:
        await redis.xgroup_create(stream_key, group, id="0", mkstream=True)
        logger.info("trace_worker.group_created stream=%s group=%s", stream_key, group)
    except ResponseError as exc:
        if "BUSYGROUP" in str(exc):
            return
        raise


def _parse_created_at(raw: Any) -> datetime:
    if isinstance(raw, str) and raw:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _parse_cost_inr(raw: Any) -> Decimal:
    if raw is None:
        return Decimal("0")
    try:
        val = Decimal(str(raw))
        if not val.is_finite():
            return Decimal("0")
        return val
    except (InvalidOperation, ValueError):
        return Decimal("0")


def parse_trace_event(fields: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a Redis Stream entry payload into DB columns."""
    raw_payload = fields.get("payload")
    if not isinstance(raw_payload, str) or not raw_payload:
        raise ValueError("missing payload field")
    data = json.loads(raw_payload)
    if not isinstance(data, dict):
        raise ValueError("payload must be a JSON object")

    trace_id = data.get("trace_id")
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("missing trace_id")

    outcome = data.get("outcome")
    if not isinstance(outcome, str) or not outcome.strip():
        raise ValueError("missing outcome")

    status_code = data.get("status_code")
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        raise ValueError("invalid status_code")

    team_id_raw = data.get("team_id")
    team_id: int | None
    if team_id_raw is None:
        team_id = None
    elif isinstance(team_id_raw, bool) or not isinstance(team_id_raw, int):
        raise ValueError("invalid team_id")
    else:
        team_id = team_id_raw

    redacted_counts = data.get("redacted_counts")
    if not isinstance(redacted_counts, dict):
        redacted_counts = {}

    raw_pv = data.get("prompt_version")
    prompt_version: int | None = None
    if raw_pv is not None and not isinstance(raw_pv, bool):
        try:
            prompt_version = int(raw_pv)
        except (TypeError, ValueError):
            prompt_version = None

    raw_ab_exp = data.get("ab_experiment_id")
    ab_experiment_id: int | None = None
    if raw_ab_exp is not None and not isinstance(raw_ab_exp, bool):
        try:
            ab_experiment_id = int(raw_ab_exp)
        except (TypeError, ValueError):
            ab_experiment_id = None

    raw_sid = data.get("session_id")
    session_id = raw_sid.strip()[:128] if isinstance(raw_sid, str) and raw_sid.strip() else None

    return {
        "trace_id": trace_id.strip(),
        "session_id": session_id,
        "team_id": team_id,
        "status_code": status_code,
        "outcome": outcome.strip(),
        "requested_model": data.get("requested_model") if isinstance(data.get("requested_model"), str) else None,
        "policy_name": data.get("policy_name") if isinstance(data.get("policy_name"), str) else None,
        "prompt_name": data.get("prompt_name") if isinstance(data.get("prompt_name"), str) else None,
        "prompt_version": prompt_version,
        "provider": data.get("provider") if isinstance(data.get("provider"), str) else None,
        "model_id": data.get("model_id") if isinstance(data.get("model_id"), str) else None,
        "cache_status": str(data.get("cache_status") or "MISS"),
        "fallback_used": bool(data.get("fallback_used", False)),
        "attempts": str(data.get("attempts") or ""),
        "is_stream": bool(data.get("is_stream", False)),
        "latency_ms": max(0, int(data.get("latency_ms") or 0)),
        "queue_wait_ms": max(0, int(data.get("queue_wait_ms") or 0)),
        "overhead_ms": max(0, int(data.get("overhead_ms") or 0)),
        "prompt_tokens": max(0, int(data.get("prompt_tokens") or 0)),
        "billable_output_tokens": max(0, int(data.get("billable_output_tokens") or 0)),
        "cost_inr": _parse_cost_inr(data.get("cost_inr")),
        "error_code": data.get("error_code") if isinstance(data.get("error_code"), str) else None,
        "schema_repair_attempted": bool(data.get("schema_repair_attempted", False)),
        "schema_repaired": bool(data.get("schema_repaired", False)),
        "ab_experiment_id": ab_experiment_id,
        "ab_variant": data.get("ab_variant") if data.get("ab_variant") in ("A", "B") else None,
        "prompt_preview": data.get("prompt_preview") if isinstance(data.get("prompt_preview"), str) else None,
        "response_preview": data.get("response_preview") if isinstance(data.get("response_preview"), str) else None,
        "redacted_counts_json": json.dumps(redacted_counts, sort_keys=True),
        "created_at": _parse_created_at(data.get("created_at")),
    }


async def insert_trace(db_pool: Any, row: dict[str, Any]) -> None:
    async with db_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO request_traces (
                trace_id,
                session_id,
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
                queue_wait_ms,
                overhead_ms,
                prompt_tokens,
                billable_output_tokens,
                cost_inr,
                error_code,
                schema_repair_attempted,
                schema_repaired,
                ab_experiment_id,
                ab_variant,
                prompt_preview,
                response_preview,
                redacted_counts,
                created_at
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                $11, $12, $13, $14, $15, $16, $17, $18, $19, $20,
                $21, $22, $23, $24, $25, $26, $27, $28, $29::jsonb, $30
            )
            ON CONFLICT (trace_id) DO NOTHING
            """,
            row["trace_id"],
            row["session_id"],
            row["team_id"],
            row["status_code"],
            row["outcome"],
            row["requested_model"],
            row["policy_name"],
            row["prompt_name"],
            row["prompt_version"],
            row["provider"],
            row["model_id"],
            row["cache_status"],
            row["fallback_used"],
            row["attempts"],
            row["is_stream"],
            row["latency_ms"],
            row["queue_wait_ms"],
            row["overhead_ms"],
            row["prompt_tokens"],
            row["billable_output_tokens"],
            row["cost_inr"],
            row["error_code"],
            row["schema_repair_attempted"],
            row["schema_repaired"],
            row["ab_experiment_id"],
            row["ab_variant"],
            row["prompt_preview"],
            row["response_preview"],
            row["redacted_counts_json"],
            row["created_at"],
        )


async def _get_delivery_count(redis: Redis, stream_key: str, group: str, message_id: str) -> int:
    try:
        entries = await redis.xpending_range(stream_key, group, min=message_id, max=message_id, count=1)
        if entries:
            return int(entries[0].get("times_delivered", 1))
    except RedisError:
        logger.warning("trace_worker.xpending_failed message_id=%s", message_id)
    return 1


async def process_entry(
    redis: Redis,
    db_pool: Any,
    stream_key: str,
    group: str,
    message_id: str,
    fields: dict[str, Any],
    *,
    max_deliveries: int = 5,
) -> str:
    """Process a single stream message. Returns 'acked' | 'poison_acked' | 'dropped_max_retries' | 'retry'."""
    try:
        row = parse_trace_event(fields)
    except Exception:
        # Malformed poison pill: XACK so it cannot wedge the consumer group (never log raw payload).
        logger.warning("trace_worker.poison_pill_acked message_id=%s", message_id)
        await redis.xack(stream_key, group, message_id)
        return "poison_acked"

    try:
        await insert_trace(db_pool, row)
        await redis.xack(stream_key, group, message_id)
        return "acked"
    except Exception:
        deliveries = await _get_delivery_count(redis, stream_key, group, message_id)
        if deliveries >= max_deliveries:
            logger.error(
                "trace_worker.max_deliveries_acked message_id=%s trace_id=%s deliveries=%s",
                message_id,
                row["trace_id"],
                deliveries,
            )
            await redis.xack(stream_key, group, message_id)
            return "dropped_max_retries"
        logger.warning(
            "trace_worker.insert_failed message_id=%s trace_id=%s deliveries=%s",
            message_id,
            row["trace_id"],
            deliveries,
            exc_info=True,
        )
        return "retry"


async def drain_pending_entries(
    redis: Redis,
    db_pool: Any,
    stream_key: str,
    group: str,
    consumer: str,
    *,
    batch_size: int = 50,
    max_deliveries: int = 5,
) -> int:
    processed = 0
    while True:
        try:
            resp = await redis.xreadgroup(
                groupname=group,
                consumername=consumer,
                streams={stream_key: "0"},
                count=batch_size,
            )
        except ResponseError as exc:
            if "NOGROUP" in str(exc):
                await ensure_consumer_group(redis, stream_key, group)
                return processed
            raise
        if not resp or not resp[0][1]:
            return processed
        entries = resp[0][1]
        had_retry = False
        for msg_id, fields in entries:
            status = await process_entry(
                redis,
                db_pool,
                stream_key,
                group,
                msg_id,
                fields,
                max_deliveries=max_deliveries,
            )
            processed += 1
            if status == "retry":
                had_retry = True
        if had_retry:
            return processed


async def reclaim_idle_entries(
    redis: Redis,
    db_pool: Any,
    stream_key: str,
    group: str,
    consumer: str,
    *,
    min_idle_ms: int = 30000,
    batch_size: int = 50,
    max_deliveries: int = 5,
) -> int:
    processed = 0
    cursor = "0-0"
    while True:
        try:
            res = await redis.xautoclaim(
                name=stream_key,
                groupname=group,
                consumername=consumer,
                min_idle_time=min_idle_ms,
                start_id=cursor,
                count=batch_size,
            )
        except ResponseError as exc:
            if "NOGROUP" in str(exc):
                await ensure_consumer_group(redis, stream_key, group)
                return processed
            raise
        next_cursor = res[0]
        messages = res[1]
        for msg_id, fields in messages:
            if fields is None:
                await redis.xack(stream_key, group, msg_id)
                continue
            await process_entry(
                redis,
                db_pool,
                stream_key,
                group,
                msg_id,
                fields,
                max_deliveries=max_deliveries,
            )
            processed += 1
        if not messages or next_cursor == "0-0":
            return processed
        cursor = next_cursor


async def run_worker() -> None:
    settings = WorkerSettings()
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    db_pool: asyncpg.Pool | None = None
    for attempt in range(1, 11):
        try:
            db_pool = await create_pg_pool(settings.database_url, min_size=1, max_size=3)
            break
        except Exception:
            logger.warning("trace_worker.db_connect_retry attempt=%s", attempt)
            await asyncio.sleep(min(5.0, attempt * 0.5))
    if db_pool is None:
        raise RuntimeError("trace_worker failed to connect to Postgres after retries")

    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        await ensure_consumer_group(redis, settings.traces_stream_key, settings.traces_consumer_group)
        _touch_heartbeat()
        logger.info(
            "trace_worker started stream=%s group=%s consumer=%s",
            settings.traces_stream_key,
            settings.traces_consumer_group,
            settings.traces_consumer_name,
        )

        # Drain any pending entries left over from a prior crash.
        try:
            await drain_pending_entries(
                redis,
                db_pool,
                settings.traces_stream_key,
                settings.traces_consumer_group,
                settings.traces_consumer_name,
                batch_size=settings.traces_batch_size,
                max_deliveries=settings.traces_max_deliveries,
            )
        except RedisError:
            logger.warning("trace_worker.startup_drain_failed", exc_info=True)

        last_claim_ts = loop.time()

        while not stop_event.is_set():
            now = loop.time()
            if (now - last_claim_ts) >= settings.traces_claim_interval_seconds:
                last_claim_ts = now
                try:
                    await reclaim_idle_entries(
                        redis,
                        db_pool,
                        settings.traces_stream_key,
                        settings.traces_consumer_group,
                        settings.traces_consumer_name,
                        min_idle_ms=settings.traces_claim_idle_ms,
                        batch_size=settings.traces_batch_size,
                        max_deliveries=settings.traces_max_deliveries,
                    )
                    _touch_heartbeat()
                except RedisError:
                    logger.warning("trace_worker.reclaim_failed", exc_info=True)

            try:
                resp = await redis.xreadgroup(
                    groupname=settings.traces_consumer_group,
                    consumername=settings.traces_consumer_name,
                    streams={settings.traces_stream_key: ">"},
                    count=settings.traces_batch_size,
                    block=settings.traces_block_ms,
                )
            except ResponseError as exc:
                if "NOGROUP" in str(exc):
                    await ensure_consumer_group(redis, settings.traces_stream_key, settings.traces_consumer_group)
                    continue
                logger.warning("trace_worker.xreadgroup_error", exc_info=True)
                await asyncio.sleep(1.0)
                continue
            except RedisError:
                logger.warning("trace_worker.redis_unavailable", exc_info=True)
                await asyncio.sleep(1.0)
                continue

            if not resp:
                _touch_heartbeat()
                continue

            for _stream, entries in resp:
                for msg_id, fields in entries:
                    if stop_event.is_set():
                        break
                    await process_entry(
                        redis,
                        db_pool,
                        settings.traces_stream_key,
                        settings.traces_consumer_group,
                        msg_id,
                        fields,
                        max_deliveries=settings.traces_max_deliveries,
                    )
            _touch_heartbeat()
    finally:
        await redis.aclose()
        await db_pool.close()
        logger.info("trace_worker stopped")


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
