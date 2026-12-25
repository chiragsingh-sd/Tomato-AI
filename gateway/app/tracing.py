"""Thin async Redis Streams publisher for redacted request traces (fail-open)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
import logging
import re
from typing import Any

from redis.asyncio import Redis

from shared.redaction import build_preview, merge_redaction_counts

logger = logging.getLogger("gateway.tracing")

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def sanitize_session_id(raw: str | None) -> str | None:
    """Validate X-Tomato-Session-Id ([A-Za-z0-9._:-]{1,128}); ignore malformed values."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or not _SESSION_ID_RE.match(cleaned):
        return None
    return cleaned


class TraceEmitter:
    """Publishes redacted trace events onto a bounded Redis Stream."""

    def __init__(
        self,
        redis: Redis,
        *,
        enabled: bool = True,
        stream_key: str = "tomato:traces",
        stream_maxlen: int = 10000,
        include_previews: bool = True,
        preview_max_chars: int = 240,
    ) -> None:
        self._redis = redis
        self._enabled = enabled
        self._stream_key = stream_key
        self._stream_maxlen = max(100, int(stream_maxlen))
        self._include_previews = include_previews
        self._preview_max_chars = max(0, int(preview_max_chars))

    async def emit_trace(
        self,
        *,
        trace_id: str,
        session_id: str | None = None,
        team_id: int | None,
        status_code: int,
        outcome: str,
        requested_model: str | None = None,
        policy_name: str | None = None,
        prompt_name: str | None = None,
        prompt_version: int | None = None,
        provider: str | None = None,
        model_id: str | None = None,
        cache_status: str = "MISS",
        fallback_used: bool = False,
        attempts: str = "",
        is_stream: bool = False,
        latency_ms: int = 0,
        queue_wait_ms: int = 0,
        overhead_ms: int = 0,
        prompt_tokens: int = 0,
        billable_output_tokens: int = 0,
        cost_inr: Decimal | str = Decimal("0"),
        error_code: str | None = None,
        schema_repair_attempted: bool = False,
        schema_repaired: bool = False,
        ab_experiment_id: int | None = None,
        ab_variant: str | None = None,
        raw_prompt: str | None = None,
        raw_response: str | None = None,
        extra_redacted_counts: dict[str, int] | None = None,
    ) -> None:
        if not self._enabled:
            return
        try:
            # Redact strictly BEFORE XADD so raw secrets/PII never enter Redis or Postgres.
            prompt_preview, p_counts = build_preview(
                raw_prompt,
                include_previews=self._include_previews,
                max_chars=self._preview_max_chars,
            )
            response_preview, r_counts = build_preview(
                raw_response,
                include_previews=self._include_previews,
                max_chars=self._preview_max_chars,
            )
            redacted_counts = merge_redaction_counts(
                p_counts,
                r_counts,
                extra_redacted_counts or {},
            )

            event: dict[str, Any] = {
                "trace_id": trace_id,
                "session_id": sanitize_session_id(session_id),
                "team_id": team_id,
                "status_code": int(status_code),
                "outcome": outcome,
                "requested_model": requested_model,
                "policy_name": policy_name,
                "prompt_name": prompt_name,
                "prompt_version": int(prompt_version) if prompt_version is not None else None,
                "provider": provider,
                "model_id": model_id,
                "cache_status": cache_status,
                "fallback_used": bool(fallback_used),
                "attempts": attempts,
                "is_stream": bool(is_stream),
                "latency_ms": max(0, int(latency_ms)),
                "queue_wait_ms": max(0, int(queue_wait_ms)),
                "overhead_ms": max(0, int(overhead_ms)),
                "prompt_tokens": max(0, int(prompt_tokens)),
                "billable_output_tokens": max(0, int(billable_output_tokens)),
                "cost_inr": str(cost_inr),
                "error_code": error_code,
                "schema_repair_attempted": bool(schema_repair_attempted),
                "schema_repaired": bool(schema_repaired),
                "ab_experiment_id": int(ab_experiment_id) if ab_experiment_id is not None else None,
                "ab_variant": ab_variant,
                "prompt_preview": prompt_preview,
                "response_preview": response_preview,
                "redacted_counts": redacted_counts,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            payload_json = json.dumps(event, separators=(",", ":"), ensure_ascii=False)
            await self._redis.xadd(
                self._stream_key,
                {"payload": payload_json},
                maxlen=self._stream_maxlen,
                approximate=True,
            )
            # Never log prompt_preview, response_preview, or raw messages.
            logger.info(
                "trace.emitted trace_id=%s team_id=%s outcome=%s status_code=%s redacted_counts=%s latency_ms=%s",
                trace_id,
                team_id,
                outcome,
                status_code,
                json.dumps(redacted_counts, sort_keys=True),
                max(0, int(latency_ms)),
            )
        except Exception:
            logger.warning(
                "trace.emit_failed trace_id=%s team_id=%s outcome=%s failing open",
                trace_id,
                team_id,
                outcome,
                exc_info=True,
            )
