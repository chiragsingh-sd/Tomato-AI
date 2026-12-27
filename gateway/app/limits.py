"""Per-key RPM rate limiter, blocked_topics guardrail, and USD->INR conversion helpers."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import logging
import re
import time
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger("gateway.limits")

_INR_QUANT = Decimal("0.000001")
_USD_QUANT = Decimal("0.00000001")

# Atomic fixed-window RPM limiter.
# KEYS[1] = rpm:key:{key_id}:{minute_bucket}
# ARGV[1] = limit (int), ARGV[2] = ttl_seconds (int)
# Returns {allowed (1|0), current_count, ttl_seconds}
_RPM_SCRIPT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 1 then
  ttl = tonumber(ARGV[2])
end
if current > tonumber(ARGV[1]) then
  return {0, current, ttl}
end
return {1, current, ttl}
"""


def parse_usd_to_inr_rate(raw_value: str | float | Decimal) -> Decimal:
    """Parse USD_TO_INR_RATE strictly as a finite positive Decimal."""
    try:
        rate = Decimal(str(raw_value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"USD_TO_INR_RATE must be a valid decimal number, got {raw_value!r}.") from exc
    if not rate.is_finite() or rate <= 0:
        raise ValueError(f"USD_TO_INR_RATE must be finite and > 0, got {raw_value!r}.")
    return rate


def usd_to_inr(cost_usd: Decimal, rate: Decimal) -> Decimal:
    """Convert USD cost to INR, quantized to 6 decimal places."""
    return (cost_usd * rate).quantize(_INR_QUANT, rounding=ROUND_HALF_UP)


def quantize_usd(cost_usd: Decimal) -> Decimal:
    return cost_usd.quantize(_USD_QUANT, rounding=ROUND_HALF_UP)


_GUARDRAIL_ROLES = frozenset({"user", "system", "developer", "assistant", "tool"})


def _extract_guardrail_texts(messages: Any) -> list[str]:
    """Extract text content from user, system, developer, assistant (incl. tool args), and tool messages."""
    if not isinstance(messages, list):
        return []
    texts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in _GUARDRAIL_ROLES:
            continue
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    part_text = part.get("text")
                    if isinstance(part_text, str):
                        texts.append(part_text)
        tool_calls = msg.get("tool_calls")
        if msg.get("role") == "assistant" and isinstance(tool_calls, list):
            for tc in tool_calls:
                if isinstance(tc, dict):
                    fn = tc.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        texts.append(fn["arguments"])
    return texts


def _compile_topic_pattern(topic: str) -> re.Pattern[str]:
    """Build a case-insensitive pattern using word boundaries only on alphanumeric edges."""
    escaped = re.escape(topic)
    prefix = r"\b" if topic[0].isalnum() else ""
    suffix = r"\b" if topic[-1].isalnum() else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def find_blocked_topic(messages: Any, blocked_topics: list[str] | None) -> str | None:
    """Return the first matched blocked topic across user/system/developer messages, or None.

    Blank/whitespace topics are ignored. Callers must never log prompt contents or matched text.
    """
    if not blocked_topics:
        return None
    cleaned_topics = [t.strip() for t in blocked_topics if isinstance(t, str) and t.strip()]
    if not cleaned_topics:
        return None
    texts = _extract_guardrail_texts(messages)
    if not texts:
        return None
    for topic in cleaned_topics:
        pattern = _compile_topic_pattern(topic)
        for text in texts:
            if pattern.search(text):
                return topic
    return None


class RateLimiter:
    """Redis-backed per-key fixed-window RPM limiter (fails open on RedisError)."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def check_rpm_with_info(self, key_id: int, rpm_limit: int | None) -> tuple[bool, int, int, int]:
        """Return (allowed, retry_after_seconds, remaining, reset_seconds).

        When rpm_limit is None, remaining is -1 and reset is 0 (unlimited).
        Fails open on RedisError so a Redis blip never bricks the gateway.
        """
        if rpm_limit is None:
            return True, 0, -1, 0
        now = int(time.time())
        bucket = now // 60
        reset_s = max(1, 60 - (now % 60))
        key = f"rpm:key:{key_id}:{bucket}"
        try:
            res = await self._redis.eval(_RPM_SCRIPT, 1, key, str(rpm_limit), "65")
            allowed = int(res[0]) == 1
            current = int(res[1])
            ttl = max(1, int(res[2]))
            remaining = max(0, rpm_limit - current)
            return allowed, (0 if allowed else ttl), remaining, ttl
        except RedisError:
            logger.warning("redis error in check_rpm key_id=%s failing open", key_id)
            return True, 0, rpm_limit, reset_s

    async def check_rpm(self, key_id: int, rpm_limit: int | None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds).

        When rpm_limit is None, the key is unlimited.
        Fails open on RedisError so a Redis blip never bricks the gateway.
        """
        allowed, retry_after, _remaining, _reset = await self.check_rpm_with_info(key_id, rpm_limit)
        return allowed, retry_after
