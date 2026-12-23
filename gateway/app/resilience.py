"""Redis-backed circuit breaker, 429 cooldown, and retry classification helpers.

Circuit breaker state (cb:{provider}:*) and 429 rate-limit cooldown (rl:{provider}:*)
are intentionally separate so rate limits skip immediately without tripping the
transient-failure circuit breaker.

All Redis operations fail open on RedisError so a Redis blip never blocks traffic.
"""

import logging
import random
import time
from typing import Literal

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger("gateway.resilience")

Decision = Literal["allow", "probe", "cb_open", "cb_probe_busy", "cooldown"]

TRANSIENT_STATUSES = frozenset({500, 502, 503, 504})
NON_RETRYABLE_STATUSES = frozenset({400, 401, 403, 404, 422})

# Atomic half-open probe acquisition script.
_ALLOW_SCRIPT = """
local cd = tonumber(redis.call('GET', KEYS[1]) or '0')
if cd and cd > tonumber(ARGV[1]) then
  return 'cooldown'
end
local st = redis.call('GET', KEYS[2]) or 'closed'
if st == 'open' then
  local ou = tonumber(redis.call('GET', KEYS[3]) or '0')
  if ou and ou > tonumber(ARGV[1]) then
    return 'cb_open'
  end
  redis.call('SET', KEYS[2], 'half_open')
  local acquired = redis.call('SET', KEYS[4], '1', 'NX', 'EX', tonumber(ARGV[2]))
  if acquired then
    return 'probe'
  end
  return 'cb_probe_busy'
elseif st == 'half_open' then
  local acquired = redis.call('SET', KEYS[4], '1', 'NX', 'EX', tonumber(ARGV[2]))
  if acquired then
    return 'probe'
  end
  return 'cb_probe_busy'
end
return 'allow'
"""

# Atomic success recording script: non-probe successes must not close open/half_open.
_SUCCESS_SCRIPT = """
local st = redis.call('GET', KEYS[1]) or 'closed'
if tonumber(ARGV[1]) == 1 then
  redis.call('SET', KEYS[1], 'closed')
  redis.call('SET', KEYS[2], '0')
  redis.call('DEL', KEYS[3], KEYS[4])
  return 'closed'
end
if st == 'closed' then
  redis.call('SET', KEYS[2], '0')
  return 'closed'
end
return st
"""

# Atomic failure recording script: non-probe failures must not disrupt half_open or expired open.
_FAILURE_SCRIPT = """
local st = redis.call('GET', KEYS[1]) or 'closed'
if tonumber(ARGV[4]) == 0 then
  if st == 'half_open' then
    return {st, redis.call('GET', KEYS[2]) or '0'}
  end
  if st == 'open' then
    local ou = tonumber(redis.call('GET', KEYS[3]) or '0')
    if ou and tonumber(ARGV[2]) >= ou then
      return {st, redis.call('GET', KEYS[2]) or '0'}
    end
  end
end
local failures = redis.call('INCR', KEYS[2])
if tonumber(ARGV[4]) == 1 or st == 'half_open' or failures >= tonumber(ARGV[1]) then
  redis.call('SET', KEYS[1], 'open')
  redis.call('SET', KEYS[3], tostring(tonumber(ARGV[2]) + tonumber(ARGV[3])))
  redis.call('DEL', KEYS[4])
  return {'open', tostring(failures)}
end
redis.call('SET', KEYS[1], 'closed')
return {'closed', tostring(failures)}
"""


def parse_retry_after(
    raw_value: str | None,
    default_seconds: int,
    max_seconds: int,
) -> int:
    """Parse integer Retry-After header seconds, clamped to [1, max_seconds]."""
    if raw_value is None:
        return max(1, min(default_seconds, max_seconds))
    try:
        parsed = int(raw_value.strip())
    except ValueError:
        return max(1, min(default_seconds, max_seconds))
    return max(1, min(parsed, max_seconds))


def compute_backoff_seconds(base_backoff_ms: int, retry_index: int) -> float:
    """Jittered exponential backoff: base * 2**attempt * uniform(0.75, 1.25)."""
    base_s = max(0.0, base_backoff_ms / 1000.0)
    jitter = random.uniform(0.75, 1.25)
    return base_s * (2**retry_index) * jitter


def classify_status(status_code: int) -> Literal["ok", "client_error", "rate_limit", "transient"]:
    if status_code < 400:
        return "ok"
    if status_code == 429:
        return "rate_limit"
    if status_code in NON_RETRYABLE_STATUSES:
        return "client_error"
    if status_code in TRANSIENT_STATUSES or status_code >= 500:
        return "transient"
    return "client_error"


class CircuitBreakerStore:
    """Async Redis circuit breaker and rate-limit cooldown manager."""

    def __init__(
        self,
        redis: Redis,
        failure_threshold: int = 3,
        recovery_timeout_seconds: int = 30,
        probe_ttl_seconds: int = 15,
        default_cooldown_seconds: int = 10,
        max_cooldown_seconds: int = 60,
    ) -> None:
        self._redis = redis
        self._failure_threshold = max(1, failure_threshold)
        self._recovery_timeout = max(1, recovery_timeout_seconds)
        self._probe_ttl = max(1, probe_ttl_seconds)
        self._default_cooldown = max(1, default_cooldown_seconds)
        self._max_cooldown = max(1, max_cooldown_seconds)

    @staticmethod
    def _keys(provider: str) -> tuple[str, str, str, str, str]:
        return (
            f"rl:{provider}:cooldown_until",
            f"cb:{provider}:state",
            f"cb:{provider}:failures",
            f"cb:{provider}:open_until",
            f"cb:{provider}:probe",
        )

    async def allow_request(self, provider: str) -> Decision:
        cooldown_key, state_key, _failures_key, open_until_key, probe_key = self._keys(provider)
        now = time.time()
        try:
            res = await self._redis.eval(
                _ALLOW_SCRIPT,
                4,
                cooldown_key,
                state_key,
                open_until_key,
                probe_key,
                str(now),
                str(self._probe_ttl),
            )
            if isinstance(res, bytes):
                res = res.decode("utf-8")
            if res in ("allow", "probe", "cb_open", "cb_probe_busy", "cooldown"):
                return res  # type: ignore[return-value]
            return "allow"
        except RedisError:
            logger.warning("redis error in allow_request provider=%s failing open", provider)
            return "allow"

    async def record_success(self, provider: str, is_probe: bool = False) -> str:
        _cooldown_key, state_key, failures_key, open_until_key, probe_key = self._keys(provider)
        try:
            res = await self._redis.eval(
                _SUCCESS_SCRIPT,
                4,
                state_key,
                failures_key,
                open_until_key,
                probe_key,
                "1" if is_probe else "0",
            )
            if isinstance(res, bytes):
                res = res.decode("utf-8")
            return str(res)
        except RedisError:
            logger.warning("redis error in record_success provider=%s", provider)
            return "closed"

    async def release_probe(self, provider: str) -> None:
        """Delete the active half_open probe lock without changing breaker state."""
        _cooldown_key, _state_key, _failures_key, _open_until_key, probe_key = self._keys(provider)
        try:
            await self._redis.delete(probe_key)
        except RedisError:
            logger.warning("redis error in release_probe provider=%s", provider)

    async def record_failure(self, provider: str, is_probe: bool = False) -> tuple[str, int]:
        _cooldown_key, state_key, failures_key, open_until_key, probe_key = self._keys(provider)
        now = time.time()
        try:
            res = await self._redis.eval(
                _FAILURE_SCRIPT,
                4,
                state_key,
                failures_key,
                open_until_key,
                probe_key,
                str(self._failure_threshold),
                str(now),
                str(self._recovery_timeout),
                "1" if is_probe else "0",
            )
            state_raw, failures_raw = res[0], res[1]
            state = state_raw.decode("utf-8") if isinstance(state_raw, bytes) else str(state_raw)
            failures = int(failures_raw.decode("utf-8") if isinstance(failures_raw, bytes) else failures_raw)
            return state, failures
        except RedisError:
            logger.warning("redis error in record_failure provider=%s", provider)
            return "unknown", 0

    async def record_rate_limit(
        self,
        provider: str,
        retry_after_header: str | None = None,
        is_probe: bool = False,
    ) -> int:
        cooldown_key, _state_key, _failures_key, _open_until_key, probe_key = self._keys(provider)
        cooldown_s = parse_retry_after(
            retry_after_header,
            self._default_cooldown,
            self._max_cooldown,
        )
        until = time.time() + cooldown_s
        try:
            pipe = self._redis.pipeline(transaction=True)
            pipe.set(cooldown_key, str(until), ex=cooldown_s)
            if is_probe:
                pipe.delete(probe_key)
            await pipe.execute()
        except RedisError:
            logger.warning("redis error in record_rate_limit provider=%s", provider)
        return cooldown_s

    async def get_state(self, provider: str) -> str:
        _cooldown_key, state_key, _failures_key, open_until_key, _probe_key = self._keys(provider)
        try:
            st = await self._redis.get(state_key)
            if isinstance(st, bytes):
                st = st.decode("utf-8")
            state = st or "closed"
            if state == "open":
                ou_raw = await self._redis.get(open_until_key)
                if ou_raw is not None:
                    ou = float(ou_raw.decode("utf-8") if isinstance(ou_raw, bytes) else ou_raw)
                    if time.time() >= ou:
                        return "half_open"
            return state
        except RedisError:
            return "unknown"


_EWMA_SCRIPT = """
local prev = tonumber(redis.call('HGET', KEYS[1], 'ewma_ms') or '0')
local cnt = tonumber(redis.call('HGET', KEYS[1], 'count') or '0')
local sample = tonumber(ARGV[1])
local alpha = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local next_ewma
if cnt == 0 then
  next_ewma = sample
else
  next_ewma = alpha * sample + (1.0 - alpha) * prev
end
local next_cnt = cnt + 1
redis.call('HSET', KEYS[1], 'ewma_ms', tostring(next_ewma), 'count', tostring(next_cnt))
redis.call('EXPIRE', KEYS[1], ttl)
return {tostring(next_ewma), tostring(next_cnt)}
"""


class LatencyTracker:
    """Fail-open Redis EWMA latency tracker per (provider, model_id)."""

    def __init__(
        self,
        redis: Redis,
        *,
        alpha: float = 0.3,
        min_samples: int = 3,
        ttl_seconds: int = 86400,
    ) -> None:
        self._redis = redis
        self._alpha = max(0.01, min(1.0, float(alpha)))
        self._min_samples = max(1, int(min_samples))
        self._ttl_seconds = max(60, int(ttl_seconds))

    @staticmethod
    def _key(provider: str, model_id: str) -> str:
        return f"lat:ewma:{provider}:{model_id}"

    async def record(self, provider: str, model_id: str, latency_ms: int) -> None:
        sample = max(1.0, float(latency_ms))
        try:
            await self._redis.eval(
                _EWMA_SCRIPT,
                1,
                self._key(provider, model_id),
                str(sample),
                str(self._alpha),
                str(self._ttl_seconds),
            )
        except RedisError:
            logger.warning("redis error in latency.record provider=%s model=%s", provider, model_id)

    async def get_all(self, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], tuple[float, int]]:
        if not pairs:
            return {}
        try:
            pipe = self._redis.pipeline(transaction=False)
            for prov, mod in pairs:
                pipe.hmget(self._key(prov, mod), "ewma_ms", "count")
            raw_results = await pipe.execute()
        except RedisError:
            logger.warning("redis error in latency.get_all failing open")
            return {}

        out: dict[tuple[str, str], tuple[float, int]] = {}
        for (prov, mod), vals in zip(pairs, raw_results):
            if not vals or vals[0] is None or vals[1] is None:
                continue
            try:
                ewma_raw = vals[0].decode("utf-8") if isinstance(vals[0], bytes) else str(vals[0])
                cnt_raw = vals[1].decode("utf-8") if isinstance(vals[1], bytes) else str(vals[1])
                out[(prov, mod)] = (float(ewma_raw), int(float(cnt_raw)))
            except ValueError:
                continue
        return out
