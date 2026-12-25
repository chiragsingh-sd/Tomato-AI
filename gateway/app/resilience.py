"""Redis-backed per-(provider, model) circuit breaker, 429 cooldown, and concurrency helpers.

Circuit breaker state (cb:{bucket}:*) and 429 rate-limit cooldown (rl:{bucket}:*)
are intentionally separate so HTTP 429 rate limits cool down ONLY that model's
quota bucket (1-30s honoring Retry-After) without tripping the transient-failure
circuit breaker.

Only 5xx, timeouts, and connection errors count toward the circuit breaker, with:
- minimum request volume before tripping from closed -> open
- jittered open duration
- limited concurrent half-open probes
- closing after N consecutive probe successes

All Redis operations fail open on RedisError so a Redis blip never blocks traffic.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import logging
import math
import random
import time
from typing import Literal

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger("gateway.resilience")

Decision = Literal["allow", "probe", "cb_open", "cb_probe_busy", "cooldown"]

TRANSIENT_STATUSES = frozenset({500, 502, 503, 504})
NON_RETRYABLE_STATUSES = frozenset({400, 401, 403, 404, 422})

# KEYS: [1]=cooldown, [2]=state, [3]=open_until, [4]=probe_count, [5]=half_open_successes
# ARGV: [1]=now, [2]=probe_ttl, [3]=half_open_max_probes
_ALLOW_SCRIPT = """
local cd = tonumber(redis.call('GET', KEYS[1]) or '0')
if cd and cd > tonumber(ARGV[1]) then
  return 'cooldown'
end
local st = redis.call('GET', KEYS[2]) or 'closed'
local max_probes = tonumber(ARGV[3])
if st == 'open' then
  local ou = tonumber(redis.call('GET', KEYS[3]) or '0')
  if ou and ou > tonumber(ARGV[1]) then
    return 'cb_open'
  end
  redis.call('SET', KEYS[2], 'half_open')
  redis.call('SET', KEYS[5], '0')
  redis.call('SET', KEYS[4], '1', 'EX', tonumber(ARGV[2]))
  return 'probe'
elseif st == 'half_open' then
  local current = tonumber(redis.call('GET', KEYS[4]) or '0')
  if current < max_probes then
    local nxt = redis.call('INCR', KEYS[4])
    redis.call('EXPIRE', KEYS[4], tonumber(ARGV[2]))
    if nxt <= max_probes then
      return 'probe'
    end
  end
  return 'cb_probe_busy'
end
return 'allow'
"""

# KEYS: [1]=state, [2]=failures, [3]=requests, [4]=open_until, [5]=probe_count, [6]=half_open_successes
# ARGV: [1]=is_probe (0|1), [2]=half_open_success_threshold
_SUCCESS_SCRIPT = """
local st = redis.call('GET', KEYS[1]) or 'closed'
redis.call('INCR', KEYS[3])
if tonumber(ARGV[1]) == 1 then
  local cur = tonumber(redis.call('GET', KEYS[4]) or '0')
  if st == 'open' and cur > 0 then
    -- Stale or forced probe on open breaker transitions through half_open
  end
  local succ = redis.call('INCR', KEYS[6])
  local needed = tonumber(ARGV[2])
  local remaining_probes = tonumber(redis.call('GET', KEYS[5]) or '0')
  if remaining_probes > 0 then
    redis.call('DECR', KEYS[5])
  end
  if succ >= needed then
    redis.call('SET', KEYS[1], 'closed')
    redis.call('SET', KEYS[2], '0')
    redis.call('SET', KEYS[3], '0')
    redis.call('DEL', KEYS[4], KEYS[5], KEYS[6])
    return 'closed'
  end
  redis.call('SET', KEYS[1], 'half_open')
  return 'half_open'
end
if st == 'closed' then
  redis.call('SET', KEYS[2], '0')
  return 'closed'
end
return st
"""

# KEYS: [1]=state, [2]=failures, [3]=requests, [4]=open_until, [5]=probe_count, [6]=half_open_successes, [7]=last_failure_ts
# ARGV: [1]=failure_threshold, [2]=min_request_volume, [3]=now, [4]=open_duration, [5]=is_probe (0|1)
_FAILURE_SCRIPT = """
local st = redis.call('GET', KEYS[1]) or 'closed'
local now = tonumber(ARGV[3])
if tonumber(ARGV[5]) == 0 then
  if st == 'half_open' then
    return {st, redis.call('GET', KEYS[2]) or '0'}
  end
  if st == 'open' then
    local ou = tonumber(redis.call('GET', KEYS[4]) or '0')
    if ou and now >= ou then
      return {st, redis.call('GET', KEYS[2]) or '0'}
    end
  end
end
local requests = redis.call('INCR', KEYS[3])
local failures = redis.call('INCR', KEYS[2])
redis.call('SET', KEYS[7], tostring(now))
if tonumber(ARGV[5]) == 1 or st == 'half_open' or (failures >= tonumber(ARGV[1]) and requests >= tonumber(ARGV[2])) then
  redis.call('SET', KEYS[1], 'open')
  redis.call('SET', KEYS[4], tostring(now + tonumber(ARGV[4])))
  redis.call('DEL', KEYS[5], KEYS[6])
  return {'open', tostring(failures)}
end
redis.call('SET', KEYS[1], 'closed')
return {'closed', tostring(failures)}
"""


def bucket_name(provider: str, model: str | None = None) -> str:
    """Return quota/CB bucket key scoped per (provider, model) when model is provided."""
    if model:
        return f"{provider}:{model}"
    return provider


def parse_retry_after(
    raw_value: str | None,
    default_seconds: int,
    max_seconds: int = 30,
) -> int:
    """Parse Retry-After header seconds, clamped to [1, max_seconds]."""
    cap = max(1, int(max_seconds))
    if raw_value is None:
        return max(1, min(int(default_seconds), cap))
    try:
        parsed = math.ceil(float(raw_value.strip()))
    except ValueError:
        return max(1, min(int(default_seconds), cap))
    return max(1, min(parsed, cap))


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
        default_cooldown_seconds: int = 5,
        max_cooldown_seconds: int = 30,
        min_request_volume: int = 1,
        half_open_max_probes: int = 1,
        half_open_success_threshold: int = 1,
        clock: Callable[[], float] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self._redis = redis
        self._failure_threshold = max(1, int(failure_threshold))
        self._min_request_volume = max(1, int(min_request_volume))
        self._recovery_timeout = max(1.0, float(recovery_timeout_seconds))
        self._probe_ttl = max(1, int(probe_ttl_seconds))
        self._half_open_max_probes = max(1, int(half_open_max_probes))
        self._half_open_success_threshold = max(1, int(half_open_success_threshold))
        self._default_cooldown = max(1, int(default_cooldown_seconds))
        self._max_cooldown = max(1, int(max_cooldown_seconds))
        self._clock = clock or time.time
        self._jitter_fn = jitter_fn or (lambda: random.uniform(0.8, 1.2))

    @staticmethod
    def _keys(provider: str, model: str | None = None) -> dict[str, str]:
        b = bucket_name(provider, model)
        return {
            "cooldown": f"rl:{b}:cooldown_until",
            "state": f"cb:{b}:state",
            "failures": f"cb:{b}:failures",
            "requests": f"cb:{b}:requests",
            "open_until": f"cb:{b}:open_until",
            "probe": f"cb:{b}:probe",
            "half_open_succ": f"cb:{b}:half_open_successes",
            "last_fail": f"cb:{b}:last_failure_ts",
        }

    async def allow_request(self, provider: str, model: str | None = None) -> Decision:
        keys = self._keys(provider, model)
        now = self._clock()
        try:
            res = await self._redis.eval(
                _ALLOW_SCRIPT,
                5,
                keys["cooldown"],
                keys["state"],
                keys["open_until"],
                keys["probe"],
                keys["half_open_succ"],
                str(now),
                str(self._probe_ttl),
                str(self._half_open_max_probes),
            )
            if isinstance(res, bytes):
                res = res.decode("utf-8")
            if res in ("allow", "probe", "cb_open", "cb_probe_busy", "cooldown"):
                return res  # type: ignore[return-value]
            return "allow"
        except RedisError:
            logger.warning("redis error in allow_request bucket=%s failing open", bucket_name(provider, model))
            return "allow"

    async def record_success(
        self,
        provider: str,
        is_probe: bool = False,
        model: str | None = None,
    ) -> str:
        keys = self._keys(provider, model)
        try:
            res = await self._redis.eval(
                _SUCCESS_SCRIPT,
                6,
                keys["state"],
                keys["failures"],
                keys["requests"],
                keys["open_until"],
                keys["probe"],
                keys["half_open_succ"],
                "1" if is_probe else "0",
                str(self._half_open_success_threshold),
            )
            if isinstance(res, bytes):
                res = res.decode("utf-8")
            return str(res)
        except RedisError:
            logger.warning("redis error in record_success bucket=%s", bucket_name(provider, model))
            return "closed"

    async def release_probe(self, provider: str, model: str | None = None) -> None:
        """Release one half-open probe slot without changing breaker state."""
        keys = self._keys(provider, model)
        try:
            cur = await self._redis.get(keys["probe"])
            if cur is not None:
                val = int(cur.decode("utf-8") if isinstance(cur, bytes) else cur)
                if val <= 1:
                    await self._redis.delete(keys["probe"])
                else:
                    await self._redis.decr(keys["probe"])
        except (RedisError, ValueError):
            logger.warning("redis error in release_probe bucket=%s", bucket_name(provider, model))

    async def record_failure(
        self,
        provider: str,
        is_probe: bool = False,
        model: str | None = None,
    ) -> tuple[str, int]:
        keys = self._keys(provider, model)
        now = self._clock()
        open_duration = max(0.5, self._recovery_timeout * float(self._jitter_fn()))
        try:
            res = await self._redis.eval(
                _FAILURE_SCRIPT,
                7,
                keys["state"],
                keys["failures"],
                keys["requests"],
                keys["open_until"],
                keys["probe"],
                keys["half_open_succ"],
                keys["last_fail"],
                str(self._failure_threshold),
                str(self._min_request_volume),
                str(now),
                str(open_duration),
                "1" if is_probe else "0",
            )
            state_raw, failures_raw = res[0], res[1]
            state = state_raw.decode("utf-8") if isinstance(state_raw, bytes) else str(state_raw)
            failures = int(failures_raw.decode("utf-8") if isinstance(failures_raw, bytes) else failures_raw)
            return state, failures
        except RedisError:
            logger.warning("redis error in record_failure bucket=%s", bucket_name(provider, model))
            return "unknown", 0

    async def record_rate_limit(
        self,
        provider: str,
        retry_after_header: str | None = None,
        is_probe: bool = False,
        model: str | None = None,
    ) -> int:
        keys = self._keys(provider, model)
        cooldown_s = parse_retry_after(
            retry_after_header,
            self._default_cooldown,
            self._max_cooldown,
        )
        until = self._clock() + cooldown_s
        try:
            pipe = self._redis.pipeline(transaction=True)
            pipe.set(keys["cooldown"], str(until), ex=cooldown_s)
            if is_probe:
                pipe.delete(keys["probe"])
            await pipe.execute()
        except RedisError:
            logger.warning("redis error in record_rate_limit bucket=%s", bucket_name(provider, model))
        return cooldown_s

    async def get_state(self, provider: str, model: str | None = None) -> str:
        keys = self._keys(provider, model)
        try:
            st = await self._redis.get(keys["state"])
            if isinstance(st, bytes):
                st = st.decode("utf-8")
            state = st or "closed"
            if state == "open":
                ou_raw = await self._redis.get(keys["open_until"])
                if ou_raw is not None:
                    ou = float(ou_raw.decode("utf-8") if isinstance(ou_raw, bytes) else ou_raw)
                    if self._clock() >= ou:
                        return "half_open"
            return state
        except RedisError:
            return "unknown"

    async def get_earliest_wait_seconds(
        self,
        buckets: list[tuple[str, str | None]],
    ) -> float | None:
        """Return shortest positive remaining cooldown/open seconds across buckets, or None."""
        if not buckets:
            return None
        now = self._clock()
        waits: list[float] = []
        try:
            pipe = self._redis.pipeline(transaction=False)
            for prov, mod in buckets:
                k = self._keys(prov, mod)
                pipe.get(k["cooldown"])
                pipe.get(k["open_until"])
            raw = await pipe.execute()
            for i in range(0, len(raw), 2):
                for val in (raw[i], raw[i + 1]):
                    if val is None:
                        continue
                    try:
                        ts = float(val.decode("utf-8") if isinstance(val, bytes) else val)
                        rem = ts - now
                        if rem > 0:
                            waits.append(rem)
                    except ValueError:
                        continue
        except RedisError:
            return None
        return min(waits) if waits else None

    async def pick_least_recently_failed(
        self,
        buckets: list[tuple[str, str | None]],
    ) -> tuple[str, str | None] | None:
        """Return the bucket with the oldest last_failure_ts (0.0 if never failed)."""
        if not buckets:
            return None
        try:
            pipe = self._redis.pipeline(transaction=False)
            for prov, mod in buckets:
                pipe.get(self._keys(prov, mod)["last_fail"])
            raw = await pipe.execute()
            best_pair: tuple[str, str | None] | None = None
            best_ts: float | None = None
            for pair, val in zip(buckets, raw):
                ts = 0.0
                if val is not None:
                    try:
                        ts = float(val.decode("utf-8") if isinstance(val, bytes) else val)
                    except ValueError:
                        ts = 0.0
                if best_ts is None or ts < best_ts:
                    best_ts = ts
                    best_pair = pair
            return best_pair
        except RedisError:
            return buckets[0]


class ModelConcurrencyLimiter:
    """In-process per-(provider, model) concurrency cap with bounded queue wait.

    A limit of 0 means unlimited (used for mock providers by default).
    """

    def __init__(self, max_concurrent: int = 4, queue_wait_seconds: float = 2.0) -> None:
        self._max_concurrent = max(0, int(max_concurrent))
        self._queue_wait_seconds = max(0.0, float(queue_wait_seconds))
        self._sems: dict[str, asyncio.Semaphore] = {}

    def _sem(self, bucket: str, limit: int) -> asyncio.Semaphore:
        sem = self._sems.get(bucket)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            self._sems[bucket] = sem
        return sem

    async def acquire_timed(
        self,
        provider: str,
        model: str,
        *,
        timeout_seconds: float | None = None,
        max_concurrent: int | None = None,
    ) -> tuple[bool, int, bool]:
        """Return (acquired, queue_wait_ms, used_semaphore)."""
        eff_limit = self._max_concurrent if max_concurrent is None else max(0, int(max_concurrent))
        if eff_limit == 0:
            return True, 0, False
        b = bucket_name(provider, model)
        wait_s = self._queue_wait_seconds if timeout_seconds is None else max(0.0, timeout_seconds)
        sem = self._sem(b, eff_limit)
        t0 = time.monotonic()
        if wait_s == 0.0:
            if sem.locked():
                return False, 0, False
            await sem.acquire()
            return True, 0, True
        try:
            await asyncio.wait_for(sem.acquire(), timeout=wait_s)
            return True, max(0, int((time.monotonic() - t0) * 1000)), True
        except asyncio.TimeoutError:
            return False, max(0, int((time.monotonic() - t0) * 1000)), False

    async def acquire(
        self,
        provider: str,
        model: str,
        timeout_seconds: float | None = None,
        max_concurrent: int | None = None,
    ) -> bool:
        acquired, _wait_ms, _used = await self.acquire_timed(
            provider, model, timeout_seconds=timeout_seconds, max_concurrent=max_concurrent
        )
        return acquired

    def release(self, provider: str, model: str) -> None:
        b = bucket_name(provider, model)
        sem = self._sems.get(b)
        if sem is not None:
            sem.release()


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
