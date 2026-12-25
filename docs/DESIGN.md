# Circuit Breaker & Rate-Limit Cooldown State Machine

Quota tracking and circuit breaking are scoped **per `(provider, model)` bucket** (`bucket = "{provider}:{model}"`).

## Two Independent Mechanisms

1. **HTTP 429 Cooldown (`rl:{bucket}:cooldown_until`)**
   - Triggered ONLY by HTTP `429`.
   - Reads upstream `Retry-After`, clamped to `[1, RATE_LIMIT_MAX_COOLDOWN_SECONDS]` (default `1–30s`, fallback `RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS=5s`).
   - Does **not** increment `cb:{bucket}:failures` and does **not** open the circuit breaker.
   - Immediately falls back to the next `(provider, model)` candidate (e.g. another model on the same provider or another provider).

2. **Transient-Failure Circuit Breaker (`cb:{bucket}:*`)**
   - Triggered **only** by `5xx`, timeouts (`504`), and connection errors (`502`). Client errors (`4xx`, excluding `429`) and `X-Tomato-Chaos` skips (unless `CHAOS_AFFECTS_SHARED_CB=true`) never mutate the breaker.

```mermaid
stateDiagram-v2
    [*] --> closed
    closed --> closed: success (reset failures=0) / failure below threshold or min_request_volume
    closed --> open: failures >= CB_FAILURE_THRESHOLD AND requests >= CB_MIN_REQUEST_VOLUME
    open --> open: now < open_until (skip candidate)
    open --> half_open: now >= open_until (admit up to CB_HALF_OPEN_MAX_PROBES)
    half_open --> open: any probe fails (jittered open duration)
    half_open --> closed: consecutive probe successes >= CB_HALF_OPEN_SUCCESS_THRESHOLD
```

## Exhaustion Recovery (Bounded Wait + LRF Probe)

If every non-chaos candidate is `cooldown`, `cb_open`, or `cb_probe_busy`:
1. Wait up to `COOLDOWN_WAIT_MAX_SECONDS` (default `3.0s`, bounded inside the request deadline) for the earliest cooldown/open expiration and retry the candidate pass once.
2. If all non-chaos candidates are still unavailable, probe the **least-recently-failed** candidate (`cb:{bucket}:last_failure_ts`) once.
3. Only if that probe fails (or no non-chaos candidates exist / deadline is exhausted) return **`503 providers_busy`** with a `Retry-After` header. HTTP `429` is reserved strictly for team RPM and budget limits.

Defaults: `PROVIDER_REQUEST_TIMEOUT_SECONDS=8.0`, `TOTAL_REQUEST_DEADLINE_SECONDS=20.0`, `CB_FAILURE_THRESHOLD=2`, `CB_MIN_REQUEST_VOLUME=2`, `RATE_LIMIT_MAX_COOLDOWN_SECONDS=30`. Timeouts (`504`) count toward the per-model breaker so dead models are demoted quickly.

For streaming requests, fallback and wait/probe happen strictly **before the first SSE byte** is yielded to the client.

## Per-Provider/Model Concurrency Limiter & Timing Headers

`ModelConcurrencyLimiter` enforces `max_concurrency` per provider (optional field in `PROVIDERS_CONFIG`, `0` = unlimited and default unlimited for `mock*` providers; falls back to `MODEL_MAX_CONCURRENCY=4`) with a bounded queue wait (`MODEL_QUEUE_WAIT_SECONDS=2.0s`). `queue_wait_ms` and `overhead_ms` are recorded separately on every trace row (`migrations/019_trace_timing_breakdown.sql`) and returned via `X-Tomato-Queue-Wait-Ms` and `X-Tomato-Overhead-Ms`.
