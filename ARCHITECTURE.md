# Tomato AI Platform — Stage 5A Design

Describes the **current Stage 5A request, limits, cache, billing, and resilience flow**. Async traces worker + PII redaction (Stage 5B), eval runner, and UI are Stage 5B+.

## Request & Enforcement Flow

1. **Auth & team context:** Gateway authenticates the Bearer key against Postgres (`api_keys` joined with `teams`: `routing_policy`, `rpm`, `budget_inr`, `spent_inr`, `blocked_topics`) and releases the DB connection immediately.
2. **Pre-flight checks (order: `RPM -> blocked_topics -> budget -> cache`):**
   - **RPM (`gateway/app/limits.py`):** Atomic Redis Lua fixed-window counter (`rpm:{team_id}:{minute_bucket}`, `EX 65`). Counts cache hits too. Rejects with `429 rate_limit_error` + `Retry-After: max(1, ttl)`. Fails open on `RedisError`.
   - **`blocked_topics` (`gateway/app/limits.py`):** Case-insensitive escaped regex across `role == "user"` messages only; rejects with `400 content_policy_violation`. Never logs prompt text.
   - **Budget:** Authoritative Postgres check (`budget_inr is not None and spent_inr >= budget_inr`; `budget_inr=0` blocks immediately). Rejects with `402 budget_exceeded`.
   - **Response cache (`gateway/app/cache.py`, `migrations/005_response_cache.sql`):**
     - Non-streaming only; skips `tools`, `tool_choice`, `n != 1`, `temperature > 0.2`, `x-mock-fail-map` (when `ALLOW_MOCK_HEADERS=true`), and fallback responses.
     - Strictly scoped by `team_id`, `scope_hash` (resolved candidate chain + `requested_model` + generation params), `embedder_id`, and `expires_at > NOW()`.
     - Exact `cache_key` lookup first, then `pgvector` HNSW cosine similarity (`>= CACHE_SIMILARITY_THRESHOLD`) using pluggable `EmbeddingProvider` (default offline `LocalHashEmbedder(dim=64)` over all message roles including `system`; returns `None` for zero-norm inputs).
     - Honors `X-Tomato-Cache-Control: no-cache|no-store` (strict -> `400` on unknown values) and standard `Cache-Control` bypass tokens (`X-Tomato-Cache: BYPASS`).
     - Cache hits return a fresh `X-Tomato-Trace-Id`, cached `X-Tomato-Provider`, `X-Tomato-Fallback: false`, `X-Tomato-Attempts: cache`, `0` upstream calls, and `0` billed INR. Fails open on cache errors.
3. **Resilience & routing (`gateway/app/routing.py`, `gateway/app/resilience.py`):** Policy candidate chain, explicit model pinning, `X-Tomato-Allow-Fallback`, jittered backoff retries, total deadline, Redis circuit breaker (atomic `half_open` probe lock), separate `429` cooldown, and streaming pre-first-chunk fallback.
4. **Billing & usage ledger (`migrations/004_usage_ledger.sql`, `shared/pricing.py`):** Injects upstream `stream_options.include_usage=true` (unless stripped), hides usage chunks from clients who didn't ask, persists one-shot `BackgroundTask` ledger rows (`UNIQUE (trace_id)`), and increments `teams.spent_inr` atomically. `USD_TO_INR_RATE` defaults to `92.74`.

## Key Environment Variables

| Variable | Default (live) | Mock override |
|---|---|---|
| `CACHE_ENABLED` | `true` | `true` |
| `CACHE_TTL_SECONDS` | `3600` | `3600` |
| `CACHE_SIMILARITY_THRESHOLD` | `0.95` | `0.95` |
| `USD_TO_INR_RATE` | `92.74` | `92.74` |
| `PROVIDER_CONNECT_TIMEOUT_SECONDS` | `5.0` | `5.0` |
| `PROVIDER_REQUEST_TIMEOUT_SECONDS` | `15.0` | `1.5` |
| `PROVIDER_STREAM_READ_TIMEOUT_SECONDS` | `30.0` | `1.5` |
| `TOTAL_REQUEST_DEADLINE_SECONDS` | `30.0` | `4.0` |
| `MAX_RETRIES_PER_PROVIDER` | `1` | `1` |
| `RETRY_BASE_BACKOFF_MS` | `150` | `50` |
| `CB_FAILURE_THRESHOLD` | `3` | `3` |
| `CB_RECOVERY_TIMEOUT_SECONDS` | `30` | `2` |
| `CB_PROBE_TTL_SECONDS` | `15` | `5` |
| `RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS` | `10` | `10` |
| `RATE_LIMIT_MAX_COOLDOWN_SECONDS` | `60` | `60` |
