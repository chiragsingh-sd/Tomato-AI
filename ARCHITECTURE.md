# Tomato AI Platform — Stage 4 Design

Describes the **current Stage 4 request, limits, billing, and resilience flow**. Semantic cache, async traces worker, PII redaction, eval runner, and UI are Stage 5+.

## Request & Enforcement Flow

1. **Auth & team context:** Gateway authenticates the Bearer key against Postgres (`api_keys` joined with `teams`: `routing_policy`, `rpm`, `budget_inr`, `spent_inr`, `blocked_topics`) and releases the DB connection immediately before any upstream call.
2. **Pre-flight checks (order: `RPM -> blocked_topics -> budget`):**
   - **RPM (`gateway/app/limits.py`):** Atomic Redis Lua fixed-window counter (`rpm:{team_id}:{minute_bucket}`, `EX 65`). Rejects over-limit with `429 rate_limit_error` + `Retry-After: max(1, ttl)`. Fails open on `RedisError`.
   - **`blocked_topics` (`gateway/app/limits.py`):** Case-insensitive escaped regex across **`role == "user"` messages only** (`system` messages are not checked); word boundaries `\b` apply only on alphanumeric edges so terms like `c++` match safely. Blank entries are ignored. Rejects with `400 invalid_request_error` (`code="content_policy_violation"`). Never logs prompt text.
   - **Budget:** Authoritative Postgres check (`budget_inr is not None and spent_inr >= budget_inr`; `budget_inr=0` blocks immediately). Rejects with `402 insufficient_quota` (`code="budget_exceeded"`). Never retried or fallen back.
3. **Resilience & routing (`gateway/app/routing.py`, `gateway/app/resilience.py`):** Policy candidate chain, explicit model pinning, `X-Tomato-Allow-Fallback`, jittered exponential backoff retries, total deadline, Redis circuit breaker (atomic `half_open` probe lock), separate `429` cooldown, and streaming pre-first-chunk fallback.
4. **Billing & usage ledger (`migrations/004_usage_ledger.sql`, `shared/pricing.py`):**
   - For streaming requests, `OpenAICompatibleAdapter.open_stream` always injects `stream_options: {"include_usage": true}` upstream so callers cannot bypass billing, while emitting the final usage chunk to the client only if requested.
   - Only the winning provider records usage (fallback attempts never bill).
   - Streaming ledger writes run in the Starlette `BackgroundTask` after closing upstream (one-shot guard + `UNIQUE (trace_id)` + `try/except` logging).
   - `teams.spent_inr` is incremented atomically in the same short transaction as `INSERT INTO usage_ledger ... ON CONFLICT (trace_id) DO NOTHING RETURNING id`.
   - `USD_TO_INR_RATE` defaults to `92.74` (Dec 2026), parsed strictly as finite positive `Decimal`; `cost_inr` is quantized to 6 decimal places.

## Key Environment Variables

| Variable | Default (live) | Mock override |
|---|---|---|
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
