# Tomato AI Platform — Architecture

Describes the **implemented request, redaction, limits, budget reservation, semantic cache, per-model routing/resilience, billing, guardrails, A/B & shadow traffic, async traces with `session_id`, eval runner, M8 refund agent, MCP, and admin flow** (migrations `001`–`021`).

## Request & Enforcement Flow

1. **Auth & team context:** Gateway authenticates `Authorization: Bearer tmt_...` against Postgres (`api_keys` joined with `teams` where `revoked_at IS NULL`) and releases the connection immediately. Admin endpoints (`/api/admin/*`) are gated by `X-Admin-Key` (`ADMIN_API_KEY`, constant-time `hmac.compare_digest`, fail-closed `503` when unset). In production (`EVAL_HOOKS_ENABLED=true`, `TEST_EVAL_ROUTES_ENABLED=false`), only `POST /api/eval/team` and `GET /api/eval/providers` are public.
2. **Pre-flight & enforcement order:**
   - **Per-key RPM (`gateway/app/limits.py`):** Atomic Redis Lua fixed-window counter keyed by `rpm:key:{key_id}:{minute_bucket}` (`429 rate_limit_error` + `Retry-After`). Fails open on `RedisError`.
   - **`blocked_topics` (`gateway/app/limits.py`):** Case-insensitive escaped regex across `user`, `system`, and `developer` roles (`400 content_policy_violation`).
   - **Prompt Registry (`migrations/014_prompt_registry.sql`, `gateway/app/prompts.py`):** Resolves `tomato_prompt` / `X-Tomato-Prompt` via Redis cache (`prompt:ver:{name}`) + Postgres, performs safe `{{var}}` substitution, and strips Tomato-specific fields before upstream calls.
   - **Pre-provider PII & secret redaction (`shared/redaction.py`):** `redact_messages()` runs **before** global eval cap, cache, embeddings, provider calls, and traces across all roles (`content`, `tool` results, JSON-aware `tool_calls[].function.arguments`, `function_call.arguments`), including Indian/Devanagari phone, Aadhaar, and PAN formats while skipping `ORD-`/`TOM-` order IDs and compact timestamps. Any redacted request bypasses cache (`X-Tomato-Cache: BYPASS`).
   - **Global daily eval cap (`migrations/008_eval_caps.sql`):** Eval teams (`is_eval = true`) are capped at `EVAL_DAILY_BUDGET_CAP_INR=500.0` (`429 eval_daily_cap_exceeded`, `X-Should-Retry: false`).
   - **Atomic INR & token budget reservation (`migrations/009_budget_reservations.sql`, `migrations/010_token_budgets.sql`):** Fast-rejects exhausted token budgets, then atomically reserves `(est_cost_inr, est_tokens)` in `teams` (`reserved_inr`, `tokens_reserved`), guaranteed released in `try ... finally` (`_release_once()`) on cache hits, errors, or disconnects, and settled atomically in `_record_usage_ledger`.
   - **Response cache (`migrations/005_response_cache.sql`, `migrations/012_semantic_cache_vector_768.sql`, `gateway/app/cache.py`):** Exact `cache_key` lookup followed by `pgvector` HNSW cosine similarity (`vector(768)`, `>= 0.95`) using `GeminiEmbedder` (`gemini-embedding-001`) or offline `LocalHashEmbedder`.
3. **Routing, A/B, Chaos & Per-Model Resilience (`migrations/003`, `011`, `017`, `gateway/app/routing.py`, `gateway/app/resilience.py`):**
   - Built-in strategies `cheapest`, `fastest` (Redis EWMA), and `best_quality` filter `enabled` capability-matched rows in `provider_models`.
   - Active `ab_experiments` perform deterministic SHA-256 sticky splits (`X-Tomato-User-Id` or `key:{team.key_id}`) on `model="auto"`, setting `X-Tomato-AB-Experiment` and `X-Tomato-AB-Variant`, with `POST /v1/feedback` and `GET /api/admin/ab/experiments/{id}/comparison`.
   - `X-Tomato-Chaos: fail-provider=<name>` (comma-separated supported) skips the named provider(s) for that single request without touching the circuit breaker or consuming a `half_open` probe (unless `CHAOS_AFFECTS_SHARED_CB=true`).
   - Provider compatibility flags: `strip_tool_call_extra_content` (`groq`) and `inject_missing_thought_signature` (`gemini` placeholder `skip_thought_signature_validator` only when missing).
   - Timing headers: `X-Tomato-Queue-Wait-Ms` and `X-Tomato-Overhead-Ms` are tracked separately (`migrations/019_trace_timing_breakdown.sql`).
4. **Output Guardrails & JSON-Schema Repair (`migrations/007`, `013`, `gateway/app/moderation.py`, `gateway/app/schema_validation.py`):**
   - Non-stream `response_format.type == "json_schema"` validates against the schema with up to 1 repair retry (double-call billing via `{trace_id}:repair`).
   - Opt-in per-team output guardrails (`off`, `block` -> `422`, `redact` -> `200`, streaming `block` via rolling window).
5. **Shadow Traffic (`migrations/018_shadow_traffic.sql`):**
   - On non-stream `200` responses matching an active `shadow_configs` rule, schedules a bounded (`asyncio.Semaphore(4)`, `5.0s` timeout) background `asyncio.create_task` call to the candidate model, billing cost to `usage_ledger` (`{trace_id}:shadow`) and recording comparison stats in `shadow_runs` without affecting the primary response.
6. **Async Traces with `session_id` Grouping (`migrations/006`, `019`, `020`, `gateway/app/tracing.py`, `trace_worker/app/main.py`):**
   - Gateway validates optional `X-Tomato-Session-Id` (`[A-Za-z0-9._:-]{1,128}`, malformed ignored), redacts previews before `XADD` onto Redis Streams (`tomato:traces`), and records `queue_wait_ms` and `overhead_ms`.
   - `trace-worker` consumes via `XREADGROUP`, reclaims idle entries via `XAUTOCLAIM`, caps retries at 5, and inserts idempotently into `request_traces` (`ON CONFLICT (trace_id) DO NOTHING`).
   - Admin read APIs: `GET /api/admin/traces` (paginated + filterable incl. `session_id`) and `GET /api/admin/traces/{trace_id}` expose `session_id`, `queue_wait_ms`, `overhead_ms`, and already-redacted `prompt_preview` / `response_preview`.
7. **Eval Runner, M8 Refund Agent & MCP (`migrations/015`, `016`, `021`, `evals/runner.py`, `agent/refund_agent.py`, `mcp_server/server.py`):**
   - Control plane runs matrix evals against `GATEWAY_INTERNAL_URL` (`http://gateway:8000` in Compose, `http://127.0.0.1:8000` in Render's single container via `Dockerfile.render` + `render/supervisor.py`), lists datasets via `GET /api/admin/evals/datasets` (`prompt_matrix.jsonl` mock-only + `prompt_matrix_live.jsonl` live), reports `cost_per_1k_requests` (`Decimal`, 6 dp), uses nearest-rank `50`/`95` percentiles, and marks all-error runs `"failed"`.
   - M8 refund agent (`agent/refund_agent.py`) calls strictly `/v1/chat/completions` with `X-Tomato-Session-Id`, returns strict Pydantic `RefundDecision` (`approve_refund | deny_refund | escalate`, 2dp `amount`, PII-redacted `reason`), enforces transactional DB invariants (`mock_orders`, `mock_refunds`, `mock_escalations`, `TOM-1001`..`TOM-1005` + `ORD-1001`..`ORD-1005`), and is exposed via `GET /api/admin/agent/orders`, `POST /api/admin/agent/orders/reset` (`TOM-*` only), and `POST /api/admin/agent/refund`.
   - `mcp_server` exposes 6 read-only tools over Streamable HTTP (`/mcp`, Bearer-protected) backed by `/api/admin/*` in Docker Compose (not bundled in the Render Free single container).

## Architecture Walkthrough

### 1. Where does the hot path end?
The hot path ends as soon as the gateway returns the HTTP response (or yields `data: [DONE]` for SSE) to the client:
- **On the hot path:** Auth, per-key RPM check, `blocked_topics`, prompt lookup/substitution, PII redaction, budget reservation, cache lookup, upstream provider call (+ retries/fallback/schema repair), output guardrail check, and `usage_ledger` settlement (`settle_stream_once()` runs before yielding `[DONE]`, with Starlette `BackgroundTask` as the disconnect safety net).
- **Off the hot path:** `trace-worker` Postgres writes (gateway only does a fast `XADD` to Redis), `shadow_runs` candidate calls (`asyncio.create_task` after primary `200`), and `eval_runs` matrix jobs (`202 Accepted` background tasks on `control-plane`).

### 2. How does the circuit breaker open and close?
See [docs/DESIGN.md](docs/DESIGN.md) for the full diagram. State is scoped **per `(provider, model)` bucket** (`bucket = "{provider}:{model}"`):
- **429 Cooldown (`rl:{bucket}:cooldown_until`):** Separate from the breaker; clamps upstream `Retry-After` to `1–30s` and never increments `cb:{bucket}:failures`.
- **Open (`cb:{bucket}:*`):** Only `5xx`, timeouts (`504`), and connection errors (`502`) increment `failures`. Reaching `failures >= CB_FAILURE_THRESHOLD` (`2` default live / `3` mock) AND `requests >= CB_MIN_REQUEST_VOLUME` (`2`) opens the breaker with a jittered `open_until`.
- **Half-open probe:** Once `now >= open_until`, an atomic Lua script admits up to `CB_HALF_OPEN_MAX_PROBES` (`1`). Any probe failure re-opens the breaker; `CB_HALF_OPEN_SUCCESS_THRESHOLD` (`2`) consecutive probe successes close it.
- **Exhaustion recovery:** Waits up to `COOLDOWN_WAIT_MAX_SECONDS` (`3.0s`) for the earliest bucket expiry, then probes the least-recently-failed bucket (`cb:{bucket}:last_failure_ts`) once before returning **`503 providers_busy`** with `Retry-After` (`429` is reserved strictly for team RPM/budget limits).
- **Admin health view:** `GET /api/admin/providers/health` reads these exact per-`(provider, model)` keys directly (ignoring legacy `cb:{provider}:*` keys) and returns both a rolled-up provider status (`open > half_open > closed`) and per-model details under `models`.

### 3. How does the cache avoid wrong answers?
Every `response_cache` lookup and store is strictly isolated by:
- **`team_id`:** Teams never share cached responses.
- **`scope_hash`:** SHA-256 of the resolved candidate chain `[(provider, model), ...]`, `requested_model`, `prompt_name:prompt_version`, and all generation parameters (`temperature`, `max_tokens`, `max_completion_tokens`, `top_p`, `stop`, `response_format`, `seed`, `reasoning_effort`, `frequency_penalty`, `presence_penalty`).
- **`embedder_id` & `expires_at`:** Prevents cross-embedder vector collisions and stale TTL hits.
- **Bypass rules:** Streaming (`stream=true`), `tools`/`tool_choice`, `n != 1`, `temperature > 0.2`, PII-redacted requests, fallback responses, active output guardrails, `X-Tomato-Chaos`, and `X-Tomato-Cache-Control: no-cache|no-store` all bypass the cache. Semantic hits require cosine similarity `>= CACHE_SIMILARITY_THRESHOLD` (`0.95`).

### 4. What breaks first at 10x?
1. **Single-team Postgres row-lock contention (`teams` table):** Every request for a team acquires a row lock via `UPDATE teams SET reserved_inr = ...` and `spent_inr = ...` (measured locally at 50 concurrent streams: 1 team overhead `p95=799.23 ms` vs 10 teams `p95=459.02 ms`). At 10x, hot teams queue on that row lock first. (Fix: move hot-path reservations to atomic Redis Lua counters with async Postgres reconciliation.)
2. **Postgres connection pool & `pgvector` HNSW contention:** Synchronous cache/auth/ledger queries across gateway workers share the Postgres pool and `response_cache` HNSW index writes.
3. **Single-instance `trace-worker` & Redis:** One `trace-worker` consumer and single-node Redis Streams will lag under 10x burst trace volume until scaled horizontally as multiple consumer-group workers.
