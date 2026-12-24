# Tomato AI Platform — Architecture

Describes the **implemented request, redaction, limits, budget reservation, semantic cache, routing, billing, guardrails, A/B & shadow traffic, async traces, MCP, and admin flow** (migrations `001`–`018`).

## Request & Enforcement Flow

1. **Auth & team context:** Gateway authenticates `Authorization: Bearer tmt_...` against Postgres (`api_keys` joined with `teams` where `revoked_at IS NULL`) and releases the connection immediately. Admin endpoints (`/api/admin/*`) are gated by `X-Admin-Key` (`ADMIN_API_KEY`, constant-time `hmac.compare_digest`, fail-closed `503` when unset). In production (`EVAL_HOOKS_ENABLED=true`, `TEST_EVAL_ROUTES_ENABLED=false`), only `POST /api/eval/team` and `GET /api/eval/providers` are public.
2. **Pre-flight & enforcement order:**
   - **Per-key RPM (`gateway/app/limits.py`):** Atomic Redis Lua fixed-window counter keyed by `rpm:key:{key_id}:{minute_bucket}` (`429 rate_limit_error` + `Retry-After`). Fails open on `RedisError`.
   - **`blocked_topics` (`gateway/app/limits.py`):** Case-insensitive escaped regex across `user`, `system`, and `developer` roles (`400 content_policy_violation`).
   - **Prompt Registry (`migrations/014_prompt_registry.sql`, `gateway/app/prompts.py`):** Resolves `tomato_prompt` / `X-Tomato-Prompt` via Redis cache (`prompt:ver:{name}`) + Postgres, performs safe `{{var}}` substitution, and strips Tomato-specific fields before upstream calls.
   - **Pre-provider PII & secret redaction (`shared/redaction.py`):** `redact_messages()` runs **before** global eval cap, cache, embeddings, provider calls, and traces across all roles (`content`, `tool` results, JSON-aware `tool_calls[].function.arguments`, `function_call.arguments`), including Indian/Devanagari phone, Aadhaar, and PAN formats while skipping `ORD-` order IDs and compact timestamps. Any redacted request bypasses cache (`X-Tomato-Cache: BYPASS`).
   - **Global daily eval cap (`migrations/008_eval_caps.sql`):** Eval teams (`is_eval = true`) are capped at `EVAL_DAILY_BUDGET_CAP_INR=500.0` (`429 eval_daily_cap_exceeded`, `X-Should-Retry: false`).
   - **Atomic INR & token budget reservation (`migrations/009_budget_reservations.sql`, `migrations/010_token_budgets.sql`):** Fast-rejects exhausted token budgets, then atomically reserves `(est_cost_inr, est_tokens)` in `teams` (`reserved_inr`, `tokens_reserved`), guaranteed released in `try ... finally` (`_release_once()`) on cache hits, errors, or disconnects, and settled atomically in `_record_usage_ledger`.
   - **Response cache (`migrations/005_response_cache.sql`, `migrations/012_semantic_cache_vector_768.sql`, `gateway/app/cache.py`):** Exact `cache_key` lookup followed by `pgvector` HNSW cosine similarity (`vector(768)`, `>= 0.95`) using `GeminiEmbedder` (`gemini-embedding-001`) or offline `LocalHashEmbedder`.
3. **Routing, A/B, Chaos & Resilience (`migrations/003`, `011`, `017`, `gateway/app/routing.py`, `gateway/app/resilience.py`):**
   - Built-in strategies `cheapest`, `fastest` (Redis EWMA), and `best_quality` filter `enabled` capability-matched rows in `provider_models`.
   - Active `ab_experiments` perform deterministic SHA-256 sticky splits (`X-Tomato-User-Id` or `key_prefix`) on `model="auto"`, setting `X-Tomato-AB-Experiment` and `X-Tomato-AB-Variant`, with `POST /v1/feedback` and `/api/admin/ab/experiments/{id}/comparison`.
   - `X-Tomato-Chaos: fail-provider=<name>` skips the named provider for that single request without touching the circuit breaker or consuming a `half_open` probe.
   - Provider compatibility flags: `strip_tool_call_extra_content` (`groq`) and `inject_missing_thought_signature` (`gemini` placeholder `skip_thought_signature_validator` only when missing).
4. **Output Guardrails & JSON-Schema Repair (`migrations/007`, `013`, `gateway/app/moderation.py`, `gateway/app/schema_validation.py`):**
   - Non-stream `response_format.type == "json_schema"` validates against the schema with up to 1 repair retry (double-call billing via `{trace_id}:repair`).
   - Opt-in per-team output guardrails (`off`, `block` -> `422`, `redact` -> `200`, streaming `block` via rolling window).
5. **Shadow Traffic (`migrations/018_shadow_traffic.sql`):**
   - On non-stream `200` responses matching an active `shadow_configs` rule, schedules a bounded (`asyncio.Semaphore(4)`, `5.0s` timeout) background `asyncio.create_task` call to the candidate model, billing cost to `usage_ledger` (`{trace_id}:shadow`) and recording comparison stats in `shadow_runs` without affecting the primary response.
6. **Async Traces & MCP (`migrations/006_request_traces.sql`, `trace_worker/app/main.py`, `mcp_server/server.py`):**
   - Gateway redacts previews before `XADD` onto Redis Streams (`tomato:traces`). `trace-worker` consumes via `XREADGROUP`, reclaims idle entries via `XAUTOCLAIM`, caps retries at 5, and inserts idempotently into `request_traces`.
   - `mcp_server` exposes 6 read-only tools over Streamable HTTP (`/mcp`, Bearer-protected) backed by `/api/admin/*`.

## Architecture Walkthrough

### 1. Where does the hot path end?
The hot path ends as soon as the gateway returns the HTTP response (or yields `data: [DONE]` for SSE) to the client:
- **On the hot path:** Auth, per-key RPM check, `blocked_topics`, prompt lookup/substitution, PII redaction, budget reservation, cache lookup, upstream provider call (+ retries/fallback/schema repair), output guardrail check, and `usage_ledger` settlement (`settle_stream_once()` runs before yielding `[DONE]`, with Starlette `BackgroundTask` as the disconnect safety net).
- **Off the hot path:** `trace-worker` Postgres writes (gateway only does a fast `XADD` to Redis), `shadow_runs` candidate calls (`asyncio.create_task` after primary `200`), and `eval_runs` matrix jobs (`202 Accepted` background tasks on `control-plane`).

### 2. How does the circuit breaker open and close?
Each provider has independent Redis state (`cb:{name}:state`, `failures`, `open_until`, `probe`):
- **Open:** Consecutive `5xx`, timeout, or network failures increment `cb:{name}:failures`. Reaching `CB_FAILURE_THRESHOLD` (`3`) atomically sets `state = "open"` and `open_until = now + CB_RECOVERY_TIMEOUT_SECONDS` (`30s` live / `2s` mock). While `open`, requests skip the provider immediately.
- **Half-open probe:** Once `now >= open_until`, an atomic Redis Lua script acquires `cb:{name}:probe` (`SET NX EX CB_PROBE_TTL_SECONDS`) for **one** probe request (`is_probe=True`); concurrent requests continue skipping.
- **Close / Re-open:** If the probe succeeds (`200`), `record_success(..., is_probe=True)` resets `state = "closed"` and `failures = 0`. If the probe fails, it re-opens the breaker. `4xx` client errors and `X-Tomato-Chaos` skips never trip the breaker or consume the probe lock (`release_probe` frees it on `4xx`). HTTP `429` uses a separate `rl:{name}:cooldown_until` key.

### 3. How does the cache avoid wrong answers?
Every `response_cache` lookup and store is strictly isolated by:
- **`team_id`:** Teams never share cached responses.
- **`scope_hash`:** SHA-256 of the resolved candidate chain `[(provider, model), ...]`, `requested_model`, `prompt_name:prompt_version`, and all generation parameters (`temperature`, `max_tokens`, `max_completion_tokens`, `top_p`, `stop`, `response_format`, `seed`, `reasoning_effort`, `frequency_penalty`, `presence_penalty`).
- **`embedder_id` & `expires_at`:** Prevents cross-embedder vector collisions and stale TTL hits.
- **Bypass rules:** Streaming (`stream=true`), `tools`/`tool_choice`, `n != 1`, `temperature > 0.2`, PII-redacted requests, fallback responses, active output guardrails, `X-Tomato-Chaos`, and `X-Tomato-Cache-Control: no-cache|no-store` all bypass the cache. Semantic hits require cosine similarity `>= CACHE_SIMILARITY_THRESHOLD` (`0.95`).

### 4. What breaks first at 10x?
1. **Single-team Postgres row-lock contention (`teams` table):** Every request for a team acquires a row lock via `UPDATE teams SET reserved_inr = ...` and `spent_inr = ...`, which already pushed 50-concurrent-stream single-team overhead `p95` to `1482.70 ms`. At 10x, hot teams will queue on that row lock first. (Fix: move hot-path reservations to atomic Redis Lua counters with async Postgres reconciliation.)
2. **Postgres connection pool & `pgvector` HNSW contention:** Synchronous cache/auth/ledger queries across 4+ gateway workers share the Postgres pool and `response_cache` HNSW index writes.
3. **Single-instance `trace-worker` & Redis:** One `trace-worker` consumer and single-node Redis Streams will lag under 10x burst trace volume until scaled horizontally as multiple consumer-group workers.
