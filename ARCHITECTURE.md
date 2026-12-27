# Tomato AI Platform — Architecture

Describes the **implemented request, redaction, limits, budget reservation, semantic cache, per-model routing/resilience, billing, guardrails, A/B & shadow traffic, async traces with `session_id`, eval runner, M8 refund agent, MCP, and admin/viewer flow** (migrations `001`–`021`).

## Architecture Diagram

```mermaid
flowchart LR
    Client["Client / Eval Runner / M8 Refund Agent"] -->|HTTPS / HTTP| Caddy["Caddy Reverse Proxy"]
    Caddy -->|/v1/* /health| GW["Gateway (FastAPI, data plane)"]
    Caddy -->|/ /dashboard /admin /api/*| CP["Control Plane (FastAPI)"]
    Caddy -.->|"/mcp* (Compose only)"| MCP["Read-Only MCP Server (Python SDK)"]

    GW -->|Auth, Budgets, Cache, Prompts, A/B, Shadow| PG[("Postgres 16 + pgvector")]
    GW -->|RPM, per-model CB, 429 Cooldown, EWMA, XADD| Redis[("Redis 7 (AOF / KV)")]
    Redis -->|XREADGROUP / XAUTOCLAIM| TW["Trace Worker"]
    TW -->|INSERT ON CONFLICT| PG

    GW -->|OpenAI-compat| Groq["Groq / mock-a"]
    GW -->|OpenAI-compat| Gemini["Gemini / mock-b"]
    GW -.->|embedContent 1000ms timeout| GemEmb["gemini-embedding-001"]
    CP --> PG
    CP --> Redis
    MCP -->|X-Admin-Key / read-only API| CP
```

## Request & Enforcement Flow

1. **Auth & role separation:**
   - Gateway authenticates `Authorization: Bearer tmt_...` against Postgres (`api_keys` joined with `teams` where `revoked_at IS NULL`) and releases the connection immediately.
   - Control plane gates `/api/admin/*` with `X-Admin-Key` (`ADMIN_API_KEY`, constant-time `hmac.compare_digest`, fail-closed `503` when unset). Optional read-only `VIEWER_API_KEY` is accepted **only** on dashboard `GET` routes (metrics, traces, top spend, cache stats, eval runs, prompts, providers health) and returns `403 viewer_read_only` on every write route and non-allowlisted admin route.
   - In production (`EVAL_HOOKS_ENABLED=true`, `TEST_EVAL_ROUTES_ENABLED=false`), only `POST /api/eval/team` and `GET /api/eval/providers` are public.
2. **Pre-flight & enforcement order:**
   - **Structural validation (`gateway/app/main.py`):** Rejects non-string `model`, non-boolean `stream`, and orphan `role: "tool"` / mismatched `tool_call_id` sequences (`400 invalid_tool_message_sequence`) before spending quota.
   - **Per-key RPM (`gateway/app/limits.py`):** Atomic Redis Lua fixed-window counter keyed by `rpm:key:{key_id}:{minute_bucket}` (`429 rate_limit_exceeded` + `Retry-After`). Fails open on `RedisError`.
   - **`blocked_topics` (`gateway/app/limits.py`):** Case-insensitive escaped regex across `user`, `system`, `developer`, **`assistant`** (including `tool_calls[].function.arguments`), and **`tool`** roles (`400 content_policy_violation`).
   - **Prompt Registry (`migrations/014_prompt_registry.sql`, `gateway/app/prompts.py`):** Resolves `tomato_prompt` / `X-Tomato-Prompt` via Redis cache (`prompt:ver:{name}`) + Postgres, performs safe `{{var}}` substitution, and strips Tomato-specific fields before upstream calls.
   - **Pre-provider PII & secret redaction (`shared/redaction.py`):** `redact_messages()` runs **before** eval cap, cache, embeddings, provider calls, and traces across all roles (`content`, `tool` results, JSON-aware `tool_calls[].function.arguments`, `function_call.arguments`), including Indian/Devanagari phone, Aadhaar, and PAN formats while skipping `ORD-`/`TOM-` order IDs and compact timestamps. Any redacted request bypasses cache (`X-Tomato-Cache: BYPASS`).
   - **Global daily eval cap (`migrations/008_eval_caps.sql`):** Eval teams (`is_eval = true`) are capped at `EVAL_DAILY_BUDGET_CAP_INR=500.0` (`429 eval_daily_cap_exceeded`, `X-Should-Retry: false`).
   - **Atomic INR & token budget reservation (`migrations/009_budget_reservations.sql`, `migrations/010_token_budgets.sql`):** Atomically reserves `(est_cost_inr, est_tokens)` in `teams` (`reserved_inr`, `tokens_reserved`), guaranteed released via `_release_once()` on cache hits, errors, or disconnects, and settled atomically in `_record_usage_ledger`.
   - **Response cache (`migrations/005_response_cache.sql`, `migrations/012_semantic_cache_vector_768.sql`, `gateway/app/cache.py`):** Checks exact `cache_key` **first** (zero embedding calls on exact hits), then `pgvector` HNSW cosine similarity (`vector(768)`, `>= 0.95`) using `GeminiEmbedder` (`gemini-embedding-001`, default `EMBEDDING_TIMEOUT_MS=1000`, fail-open to cache miss) or offline `LocalHashEmbedder`. `cache.store()` runs post-response via Starlette `BackgroundTask`.
3. **Routing, A/B, Chaos & Per-Model Resilience (`migrations/003`, `011`, `017`, `gateway/app/routing.py`, `gateway/app/resilience.py`):**
   - Built-in strategies `cheapest`, `fastest` (Redis EWMA), and `best_quality` filter `enabled` capability-matched rows in `provider_models`. When `allow_fallback=true`, remaining configured `(provider, model)` pairs are appended so any `429`/`5xx`/timeout fails over across models and providers.
   - Active `ab_experiments` perform deterministic SHA-256 sticky splits (`X-Tomato-User-Id` or `key:{team.key_id}`) on `model="auto"`, setting `X-Tomato-AB-Experiment` and `X-Tomato-AB-Variant`, with `POST /v1/feedback` and `GET /api/admin/ab/experiments/{id}/comparison`.
   - `X-Tomato-Chaos: fail-provider=<name>` (comma-separated supported) skips named provider(s) without touching circuit breakers or consuming `half_open` probes (unless `CHAOS_AFFECTS_SHARED_CB=true`).
   - Provider compatibility flags: `strip_tool_call_extra_content` (`groq`) and `inject_missing_thought_signature` (defaults `True` in `shared/providers.py`, scoped to Gemini targets only, injects `skip_thought_signature_validator` when missing without overwriting real signatures).
   - Timing headers: `X-Tomato-Queue-Wait-Ms`, `X-Tomato-Overhead-Ms`, and `X-Tomato-Phase-Ms` (`auth`, `rl`, `redact`, `reserve`, `cache`, `post`).
4. **Output Guardrails & JSON-Schema Repair (`migrations/007`, `013`, `gateway/app/moderation.py`, `gateway/app/schema_validation.py`):**
   - Non-stream `response_format.type == "json_schema"` validates against the schema with up to 1 repair retry (double-call billing via `{trace_id}:repair`).
   - Opt-in per-team output guardrails (`off`, `block` → `422`, `redact` → `200`, streaming `block` via rolling window).
5. **Shadow Traffic (`migrations/018_shadow_traffic.sql`):**
   - On non-stream `200` responses matching an active `shadow_configs` rule, schedules a bounded (`asyncio.Semaphore(4)`, `5.0s` timeout) background `asyncio.create_task` call to the candidate model, billing cost to `usage_ledger` (`{trace_id}:shadow`) and recording comparison stats in `shadow_runs` without affecting the primary response.
6. **Async Traces with `session_id` Grouping (`migrations/006`, `019`, `020`, `gateway/app/tracing.py`, `trace_worker/app/main.py`):**
   - Gateway validates optional `X-Tomato-Session-Id` (`[A-Za-z0-9._:-]{1,128}`), redacts previews before `XADD` onto Redis Streams (`tomato:traces`), and records `queue_wait_ms` and `overhead_ms`.
   - `trace-worker` consumes via `XREADGROUP`, reclaims idle entries via `XAUTOCLAIM`, caps retries at 5, and inserts idempotently into `request_traces` (`ON CONFLICT (trace_id) DO NOTHING`).
   - Admin read APIs (`GET /api/admin/traces`, `GET /api/admin/traces/{trace_id}`) apply defense-in-depth `redact_text()` on read.
7. **Eval Runner, M8 Refund Agent & MCP (`migrations/015`, `016`, `021`, `evals/runner.py`, `agent/refund_agent.py`, `mcp_server/server.py`):**
   - Control plane runs matrix evals against `GATEWAY_INTERNAL_URL`, excludes cells with 0 non-error cases from `fastest_p95`/`lowest_cost`/`best_accuracy`, flags `cells_with_errors`, retries transient `429`/`503` cases with backoff, and reports `cost_per_1k_requests` (`Decimal`, 6 dp).
   - M8 refund agent (`agent/refund_agent.py`) calls strictly `/v1/chat/completions` with `X-Tomato-Session-Id`, enforces strict Pydantic `RefundDecision`, and persists idempotent outcomes across `mock_orders`, `mock_refunds`, and `mock_escalations`.
   - `mcp_server` exposes 6 read-only tools over Streamable HTTP (`/mcp`, Compose) or `stdio` (run locally against Render).

## Data Model (Migrations `001`–`021`)

All migrations run idempotently on startup via `shared/migrate.py` under transaction-scoped `pg_advisory_xact_lock` (compatible with Neon PgBouncer transaction pooling).

| Table | Key Columns & Types | Relationships & Constraints | Indexes That Matter |
| :--- | :--- | :--- | :--- |
| `teams` (`001`, `003`, `004`, `007`–`010`) | `id BIGSERIAL PK`, `rpm INT`, `budget_inr NUMERIC(12,2)`, `spent_inr NUMERIC`, `reserved_inr NUMERIC`, `token_budget BIGINT`, `tokens_used BIGINT`, `tokens_reserved BIGINT`, `blocked_topics TEXT[]`, `routing_policy TEXT`, `output_guardrail_mode TEXT`, `is_eval BOOLEAN` | `FK routing_policy -> routing_policies(name)`; `CHECK output_guardrail_mode IN ('off','block','redact')`; `CHECK token_budget/tokens_used/tokens_reserved >= 0` | PK `(id)` (row-locked on atomic reserve/settle) |
| `api_keys` (`001`, `010`) | `id BIGSERIAL PK`, `team_id BIGINT`, `key_prefix TEXT`, `key_hash TEXT`, `label TEXT`, `revoked_at TIMESTAMPTZ` | `FK team_id -> teams(id) ON DELETE CASCADE`; `UNIQUE (key_hash)` | Partial `idx_api_keys_hash_active (key_hash) WHERE revoked_at IS NULL` |
| `provider_models` (`002`, `011`) | `id BIGSERIAL PK`, `provider TEXT`, `model_id TEXT`, `input_usd_per_1m`, `output_usd_per_1m`, `quality_tier INT`, `latency_prior_ms INT`, `enabled BOOLEAN` | `UNIQUE (provider, model_id)`; `CHECK quality_tier BETWEEN 1 AND 100`; `CHECK latency_prior_ms > 0` | Unique `(provider, model_id)` |
| `routing_policies` (`003`, `011`) | `name TEXT PK`, `strategy TEXT`, `candidates JSONB` | `CHECK strategy IN ('manual','cheapest','fastest','best_quality')` | PK `(name)` |
| `usage_ledger` (`004`) | `id BIGSERIAL PK`, `trace_id TEXT`, `team_id BIGINT`, `provider`, `model_id`, `prompt_tokens`, `visible_completion_tokens`, `reasoning_tokens`, `billable_output_tokens`, `cost_usd`, `cost_inr NUMERIC(14,6)` | `UNIQUE (trace_id)` (prevents double-billing); `FK team_id -> teams(id) ON DELETE CASCADE` | `idx_usage_ledger_team_created (team_id, created_at DESC)` |
| `response_cache` (`005`, `012`) | `id BIGSERIAL PK`, `team_id BIGINT`, `scope_hash TEXT`, `embedder_id TEXT`, `cache_key TEXT`, `embedding vector(768)`, `response_body JSONB`, `hit_count INT`, `expires_at TIMESTAMPTZ` | `UNIQUE (team_id, cache_key)`; `FK team_id -> teams(id) ON DELETE CASCADE` | `idx_response_cache_exact (team_id, scope_hash, embedder_id, cache_key, expires_at)`; `idx_response_cache_semantic_hnsw` (`hnsw vector_cosine_ops`) |
| `request_traces` (`006`, `011`, `013`, `014`, `017`, `019`, `020`) | `id BIGSERIAL PK`, `trace_id TEXT`, `session_id TEXT`, `team_id BIGINT`, `status_code`, `outcome`, `policy_name`, `prompt_name`, `prompt_version`, `cache_status`, `fallback_used`, `schema_repair_attempted`, `schema_repaired`, `latency_ms`, `queue_wait_ms`, `overhead_ms`, `cost_inr NUMERIC(14,6)`, `prompt_preview`, `response_preview`, `redacted_counts JSONB`, `ab_experiment_id`, `ab_variant` | `UNIQUE (trace_id)`; `FK team_id -> teams(id) ON DELETE SET NULL` | `idx_request_traces_team_created`; `idx_request_traces_created_cache_status`; `idx_request_traces_session_id` |
| `prompts` & `prompt_versions` (`014`) | `prompts(name PK, ...)`; `prompt_versions(id PK, prompt_name, version INT, template TEXT)` | `FK prompt_name -> prompts(name) ON DELETE CASCADE`; `UNIQUE (prompt_name, version)`; `CHECK version >= 1` | `idx_prompt_versions_name_version` |
| `eval_runs` (`015`) | `id TEXT PK`, `status TEXT`, `summary JSONB`, `results JSONB`, `error TEXT` | `CHECK status IN ('queued','running','completed','failed')` | `idx_eval_runs_created_at` |
| `mock_orders`, `mock_refunds`, `mock_escalations` (`016`, `021`) | `mock_orders(order_id PK, amount_inr NUMERIC(12,2), status, ...)`; `mock_refunds(id PK, order_id UNIQUE FK, amount_inr)`; `mock_escalations(id PK, order_id UNIQUE FK)` | `CHECK amount_inr >= 0`; `UNIQUE (order_id)` prevents duplicate refunds/escalations | PK `(order_id)` + unique `(order_id)` FKs |
| `ab_experiments` & `ab_feedback` (`017`) | `ab_experiments(id PK, name UNIQUE, team_id FK, weight_a, weight_b)`; `ab_feedback(id PK, trace_id UNIQUE, team_id FK, experiment_id FK, variant, score)` | `CHECK weight_a/b BETWEEN 0 AND 100`; `CHECK variant IN ('A','B')`; `CHECK score BETWEEN -1 AND 5` | Unique `(name)` and `(trace_id)` |
| `shadow_configs` & `shadow_runs` (`018`) | `shadow_configs(id PK, team_id FK, sample_rate NUMERIC(5,4))`; `shadow_runs(id PK, trace_id UNIQUE, team_id FK, ...)` | `CHECK sample_rate BETWEEN 0 AND 1`; `UNIQUE (trace_id)` | Unique `(trace_id)` |

## Trade-Offs

| Decision | What We Chose | What We Gave Up |
| :--- | :--- | :--- |
| **Postgres-authoritative budgets** | Atomic `UPDATE teams` reserve/settle inside Postgres (`UNIQUE trace_id` in `usage_ledger`) | Hot single-team throughput: row locks serialize concurrent requests on the same team row (`reserve` dominates under 50 concurrent streams). |
| **No in-process auth cache** | Live Postgres lookup on every request (`~5–9 ms` uncontended) | Extra DB round-trip under heavy single-worker concurrency, in exchange for immediate revocation and zero cross-process staleness between `control-plane` and `gateway`. |
| **Redis fail-open / Postgres fail-closed** | RPM, CB, cooldown, EWMA, and trace queue fail open on `RedisError` | Temporary loss of rate limiting/breaker memory during a Render Free KV wipe, in exchange for uninterrupted serving when Redis blips. |
| **Pre-cache redaction + `BYPASS` on PII** | Redact all messages/tool args before embedding/cache/provider, and never cache redacted requests | Lower cache hit rate on PII-heavy traffic, in exchange for zero PII stored in `response_cache` or sent to embedding APIs. |
| **Gemini semantic cache (`1000 ms` timeout, `0.95` cosine)** | Exact-match SQL first (no embedding call), `1000 ms` fail-open embedding timeout, `BackgroundTask` store post-response | Cold cache-miss latency pays `~340–485 ms` for the external `gemini-embedding-001` call; strict `0.95` threshold misses looser paraphrases to avoid wrong answers. |
| **Single-container Render Free deploy** | Caddy + Gateway (`1` worker) + Control Plane + Trace Worker in one 512 MB container | No horizontal scaling and no bundled `/mcp` endpoint on Render Free (MCP runs locally/Compose), in exchange for zero-cost 24/7 public hosting. |
| **Cache complete fallback / `reasoning_retry` answers** | Store `finish_reason="stop"`, non-empty, non-tool responses even after fallback/retry | Slight chance of serving a secondary model's phrasing for TTL, in exchange for avoiding `0%` cache hit rate during free-tier `429` fallbacks. |

## Architecture Walkthrough

### 1. Where does the hot path end?
The hot path ends as soon as the gateway returns the HTTP response (or yields `data: [DONE]` for SSE):
- **On the hot path:** Auth, structural/orphan-tool validation, per-key RPM check, `blocked_topics` (all roles incl. `assistant`/`tool`), prompt lookup/substitution, PII redaction, atomic budget reservation, exact-first cache lookup (`1000 ms` fail-open embedding on miss), upstream call (+ retries/fallback/reasoning retry/schema repair), output guardrail check, and `usage_ledger` settlement (`settle_stream_once()` before `[DONE]` for streams).
- **Off the hot path:** Post-response `BackgroundTask(cache.store, ...)`, `trace-worker` Postgres writes via Redis Streams (`XADD`), `shadow_runs` candidate calls (`asyncio.create_task`), and `eval_runs` matrix jobs (`202 Accepted` on `control-plane`).

### 2. How does the circuit breaker open and close?
See [docs/DESIGN.md](docs/DESIGN.md) for the full state machine diagram. State is scoped **per `(provider, model)` bucket**:
- **429 Cooldown (`rl:{bucket}:cooldown_until`):** Separate from the breaker; clamps upstream `Retry-After` to `1–30s` and never increments `cb:{bucket}:failures`.
- **Open (`cb:{bucket}:*`):** Only `5xx`, timeouts (`504`), and connection errors (`502`) increment `failures`. Reaching `failures >= CB_FAILURE_THRESHOLD` (`2` live / `3` mock) AND `requests >= CB_MIN_REQUEST_VOLUME` (`2`) opens the breaker with a jittered `open_until`.
- **Half-open probe:** Once `now >= open_until`, an atomic Lua script admits `CB_HALF_OPEN_MAX_PROBES` (`1`). Any probe failure re-opens; `CB_HALF_OPEN_SUCCESS_THRESHOLD` (`2`) consecutive probe successes close it.
- **Exhaustion recovery:** Bounded wait (`COOLDOWN_WAIT_MAX_SECONDS=3.0s`), then 1 LRF probe before returning `503 providers_busy` with `Retry-After`.

### 3. How does the cache avoid wrong answers?
Every `response_cache` lookup/store is isolated by `team_id`, `scope_hash` (candidate chain, requested model, prompt hash, generation params, and `extract_entity_tokens()` IDs/numbers), `embedder_id`, and `expires_at`. Streaming, `tools`/`tool_choice`, `n != 1`, **`temperature > 0`**, PII-redacted requests, active output guardrails, schema-repaired responses, `X-Tomato-Chaos`, and `X-Mock-Fail-Map` all bypass the cache. Only complete `finish_reason == "stop"` non-empty responses are stored (including complete fallback and `reasoning_retry` answers). Semantic hits require cosine similarity `>= CACHE_SIMILARITY_THRESHOLD` (`0.95`).

### 4. What breaks first at 10x?
1. **Single-team Postgres row-lock contention & pool saturation (`teams` table):** Measured locally with `GATEWAY_WORKERS=1`, `asyncpg` `max_size=10`, 50 concurrent streams, 100 requests: server overhead `p95=2375.0 ms` (1 team, `reserve p95=1378.05 ms`) vs `p95=1657.0 ms` (10 teams, `reserve p95=876.78 ms`, **−36.4%**). Uncontended live Render overhead is **`28–46 ms`**. At 10×, hot teams queue on `UPDATE teams` row locks and sequential DB round-trips first.
2. **External embedding API latency on cold misses:** `gemini-embedding-001` adds `~340–485 ms` on cache misses (bounded at `EMBEDDING_TIMEOUT_MS=1000`, fail-open).
3. **Single-instance `trace-worker` & ephemeral Redis:** One consumer group worker and Render Free 25 MB Redis lag/evict under 10× bursts until scaled horizontally with persistent Redis.
