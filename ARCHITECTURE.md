# Tomato AI Platform — Architecture

Describes the **current implemented request, redaction, limits, INR + token budget reservation, cache, built-in routing policies, billing, output guardrails, async traces, resilience, and admin key lifecycle flow** (migrations `001`–`011`). Features still pending (Steps 4–9: real embedding model, runtime cache hit-rate metric endpoint, JSON-schema validation/repair retry, prompt registry, observability dashboard, refund reference agent, load tests, and shadow traffic) are intentionally omitted here.

## Request & Enforcement Flow

1. **Auth & team context:** Gateway authenticates the Bearer key directly against Postgres (`api_keys` joined with `teams`: `ak.revoked_at IS NULL`, `key_id`, `team_id`, `routing_policy`, `rpm`, `budget_inr`, `spent_inr`, `token_budget`, `tokens_used`, `tokens_reserved`, `blocked_topics`, `output_guardrail_mode`, `blocked_output_topics`, `redact_output_secrets`, `is_eval`) and releases the DB connection immediately. Admin key lifecycle endpoints (`/api/admin/teams/{team_id}/keys*`, `migrations/010_token_budgets.sql`) are gated independently of `EVAL_HOOKS_ENABLED` via `X-Admin-Key` (`ADMIN_API_KEY`, constant-time `hmac.compare_digest`, fail-closed `503` when unset).
2. **Pre-flight checks (order: `per-key RPM -> blocked_topics -> pre-provider PII redaction -> global daily eval cap -> zero token-budget fast-path -> policy resolve -> atomic ₹ + token reservation -> cache`):**
   - **Per-key RPM (`gateway/app/limits.py`):** Atomic Redis Lua fixed-window counter keyed by API key (`rpm:key:{key_id}:{minute_bucket}`, `EX 65`). Counts cache hits too. Rejects with `429 rate_limit_error` + `Retry-After: max(1, ttl)`. Fails open on `RedisError`.
   - **`blocked_topics` (`gateway/app/limits.py`):** Case-insensitive escaped regex across `role == "user"` messages only (runs on unredacted text before redaction); rejects with `400 content_policy_violation`. Never logs prompt text.
   - **Pre-provider PII & secret redaction (`shared/redaction.py`):** `redact_messages()` runs **before** global daily cap, cache, embeddings, provider calls, and traces. Covers all message roles (`content` strings, `type == "text"` parts, `tool` results, JSON-aware `tool_calls[].function.arguments`, and `function_call.arguments`), including Indian phone formats (`98765 43210`, `+91 98765-43210`, `098765 43210`) and integer JSON phone values while skipping `ORD-` order IDs. Strict order: Bearer tokens → prefixed API keys → emails → SSN → PAN → Luhn-valid credit cards → Aadhaar-like → phone numbers. Any request where redaction fired bypasses cache (`X-Tomato-Cache: BYPASS`).
   - **Global daily eval cap (`migrations/008_eval_caps.sql`, `control_plane/app/main.py`, `gateway/app/main.py`):** `POST /api/eval/team` marks teams `is_eval = true`, returns HTTP `200`, applies defaults when omitted (`EVAL_TEAM_DEFAULT_RPM=30`, `EVAL_TEAM_DEFAULT_BUDGET_INR=10.0`), rejects values above `EVAL_TEAM_MAX_RPM=120` / `EVAL_TEAM_MAX_BUDGET_INR=100.0` with `422` (without echoing `input`), and rejects both team creation and every gateway request from eval teams with `429 eval_daily_cap_exceeded` (`X-Should-Retry: false`) once today's eval spend (+ active eval `reserved_inr` in gateway) hits `EVAL_DAILY_BUDGET_CAP_INR=500.0`.
   - **Atomic ₹ & token budget reservation (`migrations/009_budget_reservations.sql`, `migrations/010_token_budgets.sql`, `gateway/app/main.py`):** When `token_budget is not None` and `tokens_used + tokens_reserved >= token_budget`, gateway fast-rejects with `429 token_budget_exceeded` (`X-Should-Retry: false`). Otherwise when `budget_inr is not None` or `token_budget is not None`, gateway estimates `(est_cost_inr, est_tokens)` from prompt length + `max_completion_tokens`/`max_tokens` (or default `128`) and reserves **both** `reserved_inr` and `tokens_reserved` in a single atomic `UPDATE teams` guarded by outer `try ... finally` (`_release_once()`). Rejects with `429 insufficient_quota` (`code="budget_exceeded"` or `"token_budget_exceeded"`, `X-Should-Retry: false`). Released on cache hits, non-dict `200` bodies, upstream `client_error`, all-candidates-failed, and disconnects; settled atomically alongside `spent_inr` and `tokens_used` (including hidden reasoning tokens) inside `_record_usage_ledger`.
   - **Response cache (`gateway/app/cache.py`, `migrations/005_response_cache.sql`, `migrations/012_semantic_cache_vector_768.sql`):**
     - Non-streaming only; skips `tools`, `tool_choice`, `n != 1`, `temperature > 0.2`, `x-mock-fail-map` (when `ALLOW_MOCK_HEADERS=true`), fallback responses, active output guardrails, `X-Tomato-Chaos`, and PII-redacted requests.
     - Strictly scoped by `team_id`, `scope_hash` (resolved candidate chain + `requested_model` + generation params), `embedder_id`, and `expires_at > NOW()`.
     - Exact `cache_key` lookup first, then `pgvector` HNSW cosine similarity (`vector(768)`, `>= CACHE_SIMILARITY_THRESHOLD`) using pluggable `EmbeddingProvider` (`EMBEDDING_PROVIDER=gemini` uses `GeminiEmbedder` via `gemini-embedding-001` 768d with `x-goog-api-key` header auth and manual L2 normalization; `EMBEDDING_PROVIDER=local_hash` uses offline `LocalHashEmbedder(dim=768)` over all message roles including `system`; returns `None` for zero-norm inputs or embedder failures).
     - Honors `X-Tomato-Cache-Control: no-cache|no-store` (strict -> `400` on unknown values) and standard `Cache-Control` bypass tokens (`X-Tomato-Cache: BYPASS`). Fails open on cache errors.
     - Runtime hit-rate metrics are exposed by `GET /api/admin/cache/stats` (gated by `X-Admin-Key`) and `GET /api/eval/cache/stats` (gated by `EVAL_HOOKS_ENABLED`), aggregating `request_traces` + active `response_cache` rows.
3. **Resilience, built-in routing strategies, chaos & provider quirks (`migrations/011_routing_policies_and_trace_route.sql`, `gateway/app/routing.py`, `gateway/app/resilience.py`, `gateway/app/adapters/openai_compat.py`):**
   - Built-in policies `cheapest`, `fastest`, and `best_quality` (with `"best quality"` / `"best-quality"` alias normalization) dynamically rank `enabled` `provider_models` rows matching required capabilities (`supports_stream`, `supports_tools`, `supports_json`), returning `400 no_capable_model` if none match:
     * `cheapest`: sorts by `(blended_cost, output_usd_per_1m, latency_prior_ms, provider, model_id)` where `blended_cost = input_usd_per_1m + output_usd_per_1m`.
     * `fastest`: sorts by `(effective_latency_ms, blended_cost, provider, model_id)` using Redis EWMA (`lat:ewma:{provider}:{model_id}`, `LATENCY_EWMA_ALPHA=0.3`, `LATENCY_EWMA_TTL_SECONDS=86400`) when `count >= FASTEST_MIN_SAMPLES` (`3`), failing open to `latency_prior_ms` on cold start or `RedisError`.
     * `best_quality`: sorts by `(-quality_tier, blended_cost, latency_prior_ms, provider, model_id)`.
   - Policy candidate chain, explicit model pinning, `X-Tomato-Allow-Fallback`, jittered backoff retries, total deadline, Redis circuit breaker (atomic `half_open` probe lock), and separate `429` cooldown.
   - `X-Tomato-Chaos: fail-provider=<name>` is always active (not gated by `ALLOW_MOCK_HEADERS`), applies to a single request, skips cache, runs before `cb.allow_request()` so it never trips the breaker or consumes a `half_open` probe, and appends other configured providers if all policy candidates are skipped and fallback is allowed.
   - `strip_tool_call_extra_content` (`groq`: `true`) strips `extra_content`/`thought_signature` on a shallow copy without mutating the request payload. `inject_missing_thought_signature` (`gemini`: `true`) injects `extra_content.google.thought_signature = "skip_thought_signature_validator"` only when missing/blank, never overwriting a real signature.
4. **Billing & usage ledger (`migrations/004_usage_ledger.sql`, `shared/pricing.py`):** Injects upstream `stream_options.include_usage=true` (unless stripped), hides usage chunks from clients who didn't ask, persists deduped ledger rows (`UNIQUE (trace_id)`), increments `teams.spent_inr`, and releases `teams.reserved_inr` in the same DB transaction. Non-streaming settles before returning; streaming calls `settle_stream_once()` before yielding `data: [DONE]` with Starlette `BackgroundTask` as the idempotent safety net for disconnects/errors. Returns `(prompt_tokens, billable_output_tokens, cost_inr)` for trace reuse.
5. **Async traces (`gateway/app/tracing.py`, `trace_worker/app/main.py`, `migrations/006_request_traces.sql`, `migrations/011_routing_policies_and_trace_route.sql`):**
   - Gateway redacts previews before `XADD` into Redis Streams (`MAXLEN ~`), includes `policy_name` on every trace (exposed via `GET /api/eval/traces`), and merges `input_redacted_counts` + output redaction counts. Redact first, then truncate previews to `TRACES_PREVIEW_MAX_CHARS=240` (or `NULL` when `TRACES_INCLUDE_PREVIEWS=false`). Streaming buffers at most `2048` chars of text deltas.
   - Dedicated `trace-worker` creates the consumer group at `id='0'`, drains pending entries on startup, periodically reclaims idle entries via `XAUTOCLAIM`, caps deliveries at `5` via `XPENDING`, recreates groups on `NOGROUP`, safely `XACK`s poison pills, and inserts idempotently with `ON CONFLICT (trace_id) DO NOTHING`.
   - Previews and raw messages are **never** logged to container logs.
6. **Automated Eval Runner (`evals/runner.py`):**
   - Standalone HTTP-only CLI talking strictly to Caddy (`python -m evals.runner`). Defaults to `--mode mock`; `--mode live` requires `--confirm-live`, skips `mock_only` cases, and strips `x-mock-*` headers.
   - Creates one isolated team/key per case when eval hooks are enabled; resets circuit breakers once at startup (and after fallback cases) in mock mode without wiping `request_traces`/`response_cache` unless `--reset-state` is passed.
   - Writes redacted JSON + Markdown reports to `evals/reports/` (gitignored), uses `Decimal` for cost accounting and nearest-rank `p50`/`p95` latency, computes `pass_rate = passed / executed`, and enforces threshold exit codes (`0` vs `1`). Datasets: `stage6a_core.jsonl` and `stage6b_guardrails.jsonl`.
   - All 8 mock-mode Compose containers define healthchecks (`caddy` probes `127.0.0.1:2019/config/`; `trace-worker` checks `/tmp/trace_worker_heartbeat` mtime `< 30s`, updated strictly after successful Redis operations).
7. **Output Guardrails & Pluggable Moderation (`migrations/007_output_guardrails.sql`, `gateway/app/moderation.py`):**
   - Opt-in per team (`output_guardrail_mode`: `'off'` default | `'block'` | `'redact'`, `blocked_output_topics`, `redact_output_secrets`). When active, cache lookup and store are bypassed (`X-Tomato-Cache: BYPASS`).
   - Non-stream runs **after** `_record_usage_ledger(...)` so consumed upstream tokens are always billed. `block` returns HTTP `422` (`output_policy_violation`, `X-Tomato-Guardrail: BLOCKED`, `trace.outcome="output_blocked"`). `redact` mutates `content` only (`X-Tomato-Guardrail: REDACTED`); any violation in `tool_calls[].function.arguments` blocks with `422` instead of mutating JSON.
   - Streaming rejects `mode="redact"` up front with `422` (`output_guardrail_stream_unsupported`). Streaming `mode="block"` keeps SSE unbuffered (`X-Tomato-Guardrail: STREAM_ACTIVE`) using a bounded rolling window (`max(256, max_topic_len + 128)`) checked before yielding each chunk; earlier flushed bytes cannot be unsent. On trigger, emits an `output_policy_violation` SSE error without `data: [DONE]` and logs `outcome="output_blocked"`.
   - `OUTPUT_GUARDRAIL_FAIL_MODE` defaults to `open` (`X-Tomato-Guardrail: ERROR_OPEN`, logs exception class only) or `closed` (`503 moderation_unavailable`).

## Key Environment Variables

| Variable | Default (live) | Mock override |
|---|---|---|
| `EVAL_HOOKS_ENABLED` | `false` (`true` in `.env.example`) | inherited |
| `EVAL_TEAM_DEFAULT_RPM` | `30` | `30` |
| `EVAL_TEAM_MAX_RPM` | `120` | `120` |
| `EVAL_TEAM_DEFAULT_BUDGET_INR` | `10.0` | `10.0` |
| `EVAL_TEAM_MAX_BUDGET_INR` | `100.0` | `100.0` |
| `EVAL_TEAM_MAX_TOKEN_BUDGET` | `100000` | `100000` |
| `ADMIN_API_KEY` | `""` (503 disabled) | `mock-admin-key-not-for-prod` |
| `EVAL_DAILY_BUDGET_CAP_INR` | `500.0` | `500.0` |
| `OUTPUT_GUARDRAIL_FAIL_MODE` | `open` | `open` |
| `TRACES_ENABLED` | `true` | `true` |
| `TRACES_STREAM_KEY` | `tomato:traces` | `tomato:traces` |
| `TRACES_STREAM_MAXLEN` | `10000` | `10000` |
| `TRACES_INCLUDE_PREVIEWS` | `true` | `true` |
| `TRACES_PREVIEW_MAX_CHARS` | `240` | `240` |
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
| `LATENCY_EWMA_ALPHA` | `0.3` | `0.3` |
| `FASTEST_MIN_SAMPLES` | `3` | `3` |
| `LATENCY_EWMA_TTL_SECONDS` | `86400` | `86400` |

## Steps 5–8 Additions
- **JSON-schema repair & input guardrails (`migrations/013_schema_repair_traces.sql`, `gateway/app/schema_validation.py`, `gateway/app/limits.py`, `shared/redaction.py`):** Non-streaming `response_format.type == "json_schema"` validates the schema pre-upstream (`400 invalid_json_schema`), allows at most 1 repair retry on invalid output (double-call billing via `{trace_id}:repair`), returns `X-Tomato-Schema-Repaired: true` or `422 schema_validation_failed`, and records `schema_repair_attempted`/`schema_repaired` on `request_traces`. Streaming passes through unvalidated. `blocked_topics` checks `user`, `system`, and `developer` roles. `_AADHAAR_RE` skips compact 12-digit `YYYYMMDDHHMM` timestamps and non-PII numeric JSON keys (`timestamp`, `created_at`, `updated_at`, `count`, `tokens`, `duration_ms`, `id`, `order_id`).
- **Prompt registry (`migrations/014_prompt_registry.sql`, `gateway/app/prompts.py`):** `prompts` and `prompt_versions` tables with `/api/admin/prompts*` and `/api/eval/prompts*` CRUD + atomic `promote` (updates Postgres and Redis `prompt:ver:{name}` for instant cutover without restart). Gateway parses and strips `tomato_prompt` / `X-Tomato-Prompt`, renders `{{var}}` safely via regex, prepends a `system` message before guardrails/redaction/cache, isolates cache `scope_hash` by `(prompt_name, prompt_version, sha256(rendered))`, and records `prompt_name`/`prompt_version` on traces.
- **2×2 Eval Matrix (`migrations/015_eval_runs.sql`, `evals/datasets/prompt_matrix.jsonl`, `evals/runner.py`):** `POST /api/admin/evals/runs` / `POST /api/eval/runs` return `202` and run tracked `asyncio.create_task` matrix jobs across `prompt_versions × models`, persisting cell accuracy, `p50_ms`, `p95_ms`, `cost_inr`, `tokens`, and `v2 - v1` deltas in `eval_runs` with ephemeral API keys revoked in `finally`.
- **Observability Metrics & Dashboard (`control_plane/app/static/dashboard.html`, `Caddyfile`):** `GET /api/admin/metrics/overview` (reusing cache stats, Postgres `PERCENTILE_CONT` p50/p95, spend/provider/policy/prompt breakdowns, strictly sanitized `recent_traces` without previews/PII) and self-contained offline `GET /dashboard` routed via Caddy (`/dashboard*`). Admin key is held only in `sessionStorage` and all DOM text is written via `textContent`.

## Step 11 Load Test Benchmark (`scripts/load_test.py`)
- **Date / Env:** `2026-12-24`, Windows 11 Docker Desktop (`gateway`, `mock-a`, `postgres`, `redis`, `trace-worker`, `control-plane` — single `uvicorn` worker per service).
- **Methodology:** `concurrency=50`, `requests=100`, `stream=true`, `X-Tomato-Cache-Control: no-cache` (forcing full hot path), comparing inside-Docker `http://gateway:8000` vs direct `http://mock-a:8001` baseline (`mock-a` alone had `p50=304.12 ms`, `p95=472.23 ms` at 50 concurrent streams).

| Target | Error Rate | Throughput | Total p50 | Total p95 | TTFT p50 | TTFT p95 | Overhead p50 | Overhead p95 |
|---|---|---|---|---|---|---|---|---|
| Host via Caddy (`max_size=10`) | `0.0%` | `41.46 req/s` | `999.30 ms` | `1576.89 ms` | `791.49 ms` | `1352.14 ms` | — | — |
| Inside Docker vs `mock-a` (`max_size=50`) | `0.0%` | `50.42 req/s` | `849.27 ms` | `1408.74 ms` | `516.73 ms` | `844.20 ms` | `545.15 ms` | `936.51 ms` |

- **Honest `< 50 ms` Overhead Diagnosis:** `0` errors and `reserved_inr == 0` / `tokens_reserved == 0` after load, but gateway overhead p95 (`936.51 ms`) exceeds `50 ms` because `gateway` runs as a single `uvicorn` worker and executes 4 sequential Postgres queries per request (`_authenticate`, `_estimate_reservation`, `_reserve_budgets`, `_record_usage_ledger`).

## 4 Walkthrough Answers
1. **Where the hot path ends:** In `gateway/app/main.py:chat_completions`, the client-facing hot path ends as soon as the `JSONResponse` (non-stream) or `StreamingResponse` (with `settle_stream_once` + `BackgroundTask(finalize_stream)`) finishes sending. Trace persistence is offloaded via `gateway/app/tracing.py:TraceEmitter.emit_trace` (`Redis.xadd`), and `trace_worker/app/main.py:process_entry` writes `request_traces` asynchronously.
2. **How the circuit breaker opens and closes:** `gateway/app/resilience.py:CircuitBreakerStore` runs atomic Lua scripts in Redis: `record_failure` increments `cb:{name}:failures` and flips `cb:{name}:state` to `open` with `open_until` once `>= CB_FAILURE_THRESHOLD`; `allow_request` transitions expired `open` -> `half_open` using an atomic `SET NX EX` probe lock (`cb:{name}:probe`); `record_success(is_probe=True)` closes the breaker (`closed`), while `release_probe` frees the lock on non-breaker 4xx responses.
3. **How the cache stops serving a wrong answer:** `gateway/app/cache.py:ResponseCache.lookup` filters both exact and pgvector cosine (`>= CACHE_SIMILARITY_THRESHOLD`) queries by `(team_id, scope_hash, embedder_id, expires_at > NOW())`. `compute_scope_hash` binds the resolved `(provider, model)` candidate chain, `requested_model`, generation parameters, and `(prompt_name, prompt_version, sha256(rendered_prompt))`. Requests with `stream=true`, `tools`, `temperature > 0.2`, `X-Tomato-Chaos`, PII redaction, active output guardrails, or fallback responses are never cached.
4. **What breaks first at 10x traffic:** Single-worker `uvicorn` CPU/event-loop saturation and Postgres connection/row-lock contention on `teams` (`_authenticate` + `_reserve_budgets` + `_record_usage_ledger` per request). **Mitigations:** run multi-worker `uvicorn` behind Caddy, cache short-TTL API-key auth metadata (keeping instant revocation via Redis pub/sub or short TTL), batch or move soft-budget checks to Redis Lua with async Postgres ledger settlement, and add PgBouncer in front of Postgres.
