# Tomato AI Platform — Stage 6B Design

Describes the **current Stage 6B request, limits, cache, billing, output guardrails, async traces, resilience, and automated eval runner flow**. Admin/observability UI and LLM-judge moderation adapters are later stages.

## Request & Enforcement Flow

1. **Auth & team context:** Gateway authenticates the Bearer key against Postgres (`api_keys` joined with `teams`: `routing_policy`, `rpm`, `budget_inr`, `spent_inr`, `blocked_topics`) and releases the DB connection immediately.
2. **Pre-flight checks (order: `RPM -> blocked_topics -> budget -> cache`):**
   - **RPM (`gateway/app/limits.py`):** Atomic Redis Lua fixed-window counter (`rpm:{team_id}:{minute_bucket}`, `EX 65`). Counts cache hits too. Rejects with `429 rate_limit_error` + `Retry-After: max(1, ttl)`. Fails open on `RedisError`.
   - **`blocked_topics` (`gateway/app/limits.py`):** Case-insensitive escaped regex across `role == "user"` messages only (matches unredacted text); rejects with `400 content_policy_violation`. Never logs prompt text.
   - **Budget:** Authoritative Postgres check (`budget_inr is not None and spent_inr >= budget_inr`; `budget_inr=0` blocks immediately). Rejects with `402 budget_exceeded`.
   - **Response cache (`gateway/app/cache.py`, `migrations/005_response_cache.sql`):**
     - Non-streaming only; skips `tools`, `tool_choice`, `n != 1`, `temperature > 0.2`, `x-mock-fail-map` (when `ALLOW_MOCK_HEADERS=true`), and fallback responses.
     - Strictly scoped by `team_id`, `scope_hash` (resolved candidate chain + `requested_model` + generation params), `embedder_id`, and `expires_at > NOW()`.
     - Exact `cache_key` lookup first, then `pgvector` HNSW cosine similarity (`>= CACHE_SIMILARITY_THRESHOLD`) using pluggable `EmbeddingProvider` (default offline `LocalHashEmbedder(dim=64)` over all message roles including `system`; returns `None` for zero-norm inputs).
     - Honors `X-Tomato-Cache-Control: no-cache|no-store` (strict -> `400` on unknown values) and standard `Cache-Control` bypass tokens (`X-Tomato-Cache: BYPASS`). Fails open on cache errors.
3. **Resilience & routing (`gateway/app/routing.py`, `gateway/app/resilience.py`):** Policy candidate chain, explicit model pinning, `X-Tomato-Allow-Fallback`, jittered backoff retries, total deadline, Redis circuit breaker (atomic `half_open` probe lock), separate `429` cooldown, and streaming pre-first-chunk fallback.
4. **Billing & usage ledger (`migrations/004_usage_ledger.sql`, `shared/pricing.py`):** Injects upstream `stream_options.include_usage=true` (unless stripped), hides usage chunks from clients who didn't ask, persists one-shot `BackgroundTask` ledger rows (`UNIQUE (trace_id)`), and increments `teams.spent_inr` atomically. Returns `(prompt_tokens, billable_output_tokens, cost_inr)` for reuse by tracing.
5. **Async traces & deterministic PII redaction (`shared/redaction.py`, `gateway/app/tracing.py`, `trace_worker/app/main.py`, `migrations/006_request_traces.sql`):**
   - Gateway runs deterministic redaction in strict order (Bearer tokens → prefixed API keys → emails → SSN → PAN → Luhn-valid credit cards → Aadhaar-like → phone numbers, with digit-boundary lookarounds) **before** calling `XADD` into Redis Streams (`MAXLEN ~`). Upstream prompts are **never** mutated.
   - Redact first, then truncate previews to `TRACES_PREVIEW_MAX_CHARS=240` (or `NULL` when `TRACES_INCLUDE_PREVIEWS=false`). Streaming buffers at most `2048` chars of text deltas.
   - Dedicated `trace-worker` creates the consumer group at `id='0'`, drains pending entries on startup, periodically reclaims idle entries via `XAUTOCLAIM`, caps deliveries at `5` via `XPENDING`, recreates groups on `NOGROUP`, safely `XACK`s poison pills, and inserts idempotently with `ON CONFLICT (trace_id) DO NOTHING`.
   - Previews and raw messages are **never** logged to container logs.
6. **Automated Eval Runner (`evals/runner.py`, `evals/datasets/stage6a_core.jsonl`):**
   - Standalone HTTP-only CLI talking strictly to Caddy (`python -m evals.runner`). Defaults to `--mode mock`; `--mode live` requires `--confirm-live`, skips `mock_only` cases, and strips `x-mock-*` headers.
   - Creates one isolated team/key per case when eval hooks are enabled; resets circuit breakers once at startup (and after fallback cases) in mock mode without wiping `request_traces`/`response_cache` unless `--reset-state` is passed.
   - Writes redacted JSON + Markdown reports to `evals/reports/` (gitignored), uses `Decimal` for cost accounting and nearest-rank `p50`/`p95` latency, computes `pass_rate = passed / executed`, and enforces threshold exit codes (`0` vs `1`). Includes `stage6a_core.jsonl` and `stage6b_guardrails.jsonl`.
   - All 8 mock-mode Compose containers define healthchecks (`caddy` probes `127.0.0.1:2019/config/`; `trace-worker` checks `/tmp/trace_worker_heartbeat` mtime `< 30s`, updated strictly after successful Redis operations).
7. **Output Guardrails & Pluggable Moderation (`migrations/007_output_guardrails.sql`, `gateway/app/moderation.py`):**
   - Opt-in per team (`output_guardrail_mode`: `'off'` default | `'block'` | `'redact'`, `blocked_output_topics`, `redact_output_secrets`). When active, cache lookup and store are bypassed (`X-Tomato-Cache: BYPASS`).
   - Non-stream runs **after** `_record_usage_ledger(...)` so consumed upstream tokens are always billed. `block` returns HTTP `422` (`output_policy_violation`, `X-Tomato-Guardrail: BLOCKED`, `trace.outcome="output_blocked"`). `redact` mutates `content` only (`X-Tomato-Guardrail: REDACTED`); any violation in `tool_calls[].function.arguments` blocks with `422` instead of mutating JSON.
   - Streaming rejects `mode="redact"` up front with `422` (`output_guardrail_stream_unsupported`). Streaming `mode="block"` keeps SSE unbuffered (`X-Tomato-Guardrail: STREAM_ACTIVE`) using a bounded rolling window (`max(256, max_topic_len + 128)`) checked before yielding each chunk; earlier flushed bytes cannot be unsent. On trigger, emits an `output_policy_violation` SSE error without `data: [DONE]` and logs `outcome="output_blocked"`.
   - `OUTPUT_GUARDRAIL_FAIL_MODE` defaults to `open` (`X-Tomato-Guardrail: ERROR_OPEN`, logs exception class only) or `closed` (`503 moderation_unavailable`).

## Key Environment Variables

| Variable | Default (live) | Mock override |
|---|---|---|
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
