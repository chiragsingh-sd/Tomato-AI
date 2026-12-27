# Tomato AI Platform — System Design (`docs/DESIGN.md`)

## Hot-Path Request Flow

```mermaid
flowchart TD
    Req["POST /v1/chat/completions"] --> Auth["1. Auth: SHA-256 Bearer lookup (Postgres)"]
    Auth -->|missing/bad| E401["401 Unauthorized"]
    Auth --> Validate["2. JSON, model, stream & orphan tool-msg validation"]
    Validate -->|invalid / orphan tool| E400a["400 invalid_request_error"]
    Validate --> Prompt["3. Optional tomato_prompt resolve (Redis/PG)"]
    Prompt --> RPM["4. Per-key RPM check (Redis Lua, fail-open)"]
    RPM -->|exceeded| E429a["429 rate_limit_exceeded + Retry-After"]
    RPM --> Topics["5. blocked_topics (user/system/dev/assistant/tool)"]
    Topics -->|matched| E400b["400 content_policy_violation"]
    Topics --> Redact["6. Deterministic PII redaction (all roles + tool args + Hindi/Devanagari)"]
    Redact --> DailyCap["7. Global daily eval INR cap (if is_eval)"]
    DailyCap -->|exceeded| E429b["429 eval_daily_cap_exceeded + X-Should-Retry: false"]
    DailyCap --> Reserve["8. Atomic budget reserve (UPDATE teams)"]
    Reserve -->|exceeded| E429c["429 budget_exceeded / token_budget_exceeded + X-Should-Retry: false"]
    Reserve --> CacheGet["9. Team-scoped Cache Lookup (exact + pgvector cosine >= 0.95)"]
    CacheGet -->|HIT / HIT_SEMANTIC| Hit["Release reserve + 200 OK (cost=0) + async trace"]
    CacheGet -->|MISS / BYPASS| Route["10. Policy order + chaos filter + CB/429 cooldown + concurrency limiter"]
    Route --> Adapter["11. OpenAI-compat adapter (Gemini thought_signature default skip)"]
    Adapter -->|empty length reasoning| RRetry["1x reasoning_retry (separate X-Tomato-Reasoning-Retries counter)"]
    Adapter -->|200 OK| Ledger["12. Atomic usage_ledger + spend/tokens + release reserve"]
    RRetry --> Ledger
    Ledger --> Schema["13. Optional JSON-schema validate + 1x repair retry (both billed)"]
    Schema --> Mod["14. Optional output guardrail (off/redact/block)"]
    Mod --> CachePut["15. Cache store if stop + non-empty + no tools + temp<=0 + non-stream"]
    CachePut --> Trace["16. Async trace XADD (Redis Streams -> trace-worker -> PG) + bounded shadow"]
    Trace --> Resp["200 OK + X-Tomato-* & X-Tomato-Phase-Ms headers"]
```

---

## Circuit Breaker & Rate-Limit Cooldown State Machine

Quota tracking and circuit breaking are scoped **per `(provider, model)` bucket** (`bucket = "{provider}:{model}"`).

### Two Independent Mechanisms

1. **HTTP 429 Cooldown (`rl:{bucket}:cooldown_until`)**
   - Triggered ONLY by HTTP `429`.
   - Reads upstream `Retry-After`, clamped to `[1, RATE_LIMIT_MAX_COOLDOWN_SECONDS]` (default `1–30s`, fallback `RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS=5s`).
   - Does **not** increment `cb:{bucket}:failures` and does **not** open the circuit breaker.
   - Immediately falls back to the next `(provider, model)` candidate (another model on the same provider or another provider).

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

### Exhaustion Recovery (Bounded Wait + LRF Probe)

If every non-chaos candidate is `cooldown`, `cb_open`, or `cb_probe_busy`:
1. Wait up to `COOLDOWN_WAIT_MAX_SECONDS` (default `3.0s`, bounded inside the request deadline) for the earliest cooldown/open expiration and retry the candidate pass once.
2. If all non-chaos candidates are still unavailable, probe the **least-recently-failed** candidate (`cb:{bucket}:last_failure_ts`) once.
3. Only if that probe fails (or no non-chaos candidates exist / deadline is exhausted) return **`503 providers_busy`** with a `Retry-After` header. HTTP `429` is reserved strictly for team RPM and budget limits.

Defaults: `PROVIDER_REQUEST_TIMEOUT_SECONDS=8.0`, `TOTAL_REQUEST_DEADLINE_SECONDS=20.0`, `CB_FAILURE_THRESHOLD=2`, `CB_MIN_REQUEST_VOLUME=2`, `RATE_LIMIT_MAX_COOLDOWN_SECONDS=30`. Timeouts (`504`) count toward the per-model breaker so dead models are demoted quickly. For streaming requests, fallback and wait/probe happen strictly **before the first SSE byte** is yielded to the client.

### Per-Provider/Model Concurrency Limiter & Timing Headers

`ModelConcurrencyLimiter` enforces `max_concurrency` per provider (`0` = unlimited and default unlimited for `mock*` providers; otherwise `MODEL_MAX_CONCURRENCY=4`) with bounded wait (`MODEL_QUEUE_WAIT_SECONDS=2.0s`). `queue_wait_ms` and `overhead_ms` are recorded separately on every trace row (`migrations/019_trace_timing_breakdown.sql`) and returned via `X-Tomato-Queue-Wait-Ms`, `X-Tomato-Overhead-Ms`, and `X-Tomato-Phase-Ms` (`auth`, `rl`, `redact`, `reserve`, `cache`, `post`).

---

## Cache Correctness Argument

The response cache (`gateway/app/cache.py`, `response_cache` table with `pgvector` `vector(768)`) prevents cross-tenant, cross-parameter, and PII leaks using layered guards:

1. **Pre-cache redaction:** `redact_messages()` executes **before** embedding, lookup, and storage. Requests where any PII was redacted set `effective_cache_bypass=True` (`X-Tomato-Cache: BYPASS`), so PII and placeholders derived from sensitive requests are never cached or embedded.
2. **Hard tenant & scope isolation:** Lookups filter on `team_id`, `scope_hash`, `embedder_id`, and `expires_at > NOW()`. `scope_hash` SHA-256-hashes the resolved candidate chain, requested model, generation parameters (`temperature`, `max_tokens`, `top_p`, `stop`, `response_format`, `seed`, `reasoning_effort`, penalties), optional rendered prompt hash, and `extract_entity_tokens()` (sorted alphanumeric/numeric IDs such as `TOM-1001` or quantities). Changing any order ID, number, system prompt, model, or team forces a `MISS`.
3. **Strict eligibility & completeness:** Only non-streaming requests with `temperature <= 0` (or unset), `n == 1`, no `tools`/`tool_choice`, no `X-Tomato-Chaos`, no `X-Mock-Fail-Map`, no active output guardrail, and no schema repair are eligible. `is_cacheable_response()` stores only complete responses with `finish_reason == "stop"`, non-empty `content`, and no `tool_calls`. Complete successful answers served via **fallback** or **`reasoning_retry`** **are** stored (so free-tier 429 fallbacks no longer leave the cache empty).
4. **Known residual risk:** Cosine similarity threshold `0.95` (with `gemini-embedding-001` or `local_hash`) blocks unrelated prompts and entity swaps, but subtle non-numeric polarity flips (e.g., `"is"` vs `"is not"`) can still score above threshold when no numeric entity differs.

---

## Budget Reserve / Reconcile

To prevent parallel requests from racing past `budget_inr` or `token_budget`, budget enforcement uses **atomic Postgres reservations** (`gateway/app/main.py`, `migrations/009_budget_reservations.sql`, `migrations/010_token_budgets.sql`):

1. **Estimate:** `_estimate_reservation()` computes worst-case INR and token counts from `provider_models` rates (`USD_TO_INR_RATE=92.74`) and `max_tokens` (or default cap).
2. **Atomic admit:** `_reserve_budgets()` executes a single `UPDATE teams SET reserved_inr = reserved_inr + $1, tokens_reserved = tokens_reserved + $2 WHERE id = $3 AND spent_inr + reserved_inr + $1 <= budget_inr AND tokens_used + tokens_reserved + $2 <= token_budget RETURNING id`. Concurrent requests serialize cleanly on the team row lock; denied requests return **`429`** (`budget_exceeded` or `token_budget_exceeded`) with `X-Should-Retry: false` **before** cache lookup or upstream calls.
3. **Single-shot settle:** `_record_usage_ledger()` inserts into `usage_ledger` (`UNIQUE (trace_id)`) using `billable_output_tokens = max(completion_tokens, total_tokens - prompt_tokens)` (so Gemini hidden thinking tokens are billed as output without double-counting Groq `reasoning_tokens`), increments `spent_inr` / `tokens_used`, and subtracts the reservation in the **same transaction**. Secondary calls (`{trace_id}:reasoning_retry`, `{trace_id}:repair`, `{trace_id}:shadow`) are billed under distinct `trace_id` suffixes.
4. **Release:** `_release_once()` releases reservations on cache hits, upstream errors, `4xx` rejections, and client disconnects (`GREATEST(0, reserved - $1)`).

---

## Failure Matrix

| Failure Mode | Gateway Behavior | HTTP Status / Code | Shared CB Affected? |
| :--- | :--- | :--- | :--- |
| Missing / invalid `tmt_` API key | Reject pre-routing | `401` `invalid_api_key` | No |
| Orphan `role: "tool"` / mismatched `tool_call_id` | Reject pre-upstream | `400` `invalid_tool_message_sequence` | No |
| `blocked_topics` match (`user`/`system`/`dev`/`assistant`/`tool`) | Reject pre-upstream | `400` `content_policy_violation` | No |
| Per-key RPM limit hit | Reject pre-budget/cache | `429` `rate_limit_exceeded` + `Retry-After` | No |
| Team INR / token budget or daily eval cap exhausted | Reject pre-cache/upstream | `429` `budget_exceeded` / `token_budget_exceeded` / `eval_daily_cap_exceeded` + `X-Should-Retry: false` | No |
| Upstream `429` | Set per-`(provider, model)` cooldown (`Retry-After` clamped `1–30s`), try next candidate | Fallback `200`, or `503 providers_busy` if all exhausted | **No** |
| Upstream `5xx` / timeout / connection error | Retry bounded (`MAX_RETRIES_PER_PROVIDER=1`), record breaker failure, fallback | Fallback `200`, or `504`/`502` | **Yes** |
| All candidates cooling down / open | Bounded wait (`COOLDOWN_WAIT_MAX_SECONDS=3s`), then 1 LRF probe | `200` on recovery, else `503 providers_busy` + `Retry-After` | Probe only |
| `X-Tomato-Chaos: fail-provider=<csv>` | Skip listed providers, bypass cache, skip shadow targeting them | Fallback `200`, or `503 providers_busy` if all excluded | **No** (`CHAOS_AFFECTS_SHARED_CB=false`) |
| Groq→Gemini tool call missing `thought_signature` | Inject `extra_content.google.thought_signature = "skip_thought_signature_validator"` (default `True` in `shared/providers.py`, Gemini only; never overwrites real sig) | `200` | No |
| Empty `content` with `finish_reason="length"` | 1x `reasoning_retry` (same provider alt model first, then alt provider); tracked via `X-Tomato-Reasoning-Retries` (does **not** set `fallback=true`) | `200` (cached if complete `"stop"`) | No |
| Redis unavailable | RPM, CB, cooldown, EWMA, prompt cache, and trace `XADD` fail open with warning | Serves traffic via Postgres | N/A |
| Postgres unavailable | Auth / budget reserve cannot verify; `/health` fails | `500` / `503` (fail-closed for billing/auth) | No |
| `trace-worker` stopped | Gateway keeps `XADD`ing to Redis Stream (`tomato:traces`, bounded `MAXLEN=10000`); traces drain on restart via consumer group `0` | `200` (request path unaffected) | No |

---

## What Breaks First at 10× (Load-Test Finding)

Measured locally in Docker Compose mock mode with **production worker count (`GATEWAY_WORKERS=1`)**, `asyncpg` pool `max_size=10` (`gateway/app/db.py`), **unlimited mock provider concurrency**, **50 concurrent SSE streams**, **100 requests**, **warm-up = 5**, zero errors (`error_rate = 0.0`).
- **Machine:** `Windows 11 Home Single Language | AMD Ryzen 5 4600H | 6 Cores / 12 Logical | 15.4 GB RAM`
- **Formula:** `overhead_ms = max(0, total_server_ms - upstream_ms - queue_wait_ms)` (reported directly per request via `X-Tomato-Overhead-Ms`; `queue_wait_ms` was `0.0` at p50/p95/p99 across both runs). Note that on SSE streams, `post` runs asynchronously in a `BackgroundTask` after stream close.

| Scenario | Throughput | Total p50 / p95 / p99 (ms) | Server Overhead p50 / p95 / p99 (ms) | `reserve` p50 / p95 / p99 (ms) | `auth` p50 / p95 / p99 (ms) | `rl` p50 / p95 (ms) | `redact` p50 / p95 (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1 team** (`--num-teams 1`) | `23.47 req/s` | `1779.40 / 3196.88 / 3792.97` | `1104.0 / 2375.0 / 2567.0` | `392.51 / 1378.05 / 1751.39` | `162.23 / 649.68 / 948.26` | `14.66 / 37.31` | `0.05 / 0.09` |
| **10 teams** (`--num-teams 10`) | `31.50 req/s` | `1435.62 / 2006.00 / 2237.79` | `857.0 / 1657.0 / 1878.0` | `271.97 / 876.78 / 1185.82` | `44.29 / 546.65 / 829.03` | `7.04 / 25.26` | `0.04 / 0.06` |

**Diagnosis (no hot-path refactor performed here):**
1. **`reserve` dominates** (`mean 520.11 ms` on 1 team, `350.67 ms` on 10 teams; **−36.4% p95** when spread across 10 teams). This **confirms** per-team Postgres `UPDATE teams` row-lock contention as a primary bottleneck.
2. **`auth` is #2** (`mean 253.55 ms` on 1 team, `167.70 ms` on 10 teams), because with `GATEWAY_WORKERS=1` and `asyncpg` `max_size=10` (Render Free uses `4`), 50 concurrent requests queue for DB connections across multiple sequential Postgres round-trips (`_authenticate`, `_is_eval_daily_cap_exceeded`, routing/A/B lookups, `_estimate_reservation`, `_reserve_budgets`).
3. **What is NOT the bottleneck:** CPU PII redaction (`0.04–0.06 ms`) and Redis RPM checks (`7–15 ms`).
4. **First fixes at 10×:** cache API key lookups briefly (`api_keys` hash → Redis/LRU), combine pre-flight DB reads into one round-trip, move high-QPS budget reservation to Redis atomic Lua with async Postgres reconciliation (or sharded team budget buckets), and increase `asyncpg` pool + gateway replicas.
5. **Why no in-process auth cache was added right now:** `control-plane` and `gateway` run as separate OS processes, so an in-process cache in `gateway` cannot be invalidated synchronously on key revoke/rotate or team policy/budget mutations in `control-plane` without adding Redis pub/sub invalidation. Because `_authenticate()` returns mutable team fields (`spent_inr`, `tokens_used`, `tokens_reserved`, `rpm`, `blocked_topics`, `routing_policy`) and measured only `~5 ms` uncontended on live Render, the hot path was left unchanged to avoid stale-revoked-key risk.
