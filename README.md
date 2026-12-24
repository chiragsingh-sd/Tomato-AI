# Tomato AI Platform

Internal OpenAI-compatible LLM gateway shared by teams.

This repository currently implements through **Step 3 (M2 Built-In Routing Policies + M7 Trace `policy_name`)** (migrations `001`–`011`):
- Caddy reverse proxy (the only service publishing a host port)
- Gateway (`GET /health`, authenticated `GET /v1/models` and `POST /v1/chat/completions`):
  - `OpenAICompatibleAdapter` per configured provider (tool-call, usage, and SSE normalization; always requests `include_usage: true` upstream unless `stream_options` is stripped)
  - Provider compatibility flags: `strip_tool_call_extra_content` (enabled on `groq`) and `inject_missing_thought_signature` (adds `skip_thought_signature_validator` on `gemini` only when missing; never overwrites a real signature)
  - Per-request `X-Tomato-Chaos: fail-provider=<name>` header (works with real providers, bypasses cache, never trips shared circuit breaker or consumes a `half_open` probe, falls back to another configured provider even on a single-provider policy when fallback is allowed)
  - Pre-flight & enforcement order: **per-key RPM (`429`) → `blocked_topics` (`400`) → pre-provider PII redaction → global daily eval cap (`429`) → zero-budget fast-path → atomic ₹ + token budget reservation (`429 budget_exceeded` / `token_budget_exceeded`, `X-Should-Retry: false`) → cache lookup**
  - Pre-provider PII/secret redaction (`shared/redaction.py`) across all message roles including `tool` results and `tool_calls[].function.arguments` (incl. numeric phone values and Indian phone formats, skipping `ORD-` IDs); redacted requests bypass cache
  - Team-scoped exact + semantic (`pgvector` HNSW `vector(768)`) response cache for non-streaming completions (`X-Tomato-Cache: HIT | HIT_SEMANTIC | MISS | BYPASS`; pluggable `EmbeddingProvider` supporting `GeminiEmbedder` via `gemini-embedding-001` 768d with `x-goog-api-key` + manual L2 normalization, and offline `LocalHashEmbedder(dim=768)`)
  - Exact USD→INR and token usage accounting (`usage_ledger` + `teams.spent_inr` / `reserved_inr` + `teams.token_budget` / `tokens_used` / `tokens_reserved`, billing hidden thinking tokens via `shared/pricing.py`; streaming settles before `data: [DONE]`)
  - Opt-in per-team output guardrails (`migrations/007_output_guardrails.sql`, `gateway/app/moderation.py`, pluggable `ModerationProvider` with offline `HeuristicModerationProvider`, `off`/`block`/`redact` modes, `X-Tomato-Guardrail`)
  - Non-streaming JSON-schema validation + 1 auto-repair retry (`migrations/013_schema_repair_traces.sql`, `gateway/app/schema_validation.py`, double-call billing via `{trace_id}:repair`, `X-Tomato-Schema-Repaired`), `system`/`developer`/`user` `blocked_topics` checks, and compact-timestamp/non-PII numeric redaction tuning
  - Prompt registry (`migrations/014_prompt_registry.sql`, `gateway/app/prompts.py`, `tomato_prompt` / `X-Tomato-Prompt` stripped upstream, safe `{{var}}` substitution, instant promote-without-deploy via Redis `prompt:ver:{name}`, prompt-scoped cache keys, trace attribution)
  - Built-in routing policies (`migrations/011_routing_policies_and_trace_route.sql`, `cheapest`, `fastest`, `best_quality` + `"best quality"` / `"best-quality"` alias normalization): filters `enabled` + capability-matched (`stream`, `tools`, `json`) models in `provider_models`; `cheapest` sorts by blended cost (`input_usd_per_1m + output_usd_per_1m`), `fastest` uses Redis rolling EWMA (`LATENCY_EWMA_ALPHA`, `FASTEST_MIN_SAMPLES`, `LATENCY_EWMA_TTL_SECONDS`, fail-open to `latency_prior_ms`), and `best_quality` sorts by `quality_tier` descending
  - Async redacted request traces via **Redis Streams** (`XADD` with `MAXLEN ~`), recording `policy_name`, `prompt_name`/`prompt_version`, and `schema_repair_*` on every trace row
- Trace Worker (`trace-worker`): dedicated lightweight consumer-group worker (`XREADGROUP` → `request_traces` → `XACK`) with startup pending drain, `XAUTOCLAIM` idle recovery, retry cap, `NOGROUP` recreation, and poison-pill handling
- Control Plane (`GET /health`, `GET /dashboard` self-contained offline UI; eval hooks gated by `EVAL_HOOKS_ENABLED`: `/api/eval/team`, `/api/eval/team/{team_id}/usage`, `/api/eval/policy`, `/api/eval/cache`, `/api/eval/cache/stats`, `/api/eval/traces`, `/api/eval/providers*`, `/api/eval/prompts*`, `/api/eval/runs*`, `/api/eval/metrics/overview`; admin endpoints gated by `X-Admin-Key` / `ADMIN_API_KEY`: `/api/admin/teams/{team_id}/keys*`, `/api/admin/cache/stats`, `/api/admin/prompts*`, `/api/admin/evals/runs*`, `/api/admin/metrics/overview`)
- Automated Eval Runner (`python -m evals.runner`, HTTP-only against Caddy, default `--mode mock`, supports single-mode `stage6a_core.jsonl`/`stage6b_guardrails.jsonl` and `--matrix` 2×2 `prompt_matrix.jsonl` jobs persisted in `eval_runs` via `migrations/015_eval_runs.sql`)
- PostgreSQL with `pgvector` (migrations `001`–`016` + idempotent `provider_models` seed) and Redis 7 with AOF enabled (all **8/8** services configured with Docker healthchecks in mock mode)
- Reference Agent (`agent/refund_agent.py`, `migrations/016_mock_orders.sql`): M8 refund-resolution agent talking strictly through `/v1/chat/completions` with zero provider API keys, using Prompt Registry (`refund_assistant`) and 4 idempotent Postgres tools (`lookup_order`, `check_refund_eligibility`, `issue_refund`, `escalate_to_human`)
- Load Test (`scripts/load_test.py`): 50-concurrent SSE stream benchmark (`0.0%` error rate)
- Mock providers (`mock-a`, `mock-b`) under `profiles: ["mock"]` via `docker-compose.mock.yml` for offline CI and testing

## Offline mock mode (CI / offline tests)

```bash
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d --wait
pytest -v -rs tests/
python -m evals.runner --dataset evals/datasets/stage6a_core.jsonl
python -m evals.runner --dataset evals/datasets/stage6b_guardrails.jsonl
```

## Live mode (requires `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env`)

```bash
cp .env.example .env
# Populate POSTGRES_PASSWORD, GROQ_API_KEY, and GEMINI_API_KEY in .env
docker compose up --build -d --wait
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

## Production Deployment Guide

1. Configure `.env` from `.env.example` with strong `POSTGRES_PASSWORD`, `ADMIN_API_KEY` (required for `/api/admin/*` and `/dashboard`), `GROQ_API_KEY`, `GEMINI_API_KEY`, `EMBEDDING_PROVIDER=gemini`, and `EVAL_HOOKS_ENABLED=false` (disables `/api/eval/*` hooks in production).
2. Start the live stack (only `caddy` publishes `HTTP_PORT`, default `8080`):
   ```bash
   docker compose up --build -d --wait
   ```
3. Verify `6/6` services (`caddy`, `gateway`, `control-plane`, `trace-worker`, `postgres`, `redis`) are healthy via `docker compose ps`. No public URL is claimed unless deployed to an external host.

## Milestone Status (M1–M8 + G2)

| Item | Scope | Verification Status |
|---|---|---|
| M1 — Gateway & Key Lifecycle | `/v1/chat/completions` (stream, tools, `auto`), `/api/admin/teams/{id}/keys*` | **LIVE + MOCK** (key rotation/revoke mock-verified; live gateway verified) |
| M2 — Resilience & Routing | `cheapest`, `fastest` (EWMA), `best_quality`, `X-Tomato-Chaos`, CB + 429 cooldown | **LIVE + MOCK** (`auto` policies & chaos fallback live; CB/429 tripping mock-only) |
| M3 — Budgets & Rate Limits | Per-key RPM, atomic ₹ + token reservation, thinking-token billing | **LIVE + MOCK** (live settle/reserve=0; 10-way parallel race mock-only) |
| M4 — Semantic Cache | `gemini-embedding-001` 768d pgvector HNSW + `/api/admin/cache/stats` | **LIVE + MOCK** (live semantic hit `>=0.95` & `0.708` miss + stats) |
| M5 — Guardrails & Schema | Pre-provider PII redaction, input/output topics, `json_schema` + 1 repair retry | **LIVE + MOCK** (live PII/topics/valid schema; repair retry mock-verified) |
| M6 — Prompts & Eval Matrix | Prompt registry + instant promote, 2×2 matrix jobs in `eval_runs` | **LIVE + MOCK** |
| M7 — Traces & Dashboard | Async Redis Streams -> `trace-worker`, `/api/admin/metrics/overview`, `/dashboard` | **LIVE + MOCK** |
| M8 — Refund Agent | `agent/refund_agent.py` via gateway only + `mock_orders` / `mock_refunds` | **LIVE + MOCK** (live `ORD-1001` refund + mock idempotency/escalation/PII) |
| G2 — 50-Stream Load Test | `scripts/load_test.py` (`concurrency=50`, `requests=100`, `stream=true`) | **MOCK ONLY** (`0.0%` error rate; overhead > 50ms on single uvicorn worker) |

See [ARCHITECTURE.md](ARCHITECTURE.md) for the request flow, Step 11 benchmark table, and architecture walkthrough.
