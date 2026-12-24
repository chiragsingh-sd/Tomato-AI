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
  - Built-in routing policies (`migrations/011_routing_policies_and_trace_route.sql`, `cheapest`, `fastest`, `best_quality` + `"best quality"` / `"best-quality"` alias normalization): filters `enabled` + capability-matched (`stream`, `tools`, `json`) models in `provider_models`; `cheapest` sorts by blended cost (`input_usd_per_1m + output_usd_per_1m`), `fastest` uses Redis rolling EWMA (`LATENCY_EWMA_ALPHA`, `FASTEST_MIN_SAMPLES`, `LATENCY_EWMA_TTL_SECONDS`, fail-open to `latency_prior_ms`), and `best_quality` sorts by `quality_tier` descending
  - Async redacted request traces via **Redis Streams** (`XADD` with `MAXLEN ~`), recording `policy_name` on every trace row
- Trace Worker (`trace-worker`): dedicated lightweight consumer-group worker (`XREADGROUP` → `request_traces` → `XACK`) with startup pending drain, `XAUTOCLAIM` idle recovery, retry cap, `NOGROUP` recreation, and poison-pill handling
- Control Plane (`GET /health`; eval hooks gated by `EVAL_HOOKS_ENABLED`: `POST /api/eval/team` returning HTTP `200` with optional `token_budget` and configurable defaults/caps, `GET /api/eval/team/{team_id}/usage`, `PUT /api/eval/policy`, `DELETE /api/eval/cache`, `GET /api/eval/cache/stats`, `GET /api/eval/traces`, `DELETE /api/eval/traces`, `GET /api/eval/providers`, `GET /api/eval/providers/health`, `POST /api/eval/providers/health/reset`; admin endpoints gated by `X-Admin-Key` / `ADMIN_API_KEY` returning `503` if unset: `GET`/`POST /api/admin/teams/{team_id}/keys`, `POST /api/admin/teams/{team_id}/keys/{key_id}/rotate`, `DELETE /api/admin/teams/{team_id}/keys/{key_id}`, `GET /api/admin/cache/stats`)
- Automated Eval Runner (`python -m evals.runner`, HTTP-only against Caddy, default `--mode mock`, writes redacted JSON + Markdown reports to `evals/reports/`; datasets: `stage6a_core.jsonl` and `stage6b_guardrails.jsonl`)
- PostgreSQL with `pgvector` (migrations `001`–`012` + idempotent `provider_models` seed) and Redis 7 with AOF enabled (all **8/8** services configured with Docker healthchecks in mock mode)
- **Pending (Steps 5–9):** JSON-schema validation + repair retry, prompt registry + v1/v2 evals, observability dashboard, and refund reference agent.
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

See [ARCHITECTURE.md](ARCHITECTURE.md) for the current request, redaction, budget reservation, cache, billing, trace, resilience, and eval runner flow.
