# Tomato AI Platform (Stage 6B)

Internal OpenAI-compatible LLM gateway shared by teams.

This repository currently implements **Stage 6B**:
- Caddy reverse proxy (the only service publishing a host port)
- Gateway (`GET /health`, authenticated `GET /v1/models` and `POST /v1/chat/completions`):
  - `OpenAICompatibleAdapter` per configured provider (tool-call, usage, and SSE normalization; always requests `include_usage: true` upstream unless `stream_options` is stripped)
  - Per-team limits enforced in order: **RPM (`429`) → `blocked_topics` (`400`) → `budget_inr` (`402`) → cache lookup**
  - Team-scoped exact + semantic (`pgvector` HNSW) response cache for non-streaming completions (`X-Tomato-Cache: HIT | HIT_SEMANTIC | MISS | BYPASS`; pluggable `EmbeddingProvider` defaulting to offline `LocalHashEmbedder`)
  - Exact USD→INR usage accounting (`usage_ledger` + `teams.spent_inr`, billing hidden thinking tokens via `shared/pricing.py`)
  - Opt-in per-team output guardrails (`migrations/007_output_guardrails.sql`, `gateway/app/moderation.py`, pluggable `ModerationProvider` with offline `HeuristicModerationProvider`, `off`/`block`/`redact` modes, `X-Tomato-Guardrail`)
  - Async redacted request traces via **Redis Streams** (`XADD` with `MAXLEN ~` after deterministic PII/secret redaction via `shared/redaction.py`)
  - Routing policies, retries with jittered exponential backoff, total request deadline, Redis circuit breaker with atomic `half_open` probe lock, and `429` `Retry-After` cooldowns
- Trace Worker (`trace-worker`): dedicated lightweight consumer-group worker (`XREADGROUP` → `request_traces` → `XACK`) with startup pending drain, `XAUTOCLAIM` idle recovery, retry cap, `NOGROUP` recreation, and poison-pill handling
- Control Plane (`GET /health`, eval hooks gated by `EVAL_HOOKS_ENABLED`: `POST /api/eval/team`, `GET /api/eval/team/{team_id}/usage`, `PUT /api/eval/policy`, `DELETE /api/eval/cache`, `GET /api/eval/traces`, `DELETE /api/eval/traces`, `GET /api/eval/providers`, `GET /api/eval/providers/health`, `POST /api/eval/providers/health/reset`)
- Automated Eval Runner (`python -m evals.runner`, HTTP-only against Caddy, default `--mode mock`, writes redacted JSON + Markdown reports to `evals/reports/`; datasets: `stage6a_core.jsonl` and `stage6b_guardrails.jsonl`)
- PostgreSQL with `pgvector` (migrations `001`–`007` + idempotent `provider_models` seed) and Redis 7 with AOF enabled (all **8/8** services configured with Docker healthchecks in mock mode)
- Mock providers (`mock-a`, `mock-b`) under `profiles: ["mock"]` via `docker-compose.mock.yml` for offline CI and testing

## Offline mock mode (CI / Stage 1–6B tests)

```bash
docker compose -f docker-compose.yml -f docker-compose.mock.yml down -v
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d --wait
pytest -v -rs tests/test_stage1.py tests/test_stage2a.py tests/test_stage3.py tests/test_stage4.py tests/test_stage5a.py tests/test_stage5b.py tests/test_stage6a.py tests/test_stage6b.py tests/test_ops_polish.py
python -m evals.runner --dataset evals/datasets/stage6a_core.jsonl
python -m evals.runner --dataset evals/datasets/stage6b_guardrails.jsonl
```

## Live mode (requires `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env`)

```bash
cp .env.example .env
# Populate POSTGRES_PASSWORD, GROQ_API_KEY, and GEMINI_API_KEY in .env
docker compose down -v
docker compose up --build -d --wait
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the Stage 6A request, cache, billing, trace, resilience, and eval runner flow.
