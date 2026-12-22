# Tomato AI Platform (Stage 4)

Internal OpenAI-compatible LLM gateway shared by teams.

This repository currently implements **Stage 4**:
- Caddy reverse proxy (the only service publishing a host port)
- Gateway (`GET /health`, authenticated `GET /v1/models` and `POST /v1/chat/completions`):
  - `OpenAICompatibleAdapter` per configured provider (tool-call, usage, and SSE normalization; always requests `include_usage: true` upstream for billing while emitting usage chunks to clients only when requested)
  - Per-team limits enforced in order: **RPM (`429`) → `blocked_topics` (`400`) → `budget_inr` (`402`)**
  - Exact USD→INR usage accounting (`usage_ledger` + `teams.spent_inr`, billing hidden thinking tokens via `shared/pricing.py`)
  - Routing policies, retries with jittered exponential backoff, total request deadline, Redis circuit breaker with atomic `half_open` probe lock, and `429` `Retry-After` cooldowns
  - Response headers: `X-Tomato-Trace-Id`, `X-Tomato-Provider`, `X-Tomato-Cache: MISS`, `X-Tomato-Fallback`, `X-Tomato-Attempts`
- Control Plane (`GET /health`, eval hooks gated by `EVAL_HOOKS_ENABLED`: `POST /api/eval/team`, `GET /api/eval/team/{team_id}/usage`, `PUT /api/eval/policy`, `GET /api/eval/providers`, `GET /api/eval/providers/health`, `POST /api/eval/providers/health/reset`)
- PostgreSQL with `pgvector` (migrations `001`–`004` + idempotent `provider_models` seed) and Redis 7 with AOF enabled
- Mock providers (`mock-a`, `mock-b`) under `profiles: ["mock"]` via `docker-compose.mock.yml` for offline CI and testing

## Offline mock mode (CI / Stage 1–4 tests)

```bash
docker compose -f docker-compose.yml -f docker-compose.mock.yml down -v
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d --wait
pytest -v -rs tests/test_stage1.py tests/test_stage2a.py tests/test_stage3.py tests/test_stage4.py
```

## Live mode (requires `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env`)

```bash
cp .env.example .env
# Populate POSTGRES_PASSWORD, GROQ_API_KEY, and GEMINI_API_KEY in .env
docker compose down -v
docker compose up --build -d --wait
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the Stage 4 request, resilience, and billing flow.
