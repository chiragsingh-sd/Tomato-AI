# Tomato AI Platform (Stage 3)

Internal OpenAI-compatible LLM gateway shared by teams.

This repository currently implements **Stage 3**:
- Caddy reverse proxy (the only service publishing a host port)
- Gateway (`GET /health`, authenticated `GET /v1/models` and `POST /v1/chat/completions`):
  - `OpenAICompatibleAdapter` per configured provider with tool-call, usage, and SSE normalization
  - Routing policies (`X-Tomato-Policy`, team `routing_policy`, `X-Tomato-Allow-Fallback`)
  - Retries with jittered exponential backoff and total request deadline
  - Redis-backed circuit breaker (with atomic `half_open` probe lock) separate from `429` `Retry-After` cooldowns; fails open on Redis errors
  - Streaming fallback before first chunk; mid-stream failures emit `upstream_stream_interrupted` without switching providers or emitting `[DONE]`
  - Response headers: `X-Tomato-Trace-Id`, `X-Tomato-Provider`, `X-Tomato-Cache: MISS`, `X-Tomato-Fallback`, `X-Tomato-Attempts`
- Control Plane (`GET /health`, eval hooks gated by `EVAL_HOOKS_ENABLED`: `POST /api/eval/team`, `PUT /api/eval/policy`, `GET /api/eval/providers`, `GET /api/eval/providers/health`, `POST /api/eval/providers/health/reset`)
- PostgreSQL with `pgvector` (migrations `001`–`003` + idempotent `provider_models` seed) and Redis 7 with AOF enabled
- Mock providers (`mock-a`, `mock-b`) under `profiles: ["mock"]` via `docker-compose.mock.yml` for offline CI and fault-injection testing

## Offline mock mode (CI / Stage 3 tests)

```bash
docker compose -f docker-compose.yml -f docker-compose.mock.yml down -v
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d --wait
pytest -v -rs tests/test_stage1.py tests/test_stage2a.py tests/test_stage3.py
```

## Live mode (requires `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env`)

```bash
cp .env.example .env
# Populate POSTGRES_PASSWORD, GROQ_API_KEY, and GEMINI_API_KEY in .env
docker compose down -v
docker compose up --build -d --wait
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the Stage 3 resilience flow and environment variables.
