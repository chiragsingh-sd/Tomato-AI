# Tomato AI Platform (Stage 2B)

Internal OpenAI-compatible LLM gateway shared by teams.

This repository currently implements **Stage 2B**:
- Caddy reverse proxy (the only service publishing a host port)
- Gateway (`GET /health`, authenticated `GET /v1/models` and `POST /v1/chat/completions`) with `ProviderAdapter` / `OpenAICompatibleAdapter`, tool-call & SSE normalization, `X-Tomato-*` headers, `n != 1` validation when configured, and client disconnect cancellation
- Control Plane (`GET /health`, optional `POST /api/eval/team`, `GET /api/eval/providers`) running SQL migrations (`shared/migrate.py`) and idempotent model pricing seeds (`shared/seed_models.py`) on startup; completely blind to provider API keys
- Live providers configured via env (`groq`, `gemini` — Dec 2026 list prices; `gemini-3.8-flash` doubles on 1 Jan 2027)
- Offline mock providers (`mock-a`, `mock-b`) under the `mock` Compose profile via `docker-compose.mock.yml` for CI and future load tests
- PostgreSQL with `pgvector` and Redis with AOF enabled

## Live mode (requires `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env`)

```bash
cp .env.example .env
# Populate POSTGRES_PASSWORD, GROQ_API_KEY, and GEMINI_API_KEY in .env
docker compose down -v
docker compose up --build -d
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

## Offline mock mode (CI / no external API keys)

```bash
docker compose -f docker-compose.yml -f docker-compose.mock.yml down -v
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d
pytest -v -rs tests/test_stage1.py tests/test_stage2a.py
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the current request flow and list-price notes.
