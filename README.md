# Tomato AI Platform (Stage 2A)

Internal OpenAI-compatible LLM gateway shared by teams.

This repository currently implements **Stage 2A** (mock providers only — real Groq/Gemini keys arrive in Stage 2B):
- Caddy reverse proxy (the only service publishing a host port)
- Gateway (`GET /health`, authenticated `GET /v1/models` and `POST /v1/chat/completions`) with `ProviderAdapter` / `OpenAICompatibleAdapter`, tool-call & SSE normalization, `X-Tomato-*` headers, and client disconnect cancellation
- Control Plane (`GET /health`, optional `POST /api/eval/team`, `GET /api/eval/providers`) running SQL migrations automatically on startup via `shared/migrate.py`
- Two mock OpenAI-compatible providers (`mock-a`, `mock-b`) for offline and future load testing
- PostgreSQL with `pgvector` and Redis with AOF enabled

## Quick start

```bash
cp .env.example .env
# Edit .env with your own POSTGRES_PASSWORD
docker compose down -v
docker compose up --build -d
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the current request flow.
