# Tomato AI Platform (Stage 1)

Internal OpenAI-compatible LLM gateway shared by teams.

This repository currently implements **Stage 1** only:
- Caddy reverse proxy (the only service publishing a host port)
- Gateway (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`)
- Control Plane (`GET /health`, optional `POST /api/eval/team`, `GET /api/eval/providers`)
- Two mock OpenAI-compatible providers (`mock-a`, `mock-b`)
- PostgreSQL with `pgvector` and Redis with AOF enabled

## Quick start

```bash
cp .env.example .env
# Edit .env with your own POSTGRES_PASSWORD
docker compose down -v
docker compose up --build -d
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the current request flow.
