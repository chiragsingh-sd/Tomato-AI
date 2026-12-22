# Tomato AI Platform — Stage 2A Design

This document describes the **current Stage 2A request flow** (mock providers only; external provider keys arrive in Stage 2B).

## Components

- **Caddy** (`:80`, published to `${HTTP_PORT:-8080}` on the host): the only service exposing a port.
  - `/v1/*` -> `gateway:8000` (with `flush_interval -1` for unbuffered SSE streaming)
  - `/api/*` -> `control-plane:8000`
- **Gateway** (`gateway/`):
  - Authenticates Bearer API keys on both `GET /v1/models` and `POST /v1/chat/completions`.
  - Instantiates one `OpenAICompatibleAdapter` per configured provider (each holding a single shared `httpx.AsyncClient`).
  - Routes exact model-owner matches to the owning provider (or `DEFAULT_PROVIDER` for `"auto"` / unknown models). No fallback or policy routing yet.
  - Normalizes streamed SSE responses (line-buffered UTF-8 decoding, tool-call `index` fill, `finish_reason: "stop"` -> `"tool_calls"` fix after tool calls, single final `usage` chunk without accumulation, guaranteed `data: [DONE]`).
  - Adds `X-Tomato-Trace-Id`, `X-Tomato-Provider`, `X-Tomato-Cache: MISS`, and `X-Tomato-Fallback: false` headers.
  - Cancels and closes upstream streams promptly on client disconnect.
- **Control Plane** (`control_plane/`):
  - Runs `shared/migrate.py` (advisory-locked `schema_migrations` runner) during startup before serving traffic.
  - When `EVAL_HOOKS_ENABLED=true`, exposes `/api/eval/team` and `/api/eval/providers` (`404` when disabled).
- **Mock Providers** (`mock_provider/`): offline test doubles (`mock-a`, `mock-b`) returning `mock-a-model` / `mock-b-model`, supporting multi-chunk SSE, tool calls, usage chunks, and debug counters.
- **PostgreSQL + pgvector**: stores `schema_migrations`, `teams`, `api_keys` (prefix + SHA-256 hash), and `provider_models` (prepared for Stage 3 routing/pricing).
- **Redis (AOF enabled)**: provisioned with `--appendonly yes` for future stages.

## Request Flow

```mermaid
flowchart LR
    Client --> Caddy
    Caddy -- "/api/*" --> CP["control-plane:8000"]
    Caddy -- "/v1/*" --> GW["gateway:8000"]
    CP -- "run migrations + write teams/api_keys" --> PG["postgres (pgvector)"]
    GW -- "lookup key_hash (released immediately)" --> PG
    GW -- "OpenAICompatibleAdapter" --> MockA["mock-a:8001 (mock-a-model)"]
    GW -- "OpenAICompatibleAdapter" --> MockB["mock-b:8002 (mock-b-model)"]
    Redis["redis (AOF on)"]
```

All services configure Docker `json-file` log rotation (`max-size: 10m`, `max-file: 3`). API keys, provider keys, and message contents are never logged.
