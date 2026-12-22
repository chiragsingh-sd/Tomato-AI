# Tomato AI Platform — Stage 1 Design

This document describes only the **current Stage 1 request flow**.

## Components

- **Caddy** (`:80`, published to `${HTTP_PORT:-8080}` on the host): the only service exposing a port.
  - `/v1/*` -> `gateway:8000` (with `flush_interval -1` for unbuffered SSE streaming)
  - `/api/*` -> `control-plane:8000`
- **Gateway** (`gateway/`): validates Bearer API keys against PostgreSQL, accepts any model name (including `"auto"`), and forwards chat completions (streaming and non-streaming) to `mock-a` using a single shared `httpx.AsyncClient` per provider.
- **Control Plane** (`control_plane/`): when `EVAL_HOOKS_ENABLED=true`, exposes `/api/eval/team` (creates a team + hashed API key) and `/api/eval/providers` (lists configured providers). Returns `404` when disabled.
- **Mock Providers** (`mock_provider/`): two identical FastAPI instances (`mock-a`, `mock-b`) that echo the last user message in OpenAI JSON or SSE format.
- **PostgreSQL + pgvector**: stores `teams` (with optional `rpm`, `budget_inr`, `blocked_topics`) and `api_keys` (`key_prefix` + SHA-256 `key_hash`). Schema is initialized via `migrations/001_init.sql`.
- **Redis (AOF enabled)**: provisioned with `--appendonly yes` for future stages.

## Request Flow

```mermaid
flowchart LR
    Client --> Caddy
    Caddy -- "/api/*" --> CP["control-plane:8000"]
    Caddy -- "/v1/*" --> GW["gateway:8000"]
    CP -- "write team & hashed key" --> PG["postgres (pgvector)"]
    GW -- "lookup key_hash (released immediately)" --> PG
    GW -- "shared httpx.AsyncClient" --> MockA["mock-a:8001"]
    MockB["mock-b:8002 (standby)"]
    Redis["redis (AOF on)"]
```

### Creating a team and key (`POST /api/eval/team`)

1. Caddy routes `/api/eval/team` to `control-plane`.
2. If `EVAL_HOOKS_ENABLED` is false, returns `404`.
3. Parses optional JSON body (`rpm`, `budget_inr`, `blocked_topics`); empty or missing body uses defaults.
4. Generates a random `tmt_...` API key, computes `key_prefix` (first 12 chars) and SHA-256 `key_hash`.
5. Inserts into `teams` and `api_keys` in one short transaction and returns `{"api_key": "..."}`. Raw keys are never stored or logged.

### Chat completion (`POST /v1/chat/completions`)

1. Caddy routes `/v1/chat/completions` to `gateway`.
2. Gateway extracts the `Authorization: Bearer <token>` header, hashes it with SHA-256, and queries `api_keys` directly (no caching, so new keys work immediately).
3. Missing or unknown keys return `401` with the OpenAI error shape: `{"error": {"message", "type", "param", "code"}}`.
4. The database connection is released immediately before calling the upstream provider.
5. Gateway forwards the request to `mock-a` using its shared `httpx.AsyncClient`.
   - Non-streaming: returns the JSON completion response.
   - Streaming (`stream: true`): checks upstream status, then streams SSE chunks directly to the client ending with `data: [DONE]`.
6. API keys and message contents are never logged.
