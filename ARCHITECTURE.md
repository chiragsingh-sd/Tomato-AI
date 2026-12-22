# Tomato AI Platform — Stage 2B Design

This document describes the **current Stage 2B request flow**. No routing policies, circuit breakers, fallback logic, budgets/RPM enforcement, guardrails, semantic cache, or eval runner exist yet (Stage 3+).

## Components

- **Caddy** (`:80`, published to `${HTTP_PORT:-8080}` on the host): the only service exposing a port.
  - `/v1/*` -> `gateway:8000` (with `flush_interval -1` for unbuffered SSE streaming)
  - `/api/*` -> `control-plane:8000`
- **Gateway** (`gateway/`):
  - Holds `GROQ_API_KEY` and `GEMINI_API_KEY` (never passed to `control-plane`, `caddy`, or mocks).
  - Authenticates Bearer API keys on `GET /v1/models` and `POST /v1/chat/completions`.
  - Instantiates one `OpenAICompatibleAdapter` per configured provider (each holding a single shared `httpx.AsyncClient` with trailing-slash `base_url` + relative `chat/completions`).
  - Routes exact model-owner matches to the owning provider (or `DEFAULT_PROVIDER` for `"auto"` / unknown models).
  - Normalizes streamed SSE responses (line-buffered UTF-8 decoding, tool-call `index` fill, `finish_reason: "stop"` -> `"tool_calls"` fix after tool calls, single final `usage` chunk without accumulation, truncation error instead of fabricated `[DONE]`).
  - Enforces `reject_n_not_one` (returns `400 invalid_request_error` with `param="n"` when configured, e.g. Groq).
  - Adds `X-Tomato-Trace-Id`, `X-Tomato-Provider`, `X-Tomato-Cache: MISS`, and `X-Tomato-Fallback: false`.
  - Cancels and closes upstream streams promptly on client disconnect.
- **Control Plane** (`control_plane/`):
  - Runs `shared/migrate.py` and `shared/seed_models.py` on startup before serving traffic.
  - Completely blind to provider API keys.
  - When `EVAL_HOOKS_ENABLED=true`, exposes `/api/eval/team` and `/api/eval/providers` (`404` when disabled).
- **Mock Providers** (`mock_provider/`): under `profiles: ["mock"]`, enabled via `docker-compose.mock.yml` for offline CI and future load tests.
- **PostgreSQL + pgvector**: stores `schema_migrations`, `teams`, `api_keys` (prefix + SHA-256 hash), and `provider_models` (seeded with Dec 2026 list prices).
- **Redis (AOF enabled)**: provisioned with `--appendonly yes` for future stages.

## Configured Model List Prices (as of Dec 2026)

| Provider | Model ID | Input / 1M (USD) | Output / 1M (USD) | Notes |
|---|---|---|---|---|
| `groq` | `openai/gpt-oss-20b` | $0.17 | $0.36 | Free tier: 10 RPM / 100 RPD / 8K TPM / 200K TPD |
| `groq` | `openai/gpt-oss-120b` | $0.33 | $0.71 | Strips `logprobs`, `logit_bias`, `top_logprobs`, `messages[].name`; rejects `n != 1` |
| `gemini` | `gemini-3.1-flash-lite` | $0.25 | $1.50 | Default Gemini model |
| `gemini` | `gemini-3.8-flash` | $0.75 | $3.75 | Doubles to $1.50 / $7.50 on 1 Jan 2027 |

## Request Flow

```mermaid
flowchart LR
    Client --> Caddy
    Caddy -- "/api/*" --> CP["control-plane:8000"]
    Caddy -- "/v1/*" --> GW["gateway:8000"]
    CP -- "migrate + seed + teams/api_keys" --> PG["postgres (pgvector)"]
    GW -- "lookup key_hash (released immediately)" --> PG
    GW -- "OpenAICompatibleAdapter (GROQ_API_KEY)" --> Groq["api.groq.com/openai/v1"]
    GW -- "OpenAICompatibleAdapter (GEMINI_API_KEY)" --> Gemini["generativelanguage.googleapis.com/v1beta/openai/"]
    Redis["redis (AOF on)"]
```

All services configure Docker `json-file` log rotation (`max-size: 10m`, `max-file: 3`). API keys, provider keys, and message contents are never logged.
