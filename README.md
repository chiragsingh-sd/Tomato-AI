# Tomato AI Platform

Internal OpenAI-compatible LLM gateway shared by teams, with Postgres (`pgvector`), Redis 7 (AOF), Caddy reverse proxy, async trace worker, read-only MCP server, admin/observability UIs, and an offline refund-resolution reference agent.

## Architecture

```mermaid
flowchart LR
    Client["Client / Eval Runner / Refund Agent"] -->|HTTP :8080| Caddy["Caddy Reverse Proxy"]
    Caddy -->|/v1/*| GW["Gateway (FastAPI, 4 workers)"]
    Caddy -->|/api/* /dashboard /admin| CP["Control Plane (FastAPI)"]
    Caddy -->|/mcp*| MCP["Read-Only MCP Server (Python SDK)"]

    GW -->|Auth, Budgets, Cache, Prompts, A/B, Shadow| PG[("Postgres 16 + pgvector")]
    GW -->|RPM, CB, 429 Cooldown, EWMA, XADD| Redis[("Redis 7 (AOF)")]
    Redis -->|XREADGROUP| TW["Trace Worker"]
    TW -->|INSERT ON CONFLICT| PG

    GW -->|OpenAI-compat| Groq["Groq / mock-a"]
    GW -->|OpenAI-compat| Gemini["Gemini / mock-b"]
    CP --> PG
    CP --> Redis
    MCP -->|Bearer-auth API| CP
```

## Quickstart

### Offline Mock Mode (CI / Local Verification)

```bash
cp .env.example .env
# Ensure POSTGRES_PASSWORD is set; mock mode uses mock-a and mock-b
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d --wait
pytest -q -rs tests/
python -m evals.runner --dataset evals/datasets/stage6a_core.jsonl
python -m evals.runner --dataset evals/datasets/stage6b_guardrails.jsonl
```

### Live Mode (Groq + Gemini)

```bash
cp .env.example .env
# Populate POSTGRES_PASSWORD, ADMIN_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, EMBEDDING_PROVIDER=gemini
docker compose up --build -d --wait
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

### UIs & MCP

- Observability Dashboard: `http://localhost:8080/dashboard` (requires `X-Admin-Key` for `/api/admin/*`)
- Admin UI (Teams, Keys, Budgets, Policies): `http://localhost:8080/admin` (requires `X-Admin-Key`)
- Read-only MCP Server: `http://localhost:8080/mcp` (requires `Authorization: Bearer <MCP_API_TOKEN or ADMIN_API_KEY>`)

## Contract & Eval Hook `curl` Examples

### 1. Create an Eval Team (`POST /api/eval/team`)

```bash
curl -sS -X POST http://localhost:8080/api/eval/team \
  -H "Content-Type: application/json" \
  -d '{"rpm": 60, "budget_inr": 25.0, "blocked_topics": ["crypto"]}'
```

### 2. List Configured Providers (`GET /api/eval/providers`)

```bash
curl -sS http://localhost:8080/api/eval/providers
```

### 3. Chat Completions with `model: "auto"`, Streaming & Tools (`POST /v1/chat/completions`)

```bash
curl -sS -N http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer tmt_YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "stream": true,
    "messages": [{"role": "user", "content": "Check refund eligibility for ORD-1001"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "lookup_order",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}
      }
    }]
  }'
```

### 4. Chaos Fallback Header (`X-Tomato-Chaos: fail-provider=<name>`)

```bash
curl -sS -i http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer tmt_YOUR_KEY" \
  -H "X-Tomato-Chaos: fail-provider=groq" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Say ok"}]}'
```

## Live URL, Test Counts & Load Numbers

- **Public URL status:** Not deployed to a public host from this repository; verified locally via Caddy at `http://localhost:8080` (production compose `Caddyfile.prod` + `docker-compose.prod.yml` are included for host deployment).
- **Latest offline test suite (`pytest -q -rs --tb=short tests/`):** **131 passed, 15 skipped, 0 failed** (the 15 skips are 7 live-API tests gated by `RUN_LIVE_LLM_TESTS=1` and 8 hooks-disabled tests gated by `EVAL_HOOKS_ENABLED=false` + `TEST_HOOKS_DISABLED=1`).
- **Load test (`scripts/load_test.py`, `concurrency=50`, `requests=100`, `stream=true` against `mock-a`):**
  - 1 `uvicorn` worker (`httpx` `max_keepalive=20`): overhead `p50=809.75 ms`, `p95=1934.18 ms`, `error_rate=0.0`, `28.52 req/s`.
  - 4 `uvicorn` workers (`httpx` `max_connections=200`, `max_keepalive_connections=100`): overhead `p50=216.66 ms`, `p95=1482.70 ms`, `error_rate=0.0`, `45.94 req/s`.

## Honest Limitations

- **50-stream single-team overhead `p95` (`1482.70 ms`) exceeds the 50 ms target:** 50 concurrent streams sharing one `team_id` serialize on the Postgres `teams` row lock (`UPDATE teams SET reserved_inr = ...`) and `is_eval` daily spend query.
- **Hindi/Hinglish PII detection (`shared/redaction.py`):** Regex + context-keyword based (`Precision=1.000`, `Recall=1.000` on our 25-sample labelled benchmark); unlabelled 10-digit numbers starting with `0-5`, unlabelled lowercase PANs, and spoken-word Hindi digits are intentionally not redacted to avoid false positives on order/invoice IDs.
- **Shadow traffic & semantic cache:** Both apply to non-streaming requests only (`stream=true` bypasses cache and does not trigger shadow calls).
- **Single-node deployment:** Docker Compose runs single instances of Postgres and Redis on one host.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the detailed request flow and architecture walkthrough answers.
