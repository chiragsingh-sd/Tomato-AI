# Tomato AI Platform

Internal OpenAI-compatible LLM gateway shared by teams, with Postgres (`pgvector`), Redis 7 (AOF), Caddy reverse proxy, async trace worker, admin/observability UIs, automated eval runner, M8 refund-resolution agent, and a read-only MCP server (Docker Compose).

## Architecture

```mermaid
flowchart LR
    Client["Client / Eval Runner / Refund Agent"] -->|HTTPS / HTTP| Caddy["Caddy Reverse Proxy"]
    Caddy -->|/ /dashboard /admin /api/*| CP["Control Plane (FastAPI)"]
    Caddy -->|/v1/* /health| GW["Gateway (FastAPI)"]
    Caddy -.->|"/mcp* (Compose only)"| MCP["Read-Only MCP Server (Python SDK)"]

    GW -->|Auth, Budgets, Cache, Prompts, A/B, Shadow| PG[("Postgres 16 + pgvector")]
    GW -->|RPM, per-model CB, 429 Cooldown, EWMA, XADD| Redis[("Redis 7 (AOF)")]
    Redis -->|XREADGROUP| TW["Trace Worker"]
    TW -->|INSERT ON CONFLICT| PG

    GW -->|OpenAI-compat| Groq["Groq / mock-a"]
    GW -->|OpenAI-compat| Gemini["Gemini / mock-b"]
    CP --> PG
    CP --> Redis
    MCP -->|Bearer-auth API| CP
```

## Live Deployment (Render Single Container)

- **Live URL:** `https://tomato-ai-4mib.onrender.com`
  - `GET /` → `302` redirect to `/dashboard`
  - `GET /health` → gateway health + deployed `commit` SHA
  - `GET /dashboard` → Observability Dashboard (requires `X-Admin-Key` for `/api/admin/*`)
  - `GET /admin` → Admin UI for teams, keys, budgets, and routing policies (requires `X-Admin-Key`)
  - `POST /v1/chat/completions` → OpenAI-compatible gateway (`Authorization: Bearer tmt_...`)
  - `POST /api/eval/team`, `GET /api/eval/providers` → public eval hooks (`EVAL_HOOKS_ENABLED=true`, `TEST_EVAL_ROUTES_ENABLED=false`)
  - `GET /mcp` → **Docker Compose only** (`404` on Render Free single container — `mcp_server/` is not packaged or started by `Dockerfile.render`).
- **Topology on Render Free:** `Dockerfile.render` + `render/supervisor.py` run `control-plane` (`:8001`), `gateway` (`:8000`, 1 worker, `GATEWAY_INTERNAL_URL=http://127.0.0.1:8000`), `trace-worker`, and `caddy` (`$PORT`) backed by external Neon Postgres (`pgvector`) and Render Key Value (Redis).

## Quickstart

### Offline Mock Mode (CI / Local Verification)

```bash
cp .env.example .env
# Ensure POSTGRES_PASSWORD is set; mock mode uses mock-a and mock-b
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d --wait
pytest -q -rs tests/
python -m evals.runner --dataset evals/datasets/stage6a_core.jsonl
python -m evals.runner --dataset evals/datasets/stage6b_guardrails.jsonl
python scripts/load_test.py --url http://127.0.0.1:8080 --concurrency 50 --requests 100 --stream --num-teams 10
```

### Live Mode (Groq + Gemini)

```bash
cp .env.example .env
# Populate POSTGRES_PASSWORD, ADMIN_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, EMBEDDING_PROVIDER=gemini
docker compose up --build -d --wait
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

### Admin & Reference Agent Endpoints (Require `X-Admin-Key`)

- **Evals:** `GET /api/admin/evals/datasets`, `POST /api/admin/evals/runs`, `GET /api/admin/evals/runs/{run_id}`
- **Traces & Health:** `GET /api/admin/traces` (paginated + filterable incl. `session_id`), `GET /api/admin/traces/{trace_id}` (timing + redacted previews), `GET /api/admin/providers/health` (per-`(provider, model)` rollups)
- **M8 Refund Agent:** `GET /api/admin/agent/orders`, `POST /api/admin/agent/orders/reset` (`TOM-*` demo orders only), `POST /api/admin/agent/refund`

## Contract & Eval Hook `curl` Examples

### 1. Create an Eval Team (`POST /api/eval/team`)

```bash
curl -sS -X POST https://tomato-ai-4mib.onrender.com/api/eval/team \
  -H "Content-Type: application/json" \
  -d '{"rpm": 60, "budget_inr": 25.0, "blocked_topics": ["crypto"]}'
```

### 2. List Configured Providers (`GET /api/eval/providers`)

```bash
curl -sS https://tomato-ai-4mib.onrender.com/api/eval/providers
```

### 3. Chat Completions with `model: "auto"`, Streaming & Tools (`POST /v1/chat/completions`)

```bash
curl -sS -N https://tomato-ai-4mib.onrender.com/v1/chat/completions \
  -H "Authorization: Bearer tmt_YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "stream": true,
    "messages": [{"role": "user", "content": "Check refund eligibility for TOM-1001"}],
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
curl -sS -i https://tomato-ai-4mib.onrender.com/v1/chat/completions \
  -H "Authorization: Bearer tmt_YOUR_KEY" \
  -H "X-Tomato-Chaos: fail-provider=groq" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Say ok"}]}'
```

## Load Test Numbers (Local Docker Compose Mock Mode — NOT Run Against Render Free)

Command: `scripts/load_test.py --url http://127.0.0.1:8080 --concurrency 50 --requests 100 --stream` against `mock-a`.
Direct `mock-a:8001` baseline (`50` concurrent, `100` streams): `baseline_p50_ms=120.74`, `baseline_p95_ms=279.85`.

| Scenario | Error Rate | Throughput | Total p50 / p95 (ms) | TTFT p50 / p95 (ms) | Est. Overhead p50 / p95 (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 team** (`--num-teams 1`) | `0.0` | `77.69 req/s` | `541.63 / 1079.08` | `342.55 / 733.33` | `420.89 / 799.23` |
| **10 teams** (`--num-teams 10`) | `0.0` | `90.53 req/s` | `485.01 / 738.87` | `315.32 / 464.84` | `364.27 / 459.02` |

*(50-team run hit the anti-abuse `EVAL_HOOK_IP_RPM=60` cap after earlier test team creations in the same minute.)*

## Test Results

- **Latest targeted unit & Compose checks:** reported in commit verification (including `test_part2_hindi_pii.py`: `N=25`, `TP=15 FP=0 FN=0 TN=10`, `Precision=1.000`, `Recall=1.000`).
- **Live Render contract & M8 checks:** verified across prompt registry hot-promote, M6b evals (`16/16` passed on `prompt_matrix_live.jsonl`, `cost_per_1k_requests` exact match), traces (`5/5` turns linked via `session_id`, zero PII leaks), usage accuracy (`0` token diff across `20/20` calls), and M8 structured `TOM-*` scenarios.

## Honest Limitations

- **50-stream overhead `p95` exceeds the 50 ms target:** Spreading 50 streams across 10 teams drops overhead `p95` from `799.23 ms` to `459.02 ms` (`total p95` −31.5%, `TTFT p95` −36.6%), confirming Postgres `teams` row-lock contention is a major factor; remaining overhead comes from synchronous Postgres auth/ledger/eval-cap queries on the single local host.
- **MCP server on Render Free:** `mcp_server/` runs cleanly in Docker Compose (`/mcp*`), but is not packaged or started inside the single-container Render deployment (`GET /mcp` returns `404`).
- **Hindi/Hinglish PII detection (`shared/redaction.py`):** Regex + context-keyword based (`Precision=1.000`, `Recall=1.000` on our 25-sample labelled benchmark); unlabelled 10-digit numbers starting with `0-5`, unlabelled lowercase PANs, and spoken-word Hindi digits are intentionally not redacted to avoid false positives on order/invoice IDs.
- **Shadow traffic & semantic cache:** Non-streaming requests only (`stream=true` bypasses cache and does not trigger shadow calls).
- **Eval runner background jobs:** Run in-process via `asyncio.create_task` in `control-plane`; partial-error runs remain `status="completed"` with a non-empty `error` summary due to `eval_runs.status` `CHECK` constraint.
- **Single-node / free-tier hosting:** Render Free runs 1 gateway worker with ephemeral 25 MB Redis (Neon Postgres is durable).

See [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/DESIGN.md](docs/DESIGN.md) for the request flow, circuit-breaker state machine, and architecture walkthrough answers.
