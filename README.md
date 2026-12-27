# Tomato AI Platform

Internal OpenAI-compatible LLM gateway shared by product teams, with Postgres (`pgvector`), Redis 7 (AOF), Caddy reverse proxy, async trace worker, admin/observability UIs, automated eval runner, M8 refund-resolution agent, and a read-only MCP server (Docker Compose or run locally against the deployed platform).

## Table of Contents

- [Architecture](#architecture)
- [Live Deployment (Render Single Container)](#live-deployment-render-single-container)
- [Bonus Features: Live vs Local Only](#bonus-features-live-vs-local-only)
- [Quickstart](#quickstart)
- [Security Note: `EVAL_HOOKS_ENABLED`](#security-note-eval_hooks_enabled)
- [Contract & Eval Hook `curl` Examples](#contract--eval-hook-curl-examples)
- [Running the Read-Only MCP Server Locally Against Render](#running-the-read-only-mcp-server-locally-against-render)
- [Load Test Method & Numbers (`GATEWAY_WORKERS=1`)](#load-test-method--numbers-gateway_workers1)
- [Test Results](#test-results)
- [Honest Limitations](#honest-limitations)
- [Further Documentation](#further-documentation)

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
  - `GET /dashboard` → Observability Dashboard (default window: **last 1 hour**; requires `X-Admin-Key` for `/api/admin/*`)
  - `GET /admin` → Admin UI for teams, keys, budgets, and routing policies (requires `X-Admin-Key`)
  - `POST /v1/chat/completions` → OpenAI-compatible gateway (`Authorization: Bearer tmt_...`)
  - `POST /api/eval/team`, `GET /api/eval/providers` → public eval hooks (`EVAL_HOOKS_ENABLED=true`, `TEST_EVAL_ROUTES_ENABLED=false`)
  - `GET /mcp` → **Docker Compose only** (`404` on Render Free single container — run `mcp_server/` locally against Render as shown below).
- **Topology on Render Free:** `Dockerfile.render` + `render/supervisor.py` run `control-plane` (`:8001`), `gateway` (`:8000`, 1 worker, `GATEWAY_INTERNAL_URL=http://127.0.0.1:8000`), `trace-worker`, and `caddy` (`$PORT`) backed by external Neon Postgres (`pgvector`) and Render Key Value (Redis).

## Bonus Features: Live vs Local Only

| Feature | Where It Works | Status / Notes |
| :--- | :--- | :--- |
| **Hindi / Hinglish PII detection** (`shared/redaction.py`) | **Live + Local** | Devanagari digits masked live (`leaked_devanagari=False`); `N=25` benchmark `Precision=1.000`, `Recall=1.000`. |
| **A/B routing** (`/api/admin/ab/*`) | **Live + Local** | Weighted split, feedback, and variant comparison verified live (under burst, free-tier upstream returned `503` on one probe). |
| **Shadow traffic (G3)** (`/api/admin/shadow/*`) | **Live + Local** | Bounded `_SHADOW_SEMAPHORE=4`, primary response unaffected; shadow target can hit free-tier `429`/`503`. |
| **Read-only MCP server** (`mcp_server/server.py`, official Python SDK) | **Local / Compose only** | `GET /mcp` returns `404` on Render Free single container; run locally via `--transport stdio` targeting Render's `/api/admin/*`. |
| **Automated eval runner** (`evals/runner.py`) | **Live + Local** | Matrix jobs run on Render via `/api/admin/evals/*` and standalone CLI runs locally in mock/live modes. |

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/chiragsingh-sd/Tomato-AI.git
cd Tomato-AI
cp .env.example .env
```

### 2. Offline Mock Mode (CI / Local Verification)

```bash
# Ensure POSTGRES_PASSWORD is set in .env; mock mode uses mock-a and mock-b
docker compose -f docker-compose.yml -f docker-compose.mock.yml up --build -d --wait
pytest -q -rs tests/
python -m evals.runner --dataset evals/datasets/stage6a_core.jsonl
python -m evals.runner --dataset evals/datasets/stage6b_guardrails.jsonl
python scripts/load_test.py --url http://127.0.0.1:8080 --concurrency 50 --requests 100 --warmup 5 --stream --num-teams 10
```

### 3. Live Mode (Groq + Gemini)

```bash
# Populate POSTGRES_PASSWORD, ADMIN_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, EMBEDDING_PROVIDER=gemini
docker compose up --build -d --wait
RUN_LIVE_LLM_TESTS=1 pytest -v -rs tests/test_stage2b_live.py
```

### Admin & Reference Agent Endpoints (Require `X-Admin-Key`)

- **Evals:** `GET /api/admin/evals/datasets`, `POST /api/admin/evals/runs`, `GET /api/admin/evals/runs/{run_id}` (cells with 0 non-error cases are excluded from `fastest_p95` / `lowest_cost` / `best_accuracy`, flagged in `cells_with_errors`, and transient `429`/`503` cases are retried with backoff before scoring).
- **Traces & Health:** `GET /api/admin/traces` (paginated + filterable incl. `session_id`), `GET /api/admin/traces/{trace_id}` (timing + previews redacted on write and read), `GET /api/admin/providers/health` (per-`(provider, model)` rollups).
- **M8 Refund Agent:** `GET /api/admin/agent/orders`, `POST /api/admin/agent/orders/reset` (`TOM-*` demo orders only), `POST /api/admin/agent/refund`.

## Security Note: `EVAL_HOOKS_ENABLED`

Because the evaluation contract requires automated graders to provision isolated teams and inspect configured providers without an admin key, the public Render deployment runs with **`EVAL_HOOKS_ENABLED=true`**.

- **Exposed without auth:** **only** `POST /api/eval/team` and `GET /api/eval/providers`.
- **Disabled in production:** **`TEST_EVAL_ROUTES_ENABLED=false`** disables all other `/api/eval/*` helper routes (`404`). All `/api/admin/*` routes require `X-Admin-Key` (`401` if missing/wrong, `503` if unset).
- **Abuse & spend risk mitigations:** `POST /api/eval/team` enforces IP RPM (`EVAL_HOOK_IP_RPM`), max RPM (`EVAL_TEAM_MAX_RPM`), max budget (`EVAL_TEAM_MAX_BUDGET_INR`), and max token budget (`EVAL_TEAM_MAX_TOKEN_BUDGET`). Every gateway request from an eval team also checks the global daily INR cap (`EVAL_DAILY_BUDGET_CAP_INR`). Do **not** deploy with `EVAL_HOOKS_ENABLED=true` on a production tenant gateway without removing or protecting those two routes.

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

## Running the Read-Only MCP Server Locally Against Render

`mcp_server/` uses the official Python MCP SDK (`mcp==1.30.0`, strictly pinned in `mcp_server/requirements.txt`) and exposes 6 read-only observability tools: `top_spending_team_yesterday`, `team_spend`, `provider_health`, `cache_stats`, `slowest_routes`, and `explain_trace`.

```bash
pip install -r mcp_server/requirements.txt
export TOMATO_BASE_URL="https://tomato-ai-4mib.onrender.com"
export TOMATO_ADMIN_KEY="<your-admin-api-key>"

# Option A: Run as a stdio MCP server for Claude Desktop / Cursor / MCP clients
python -m mcp_server.server --transport stdio

# Option B: Quick one-shot read-only tool call
python -c "import asyncio, json; from mcp_server.server import provider_health; print(json.dumps(asyncio.run(provider_health()), indent=2))"
```

Example output (captured directly against `https://tomato-ai-4mib.onrender.com`):

```json
{
  "providers": {
    "groq": {
      "state": "closed",
      "consecutive_failures": 0,
      "open_until": null,
      "cooldown_until": null,
      "models": {
        "openai/gpt-oss-20b": {
          "state": "closed",
          "consecutive_failures": 0,
          "requests": 93,
          "open_until": null,
          "cooldown_until": null,
          "last_failure_ts": null
        },
        "openai/gpt-oss-120b": {
          "state": "closed",
          "consecutive_failures": 0,
          "requests": 66,
          "open_until": null,
          "cooldown_until": null,
          "last_failure_ts": null
        }
      }
    },
    "gemini": {
      "state": "closed",
      "consecutive_failures": 0,
      "open_until": null,
      "cooldown_until": null,
      "models": {
        "gemini-3.1-flash-lite": {
          "state": "closed",
          "consecutive_failures": 0,
          "requests": 97,
          "open_until": null,
          "cooldown_until": null,
          "last_failure_ts": 1798227261.8659
        }
      }
    }
  }
}
```

## Load Test Method & Numbers (`GATEWAY_WORKERS=1`)

Measured locally in Docker Compose mock mode (**not** run against Render Free) with **`GATEWAY_WORKERS=1`** (matching Render's single worker), **unlimited mock provider concurrency**, **50 concurrent SSE streams**, **100 requests**, and **warm-up = 5**.

- **Machine:** `Windows 11 Home Single Language | AMD Ryzen 5 4600H | 6 Cores / 12 Logical | 15.4 GB RAM`
- **Command:** `python scripts/load_test.py --url http://127.0.0.1:8080 --concurrency 50 --requests 100 --warmup 5 --stream --num-teams <1|10>`
- **Overhead Formula:** `overhead_ms = max(0, total_server_ms - upstream_ms - queue_wait_ms)` (measured server-side via `X-Tomato-Overhead-Ms`; `queue_wait_ms` was `0.0` at p50/p95/p99 across both runs). Per-phase timings come from `X-Tomato-Phase-Ms` (`post` runs in background after SSE close).

| Scenario | Error Rate | Throughput | Total p50 / p95 / p99 (ms) | TTFT p50 / p95 / p99 (ms) | Server Overhead p50 / p95 / p99 (ms) | Dominant Phases (`p50 / p95` ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1 team** (`--num-teams 1`) | `0.0` | `23.47 req/s` | `1779.40 / 3196.88 / 3792.97` | `1399.19 / 2775.05 / 3156.56` | `1104.0 / 2375.0 / 2567.0` | `reserve`: `392.51 / 1378.05`, `auth`: `162.23 / 649.68`, `rl`: `14.66 / 37.31`, `redact`: `0.05 / 0.09` |
| **10 teams** (`--num-teams 10`) | `0.0` | `31.50 req/s` | `1435.62 / 2006.00 / 2237.79` | `1043.15 / 1755.22 / 2053.68` | `857.0 / 1657.0 / 1878.0` | `reserve`: `271.97 / 876.78`, `auth`: `44.29 / 546.65`, `rl`: `7.04 / 25.26`, `redact`: `0.04 / 0.06` |

- **`< 50 ms` p95 overhead target under 50 concurrent streams:** **NOT MET** (`2375 ms` for 1 team, `1657 ms` for 10 teams).
- **Cause:** Per-team Postgres `UPDATE teams` row-lock contention (`reserve` dominates and drops **−36.4% p95** across 10 teams) combined with single-worker (`GATEWAY_WORKERS=1`) `asyncpg` pool saturation (`max_size=10`, Render Free `4`) across sequential pre-flight DB round-trips (`auth`, eval cap, routing/A/B, estimate, reserve). No in-process auth cache was added because `gateway` and `control-plane` are separate processes (see [docs/DESIGN.md](docs/DESIGN.md#what-breaks-first-at-10x-load-test-finding)).
- **Uncontended live Render overhead:** **`28–46 ms`** on non-cached / streaming calls (`auth ~5 ms`, `rl ~0.7 ms`, `redact ~0.02–0.23 ms`, `reserve ~9–10 ms`, `post ~21–23 ms`). Embedding lookups on cache misses are bounded to `EMBEDDING_TIMEOUT_MS=450` (fail-open to cache miss), exact-match DB lookup runs before any embedding call, and `cache.store` executes post-response via `BackgroundTask`.

## Test Results

- **Full local offline mock suite (`pytest -q -rs tests/` with `GATEWAY_WORKERS=1`):** **`165 passed, 1 transient ReadTimeout, 16 skipped`** on the full pass (`182` collected, interrupted by a 1h+ host sleep); re-running `tests/test_step2.py` immediately after passed **`4 passed, 1 skipped in 23.17s`** (**`166 / 166` runnable tests passing, `0` code failures**).
  - **All 8 previously failing tests resolved:** fixed `/api/eval/providers/health/reset` to scan/delete per-`(provider, model)` `cb:*` and `rl:*` keys (`control_plane/app/main.py`) and updated 7 stale assertions (`test_contract_fixes.py:396`, `test_stage3.py:288`, `test_stage3.py:569`, `test_stage4.py:274`, `test_stage5a.py:159`, `test_stage5a.py:225`, `evals/datasets/stage6a_core.jsonl:6`).
  - **New embedding hot-path tests:** `tests/test_cleanup_embed.py` (`4/4` passing: `450 ms` default timeout, exact-match checked before embedding, timeout + exception fail-open with mutation check, background `cache.store` post-response).
  - **16 skipped tests (all expected by environment flags):**
    - **7 live LLM** (`tests/test_stage2b_live.py`): skipped unless `RUN_LIVE_LLM_TESTS=1` so offline CI never burns free-tier Groq/Gemini quota.
    - **8 hooks-disabled** (`TEST_HOOKS_DISABLED=1`: `test_stage1.py`, `test_stage4.py`, `test_stage5a.py`, `test_stage5b.py`, `test_stage6a.py`, `test_step2.py`, `test_step4.py`, `test_step8.py`): run separately against a stack booted with `EVAL_HOOKS_ENABLED=false` to verify test/eval routes return `404` while admin routes remain active.
    - **1 Render container smoke** (`tests/test_render_container.py`): skipped unless `RENDER_TEST_URL` points to a running single-container `Dockerfile.render` instance.

## Honest Limitations

- **Single-worker DB contention (`reserve` + `auth`):** At 50 concurrent streams with `GATEWAY_WORKERS=1` and `asyncpg` `max_size=10` (Render Free uses `4`), server overhead `p95` exceeds 50 ms (`2375 ms` 1-team / `1657 ms` 10-team). See [docs/DESIGN.md](docs/DESIGN.md#what-breaks-first-at-10x-load-test-finding) for the full phase breakdown and 10× scaling plan.
- **MCP server on Render Free:** Runs locally against Render or in Docker Compose (`/mcp*`), not packaged inside `Dockerfile.render`.
- **Gemini cross-provider tool follow-ups:** `shared/providers.py` defaults `inject_missing_thought_signature=True` (using `skip_thought_signature_validator` per [Google's thought-signatures docs](https://ai.google.dev/gemini-api/docs/thought-signatures) and [OpenAI compatibility docs](https://ai.google.dev/gemini-api/docs/openai)) for Gemini targets only when a real signature is missing. Bypassing signature validation preserves cross-provider continuity but can reduce multi-turn reasoning quality compared to echoing an original Gemini signature.
- **Hindi/Hinglish PII detection (`shared/redaction.py`):** Regex + context-keyword based (`Precision=1.000`, `Recall=1.000` on the 25-sample labelled benchmark); unlabelled 10-digit numbers starting with `0–5`, unlabelled lowercase PANs, and spoken-word Hindi digits are intentionally skipped to avoid false positives.
- **Cache & shadow traffic:** Non-streaming requests only (`stream=true` bypasses cache and does not trigger shadow calls). Semantic cosine threshold `0.95` can still match subtle polarity flips lacking numeric differences.
- **Free-tier upstream quotas:** Groq/Gemini free-tier 429s can trigger `503 providers_busy` under bursty traffic; Render Free runs 1 gateway worker with ephemeral 25 MB Redis (Neon Postgres is durable).

## Further Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system overview and component layout
- [docs/DESIGN.md](docs/DESIGN.md) — hot-path diagram, circuit-breaker state machine, cache correctness, budget reserve/reconcile, failure matrix, and 10× load-test finding
- [docs/DEPLOY_RENDER.md](docs/DEPLOY_RENDER.md) — Render Free single-container + Neon Postgres + Key Value deployment guide
- [LICENSE](LICENSE) — MIT License
