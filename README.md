# Tomato AI Platform

Internal OpenAI-compatible LLM gateway shared by product teams, with Postgres (`pgvector`), Redis 7 (AOF), Caddy reverse proxy, async trace worker, admin/observability UIs, automated eval runner, M8 refund-resolution agent, and a read-only MCP server (Docker Compose or run locally against the deployed platform).

## Table of Contents

- [Architecture](#architecture)
- [Live Deployment (Render Single Container)](#live-deployment-render-single-container)
- [Test Credentials](#test-credentials)
- [Feature Status](#feature-status)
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

## Test Credentials

These credentials are for evaluation only and will be revoked after judging. They are intentionally low-privilege: the demo key is rate-limited and budget-capped, and the viewer key is read-only. No admin key or provider secret is stored in this repository.

| Purpose | Value |
|---|---|
| Gateway base URL | `https://tomato-ai-4mib.onrender.com/v1` |
| Demo API key (10 requests/min, ₹5 budget) | `tmt_MxJiOsgOMiDE-WJt5TD8VJVTmrt6F4xSmkqG5f6IGks` |
| Dashboard viewer key (read-only) | `view_PhL9mVzT9EJCck-LaL-rKjUdiJfvTqlERr4osrbKt20` |
| Dashboard | https://tomato-ai-4mib.onrender.com/dashboard |

### How to use them

- **Gateway:** send `Authorization: Bearer <demo key>` to `POST /v1/chat/completions`. Any model name works (`"model": "auto"` routes by the team's policy).
- **Dashboard:** open `/dashboard` and paste the viewer key into the key box (or send it as an `X-Admin-Key` header). It can read metrics, traces, spend by team, cache stats, eval runs, prompts and provider health. Every write route and every non-dashboard admin route returns `403 viewer_read_only`.
- **Your own team:** if you prefer an isolated team, `POST /api/eval/team` (with optional `rpm`, `budget_inr`, `blocked_topics`) returns a fresh `tmt_` API key.

### How the keys are provisioned

On startup, the control plane creates (or updates) a demo team bound to the hash of `DEMO_TEAM_API_KEY`. It sets `rpm` and `budget_inr` from `DEMO_TEAM_RPM` and `DEMO_TEAM_BUDGET_INR`, never logs the raw key and never creates duplicates. `VIEWER_API_KEY` is read from the environment. The admin key (`ADMIN_API_KEY`) is held only in the deployment environment and is never committed.


## Feature Status

| ID | Feature | Status | Where Verified | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | OpenAI-compat gateway, SSE streaming, tool calls, per-team API keys | **Done** | **Live + Local** | `/v1/chat/completions`, `/v1/models`, Groq + Gemini, default `skip_thought_signature_validator` for Gemini, orphan `role:"tool"` `400`. |
| **M2** | Routing policies (`cheapest`, `fastest`, `best_quality`), fallback, retries, CB, chaos header | **Done** | **Live + Local** | Per-`(provider, model)` CB + separate `429` cooldown, bounded wait + LRF probe → `503 providers_busy`, `X-Tomato-Chaos: fail-provider=<csv>`. |
| **M3** | Per-team INR & token budgets, per-key RPM, usage accounting | **Done** | **Live + Local** | Atomic reserve/settle, Gemini thinking tokens billed as output, `429` + `X-Should-Retry: false`, `0` token/INR drift verified live. |
| **M4** | Semantic cache (`pgvector`), threshold & TTL, team isolation, hit-rate metric | **Done** | **Live + Local** | Exact check before embedding, `gemini-embedding-001` (`768d`, `1000 ms` fail-open timeout), post-response `BackgroundTask` store, `HIT`/`HIT_SEMANTIC`/`MISS` verified live. Non-streaming only. |
| **M5** | Guardrails: PII redaction, blocked topics, JSON-schema validation + 1 repair retry | **Done** | **Live + Local** | Pre-provider redaction across all roles + tool args; `blocked_topics` scans `user`/`system`/`developer`/`assistant`/`tool` (keyword-only, misses paraphrases); schema repair unit/mock proven. |
| **M6** | Versioned prompt registry with variables, hot promote, matrix eval runs | **Done** | **Live + Local** | `v1`→`v2` hot promote live, `405` immutability, `400` missing var, 2×2 matrix runner retries `429`/`503` and excludes all-error cells from winners. |
| **M7** | Async traces (Redis Streams → worker → PG) + observability dashboard (`1h` default) | **Done** | **Live + Local** | `p50`/`p95`, error rate, spend by team, `session_id` grouping, redacted previews on write & read, `VIEWER_API_KEY` read-only mode. |
| **M8** | Refund-resolution reference agent (mock orders DB, gateway-only) | **Done** | **Live + Local** | Strict Pydantic `RefundDecision`, `TOM-1001`–`TOM-1005` reset/run API, `approve_refund` + `5/5` session traces verified live. |
| **G1** | Admin UI for teams, keys, budgets, and routing policies | **Done** | **Live + Local** | Served at `/admin` (requires `X-Admin-Key`). |
| **G2** | Load test: 50 concurrent streams, `< 50 ms` p95 overhead | **Partial (NOT MET)** | **Local only** | Measured at `GATEWAY_WORKERS=1`: `2375 ms` (1 team) / `1657 ms` (10 teams) due to DB pool/row-lock contention; uncontended live is `28–46 ms`. |
| **G3** | Shadow traffic to candidate model + comparison report | **Done** | **Live + Local** | Non-stream only, bounded `_SHADOW_SEMAPHORE=4`, primary unaffected; shadow target can hit free-tier `429`/`503`. |
| **Bonus 1** | Read-only MCP server (official Python SDK) | **Done** | **Local / Compose only** | `GET /mcp` returns `404` on Render Free single container; run locally via `--transport stdio` targeting Render `/api/admin/*`. |
| **Bonus 2** | A/B routing with online metrics & feedback | **Done** | **Live + Local** | Weighted sticky split, `POST /v1/feedback`, comparison endpoint. |
| **Bonus 3** | Hindi / Hinglish PII detection (Devanagari digits) | **Done** | **Live + Local** | Devanagari phone masked live; `N=25` benchmark `Precision=1.000`, `Recall=1.000`. |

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
- **Uncontended live Render overhead:** **`28–46 ms`** on non-cached / streaming calls (`auth ~5–9 ms`, `rl ~0.6–0.9 ms`, `redact ~0.02–0.23 ms`, `reserve ~9–16 ms`, `post ~21–33 ms`).
- **Cache miss-path embedding cost:** On a cold miss (after the exact-match SQL check misses), calling `gemini-embedding-001` adds **`~340–485 ms`** to the request (bounded by **`EMBEDDING_TIMEOUT_MS=1000`**, failing open to a cache miss on timeout/error). Exact hits bypass embedding completely, and `cache.store` executes post-response via `BackgroundTask`.

## Test Results

- **Full local offline mock suite (`pytest -q -rs tests/` with `GATEWAY_WORKERS=1`):** **`168 passed, 0 failed, 16 skipped`** (`184` collected, `312.98s`).
  - **All 8 hooks-disabled tests (`TEST_HOOKS_DISABLED=1`, run separately against `EVAL_HOOKS_ENABLED=false`, `TEST_EVAL_ROUTES_ENABLED=false`):** **`8 / 8 passed`** (`7 passed in 6.85s` + `test_step8.py::test_eval_metrics_overview_404_and_dashboard_works_when_hooks_disabled` verified separately).
  - **New final checks:** `tests/test_final_viewer_demo.py` (`2/2` passing: `VIEWER_API_KEY` read-only with `POST` mutation check + idempotent `DEMO_TEAM_API_KEY` seeding) and `tests/test_cleanup_embed.py` (`4/4` passing: `1000 ms` embedding timeout, exact-match checked before embedding, timeout + exception fail-open with mutation check, background `cache.store` post-response).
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

## AI Usage Log

### Tools Used

- Gemini(chat)- Used for architecture planning, compliance audits, debugging , scoping task prompts, reviewing live verificiation results.
- Gemini Helium coding agent over Antigravity IDE- Reading the repo, drafting the code/migration/tests,running local docker compose and pytest checks, executing live verification scripts.

### What AI Did

- Iterated along core services like FastAPI gateway, control plane, trace worker, shared redaction/pricing helpers, SQL migrations,executing live verification scripts, and updating documentation.
- Implemented multi-provider routing (Groq/Gemini), retries/fallback, Redis circuit breakers, RPM and INR budget enforcement, pgvector semantic caching, English + Hindi/Devanagari PII redaction, prompt registry + eval runner, A/B routing, shadow traffic, and the M8 refund-resolution agent
- Generated unit and Compose integration tests, added `--num-teams` to `scripts/load_test.py`, drafted `Caddyfile.render` / `Dockerfile.render` / `render/supervisor.py`, and synced `README.md` and `ARCHITECTURE.md`.

### What I Did

- Defined requirements, architectural constraints, and stage-by-stage scope—keeping the optional MCP server scoped to local deployment to respect free-tier limits, enforcing refund business rules inside database transactions rather than trusting model output, and keeping public evaluation access capped by a strict daily budget.
- Handled manual checks and live operations directly—confirming the GitHub repository was public and created on time, verifying live health checks and root redirects in an incognito window, setting up uptime monitoring, clearing an exposed configuration value, and rotating the live admin credential on Render.
- Enforced honest reporting instead of masking misses—keeping the real load-test gap above the under-50 ms p95 target, highlighting single-team versus multi-team database contention, and clearly separating live-deployed features from local-only ones.
- Directed targeted fixes whenever audits or live checks surfaced bugs, requiring regression tests and live verification before accepting changes.

### Defects AI Introduced That I Caught

- **Silent trace drops after adding session tracking:** Adding a session identifier shifted the database parameter positions in the trace worker, leaving a JSON type cast on the wrong column (the response preview instead of the redaction counts). Four out of five non-JSON turns during a live refund-agent run failed to insert and were silently dropped. Caught it during live session-trace verification, fixed the cast alignment, and added a regression test so all five turns linked cleanly.
- **Pre-staged secret swept into a commit:** A real admin key sitting pre-staged in the example environment template was swept in and pushed during an automated commit. Caught it immediately, cleared the template value, rotated the live admin key on Render (confirming the old key returned 401), and scrubbed the secret across the full Git history so zero hits remained.
- **Duplicate routes and broken root redirect:** Duplicate proxy blocks left the root URL returning an empty 200 response instead of redirecting to the dashboard, and seven A/B and shadow routing endpoints were registered twice verbatim in the control plane (63 registrations for 56 unique endpoints). Caught both during route and proxy audits, deduplicated them, and validated the cleaned proxy configuration.
- **Legacy circuit-breaker keys in provider health:** The admin health endpoint was still reading older provider-level circuit-breaker keys instead of the gateway's actual per-model keys, masking a healthy Gemini model behind stale failures from another model. Updated it to inspect configured provider-and-model buckets dynamically.
- **Eval runner URL and percentile mismatch on Render:** The evaluation runner defaulted to multi-container DNS instead of localhost inside Render's single container—causing 100% connection errors while still falsely recording runs as completed—and passed decimal fractions (0.50 / 0.95) instead of whole percentages (50 / 95) to the percentile calculation. Fixed the internal gateway URL configuration, marked fully errored runs as failed, and corrected the percentile inputs.
- **Stale docs and cross-feature drift:** Audits caught outdated documentation claims (wrong blocked-topic roles, cache bypass rules, older migration range, legacy circuit-breaker keys, and outdated load-test numbers), an unreferenced stray snippet, and a leftover mock-model placeholder in the admin interface. Also caught a contract mismatch where exposing already-redacted trace previews broke an older MCP test expecting preview text not to pass through verbatim.

## Further Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system overview and component layout
- [docs/DESIGN.md](docs/DESIGN.md) — hot-path diagram, circuit-breaker state machine, cache correctness, budget reserve/reconcile, failure matrix, and 10× load-test finding
- [docs/DEPLOY_RENDER.md](docs/DEPLOY_RENDER.md) — Render Free single-container + Neon Postgres + Key Value deployment guide
- [LICENSE](LICENSE) — MIT License
