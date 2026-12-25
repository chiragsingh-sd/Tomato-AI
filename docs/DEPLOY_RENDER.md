# Deploying Tomato AI on Render Free Tier

Single-container deployment (`Dockerfile.render`) running **Caddy + Gateway (1 worker) + Control Plane + Trace Worker** inside one Render Web Service (`<= 512 MB` RAM), backed by **Neon Postgres (`pgvector`)** and **Render Free Key Value (Redis)**.

## Architecture in Single-Container Mode

- **Caddy** (`Caddyfile.render`, `admin off`) listens on `0.0.0.0:$PORT` and proxies:
  - `/v1/*` → `127.0.0.1:8000` (`gateway`, `--workers 1`, `flush_interval -1`)
  - `/api/*`, `/dashboard*`, `/admin*` → `127.0.0.1:8001` (`control-plane`, `--workers 1`)
- **Control Plane** starts first, runs SQL migrations (`001`–`018` via `pg_advisory_xact_lock`) and seeds `provider_models`, then **Gateway**, **Trace Worker**, and **Caddy** start.
- **Fail-fast supervisor** (`render/supervisor.py`): if any of the 4 processes exits, the container terminates the remaining processes and exits `1` so Render restarts the service automatically.

## Step 1: Create Neon Postgres Database (`pgvector`)

1. Sign in to [Neon](https://console.neon.tech) and create a **Free** project (choose a region close to your Render region, e.g. `aws-us-east-1` or `aws-ap-southeast-1`).
2. Copy the **Connection String** (both **Pooled** `-pooler` and **Direct** work; `shared/db_url.py` strips libpq-only `channel_binding=require`, sets `ssl="require"`, disables prepared-statement caching via `statement_cache_size=0` for PgBouncer transaction pooling, and `shared/migrate.py` uses transaction-scoped `pg_advisory_xact_lock`).
3. Verify `pgvector` is available (it is pre-installed on Neon; `migrations/001_init.sql` runs `CREATE EXTENSION IF NOT EXISTS vector;` automatically on boot).

## Step 2: Create Render Key Value (Free Redis)

1. In the [Render Dashboard](https://dashboard.render.com), click **New +** → **Key Value**.
2. Choose **Free** tier (25 MB, ephemeral — no persistence across restarts) in the **same region** as your Web Service.
3. Click **Create Key Value** and copy the **Internal Redis URL** (`redis://red-...:6379`).

### What happens if Render Free Key Value gets wiped / restarted?
- **Auth, budgets, usage ledger, semantic cache, prompt definitions, A/B configs, shadow configs, and persisted traces** are in Neon Postgres and are **unaffected**.
- **Per-key RPM windows (`rpm:key:*`)** reset for the current 60-second bucket (fails open).
- **Circuit breakers (`cb:*`) and 429 cooldowns (`rl:*`)** reset to `closed`.
- **`fastest` EWMA latencies (`lat:ewma:*`)** fall back to `latency_prior_ms` in Postgres until `FASTEST_MIN_SAMPLES` (`3`) new requests arrive.
- **Prompt version cache (`prompt:ver:*`)** misses and reloads cleanly from Postgres.
- **Redis Stream (`tomato:traces`)**: any unconsumed trace events still sitting in Redis at the moment of the wipe are lost, and `trace-worker` automatically recreates the `trace-writers` consumer group (`NOGROUP` recovery) without crashing.

## Step 3: Create the Render Web Service

1. In Render Dashboard, click **New +** → **Web Service** and connect your GitHub repository.
2. Configure **Service Settings**:
   - **Language / Runtime:** `Docker`
   - **Branch:** `main`
   - **Dockerfile Path:** `./Dockerfile.render`
   - **Instance Type:** `Free` (512 MB RAM, 0.1 CPU)
3. Add **Environment Variables** (all required unless marked default):

| Key | Value / Source |
|---|---|
| `DATABASE_URL` | Neon Postgres connection string (`postgresql://...neon.tech/neondb?sslmode=require`) |
| `REDIS_URL` | Render Key Value **Internal Redis URL** (`redis://red-...:6379`) |
| `GROQ_API_KEY` | Your Groq API key |
| `GEMINI_API_KEY` | Your Gemini API key |
| `ADMIN_API_KEY` | Strong random secret (used for `/admin`, `/dashboard`, and `/api/admin/*`) |
| `PROVIDERS_CONFIG` | JSON config for `groq` and `gemini` (copy from `.env.example`, no mock providers) |
| `DEFAULT_PROVIDER` | `groq` |
| `EMBEDDING_PROVIDER` | `gemini` |
| `EVAL_HOOKS_ENABLED` | `true` (exposes only `POST /api/eval/team` and `GET /api/eval/providers`) |
| `TEST_EVAL_ROUTES_ENABLED` | `false` (disables all other `/api/eval/*` test routes) |
| `ALLOW_MOCK_HEADERS` | `false` |
| `DB_POOL_MIN_SIZE` | `1` |
| `DB_POOL_MAX_SIZE` | `4` |

4. Set **Health Check Path** to `/api/eval/providers` (or `/api/health`).
5. Click **Create Web Service**. Render injects `PORT` automatically and Caddy binds `0.0.0.0:$PORT`.

## Step 4: Verify Live Deployment

```bash
export LIVE_URL="https://<your-service>.onrender.com"

# 1. Public brief eval hooks (200)
curl -sS "$LIVE_URL/api/eval/providers"
curl -sS -X POST "$LIVE_URL/api/eval/team" -H "Content-Type: application/json" -d '{}'

# 2. Test-only eval routes must be disabled (404)
curl -i -sS "$LIVE_URL/api/eval/traces"

# 3. Chat completion + Chaos fallback
curl -sS -i -X POST "$LIVE_URL/v1/chat/completions" \
  -H "Authorization: Bearer tmt_YOUR_KEY" \
  -H "X-Tomato-Chaos: fail-provider=groq" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Say ok"}]}'
```
