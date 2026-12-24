# Deploying Tomato AI Platform on an Azure Ubuntu VM

This guide deploys the production stack (no mock services, automatic Let's Encrypt HTTPS via Caddy, restart policies, JSON log rotation, and only Caddy exposing ports `80`/`443`).

## 1. Azure VM & DNS Prerequisites
1. Provision an Ubuntu 22.04/24.04 LTS VM on Azure (e.g., `Standard_B2s` or larger).
2. In the Azure Portal **Networking / NSG** rules, allow inbound TCP:
   - `22` (SSH, restricted to your IP)
   - `80` (HTTP — ACME challenge & HTTP->HTTPS redirect)
   - `443` (HTTPS — Caddy TLS)
   - Do **not** open `5432` (Postgres), `6379` (Redis), or `8000` (internal services).
3. Configure a **DNS name label** on the VM's Public IP (e.g., `tomato-ai.<region>.cloudapp.azure.com`).

## 2. Install Docker & Clone Repo
```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
# Re-login so docker group membership takes effect
git clone https://github.com/chiragsingh-sd/Tomato-AI.git
cd Tomato-AI
```

## 3. Configure Production `.env`
```bash
cp .env.example .env
```
Edit `.env` and set:
- `TOMATO_DOMAIN=<your-label>.<region>.cloudapp.azure.com`
- `POSTGRES_PASSWORD=<strong-random-password>`
- `ADMIN_API_KEY=$(openssl rand -hex 32)` (required for `/api/admin/*` and `/dashboard`)
- `GROQ_API_KEY=<your-groq-key>`
- `GEMINI_API_KEY=<your-gemini-key>`
- `EMBEDDING_PROVIDER=gemini`
- `ALLOW_MOCK_HEADERS=false`
- `EVAL_HOOKS_ENABLED=true` (exposes ONLY the 2 brief hooks: `POST /api/eval/team` and `GET /api/eval/providers`)
- `TEST_EVAL_ROUTES_ENABLED=false` (keeps all 16 test-only `/api/eval/*` routes disabled -> `404`)

## 4. Start Production Stack
```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build --wait
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
```
> **Important:** Never run `docker compose down -v` on the live server—that deletes the `postgres` and `caddy_data` volumes.

## 5. Verify Deployment
```bash
# 6/6 containers healthy (caddy, gateway, control-plane, trace-worker, postgres, redis; zero mocks)
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps

# Admin metrics requires X-Admin-Key (401 without it, 200 with it)
curl -i "https://${TOMATO_DOMAIN}/api/admin/metrics/overview"
curl -sS -H "X-Admin-Key: ${ADMIN_API_KEY}" "https://${TOMATO_DOMAIN}/api/admin/metrics/overview" | head -c 300

# Dashboard UI
# Open https://${TOMATO_DOMAIN}/dashboard in a browser and paste ADMIN_API_KEY
```
