# Tomato AI Platform — Stage 3 Design

Describes the **current Stage 3 request and resilience flow**. Budgets/billing, RPM enforcement, guardrails, semantic cache, and eval runner are Stage 4+.

## Resilience Flow

1. **Auth & policy lookup:** Gateway authenticates the Bearer key against Postgres (`api_keys` joined with `teams.routing_policy`), resolves `X-Tomato-Policy` (or team policy, or default chain), and releases the DB connection immediately before any upstream call.
2. **Candidate chain:** Explicit non-`auto` model/provider is pinned first, followed by remaining unique providers from the policy. `X-Tomato-Allow-Fallback: false` keeps only the first candidate.
3. **Redis circuit breaker vs. `429` cooldown** (`gateway/app/resilience.py`):
   - **Circuit breaker** (`cb:{provider}:state|failures|open_until|probe`): counts consecutive transient failures (`5xx`, timeout, `httpx.HTTPError`, invalid/non-dict JSON, pre-first-chunk or mid-stream drops). Transitions `open` at `CB_FAILURE_THRESHOLD` for `CB_RECOVERY_TIMEOUT_SECONDS`. On expiry, an atomic Lua script transitions to `half_open` and grants a single probe lock (`NX EX CB_PROBE_TTL_SECONDS`); concurrent requests skip with `cb_probe_busy`.
   - **Rate-limit cooldown** (`rl:{provider}:cooldown_until`): `429` performs **0 retries**, records `Retry-After` cooldown (clamped `[1, RATE_LIMIT_MAX_COOLDOWN_SECONDS]`), and immediately falls back without tripping the CB.
   - **Fail-open:** any `RedisError` logs a warning and returns `allow` so a Redis blip never bricks the gateway.
4. **Retries & deadline:** `400`/`401`/`403`/`404`/`422` and local `n!=1` never retry or fall back. Transient failures retry up to `MAX_RETRIES_PER_PROVIDER` with jittered exponential backoff if `TOTAL_REQUEST_DEADLINE_SECONDS` leaves room for backoff + `0.25s`.
5. **Streaming fallback boundary:** Gateway peeks the first normalized SSE chunk before sending `StreamingResponse`. Failures or truncation before the first chunk trigger retry/fallback. Once chunk 1 is sent, gateway commits to that provider; mid-stream errors emit `upstream_stream_interrupted`, record a CB failure, and stop without `[DONE]`. Client disconnects do **not** record a CB failure.
6. **Headers:** `X-Tomato-Trace-Id`, `X-Tomato-Provider`, `X-Tomato-Cache: MISS`, `X-Tomato-Fallback: true|false`, `X-Tomato-Attempts`.

## Key Resilience Environment Variables

| Variable | Default (live) | Mock override |
|---|---|---|
| `PROVIDER_CONNECT_TIMEOUT_SECONDS` | `5.0` | `5.0` |
| `PROVIDER_REQUEST_TIMEOUT_SECONDS` | `15.0` | `1.5` |
| `PROVIDER_STREAM_READ_TIMEOUT_SECONDS` | `30.0` | `1.5` |
| `TOTAL_REQUEST_DEADLINE_SECONDS` | `30.0` | `4.0` |
| `MAX_RETRIES_PER_PROVIDER` | `1` | `1` |
| `RETRY_BASE_BACKOFF_MS` | `150` | `50` |
| `CB_FAILURE_THRESHOLD` | `3` | `3` |
| `CB_RECOVERY_TIMEOUT_SECONDS` | `30` | `2` |
| `CB_PROBE_TTL_SECONDS` | `15` | `5` |
| `RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS` | `10` | `10` |
| `RATE_LIMIT_MAX_COOLDOWN_SECONDS` | `60` | `60` |

## Configured Model List Prices (Dec 2026)

| Provider | Model ID | Input / 1M (USD) | Output / 1M (USD) | Notes |
|---|---|---|---|---|
| `groq` | `openai/gpt-oss-20b` | $0.17 | $0.36 | Free tier: 10 RPM / 100 RPD / 8K TPM / 200K TPD |
| `groq` | `openai/gpt-oss-120b` | $0.33 | $0.71 | Strips `logprobs`, `logit_bias`, `top_logprobs`, `messages[].name`; rejects `n != 1` |
| `gemini` | `gemini-3.1-flash-lite` | $0.25 | $1.50 | Default Gemini model |
| `gemini` | `gemini-3.8-flash` | $0.75 | $3.75 | Doubles to $1.50 / $7.50 on 1 Jan 2027 |

**Thinking-token billing note (`shared/pricing.py`):** Gemini's OpenAI-compatible endpoint excludes internal thinking tokens from `completion_tokens` while including them in `total_tokens`. `shared/pricing.py` bills `max(completion_tokens, total_tokens - prompt_tokens)` as output tokens without double-counting providers that nest `reasoning_tokens` inside `completion_tokens`.
