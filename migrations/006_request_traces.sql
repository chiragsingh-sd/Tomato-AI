CREATE TABLE IF NOT EXISTS request_traces (
    id                     BIGSERIAL PRIMARY KEY,
    trace_id               TEXT NOT NULL UNIQUE,
    team_id                BIGINT REFERENCES teams(id) ON DELETE SET NULL,
    status_code            INTEGER NOT NULL,
    outcome                TEXT NOT NULL,
    requested_model        TEXT,
    provider               TEXT,
    model_id               TEXT,
    cache_status           TEXT NOT NULL DEFAULT 'MISS',
    fallback_used          BOOLEAN NOT NULL DEFAULT false,
    attempts               TEXT NOT NULL DEFAULT '',
    is_stream              BOOLEAN NOT NULL DEFAULT false,
    latency_ms             INTEGER NOT NULL DEFAULT 0,
    prompt_tokens          INTEGER NOT NULL DEFAULT 0,
    billable_output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_inr               NUMERIC(14, 6) NOT NULL DEFAULT 0,
    error_code             TEXT,
    prompt_preview         TEXT,
    response_preview       TEXT,
    redacted_counts        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_request_traces_team_created
    ON request_traces (team_id, created_at DESC);
