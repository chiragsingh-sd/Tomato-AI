CREATE TABLE IF NOT EXISTS usage_ledger (
    id                        BIGSERIAL PRIMARY KEY,
    trace_id                  TEXT NOT NULL UNIQUE,
    team_id                   BIGINT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    provider                  TEXT NOT NULL,
    model_id                  TEXT NOT NULL,
    prompt_tokens             INTEGER NOT NULL DEFAULT 0,
    visible_completion_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens          INTEGER NOT NULL DEFAULT 0,
    billable_output_tokens    INTEGER NOT NULL DEFAULT 0,
    cost_usd                  NUMERIC(14, 8) NOT NULL DEFAULT 0,
    cost_inr                  NUMERIC(14, 6) NOT NULL DEFAULT 0,
    created_at                TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_usage_ledger_team_created
    ON usage_ledger (team_id, created_at DESC);

ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS spent_inr NUMERIC(14, 6) NOT NULL DEFAULT 0;
