CREATE TABLE IF NOT EXISTS shadow_configs (
    id                 BIGSERIAL PRIMARY KEY,
    team_id            BIGINT NULL REFERENCES teams(id) ON DELETE CASCADE,
    candidate_provider TEXT NOT NULL,
    candidate_model    TEXT NOT NULL,
    sample_rate        NUMERIC(5, 4) NOT NULL DEFAULT 1.0 CHECK (sample_rate >= 0 AND sample_rate <= 1),
    active             BOOLEAN NOT NULL DEFAULT true,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS shadow_runs (
    id                            BIGSERIAL PRIMARY KEY,
    trace_id                      TEXT NOT NULL UNIQUE,
    team_id                       BIGINT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    primary_provider              TEXT NOT NULL,
    primary_model                 TEXT NOT NULL,
    primary_latency_ms            INTEGER NOT NULL DEFAULT 0,
    primary_cost_inr              NUMERIC(14, 6) NOT NULL DEFAULT 0,
    shadow_provider               TEXT NOT NULL,
    shadow_model                  TEXT NOT NULL,
    shadow_status_code            INTEGER NULL,
    shadow_latency_ms             INTEGER NULL,
    shadow_prompt_tokens          INTEGER NOT NULL DEFAULT 0,
    shadow_billable_output_tokens INTEGER NOT NULL DEFAULT 0,
    shadow_cost_inr               NUMERIC(14, 6) NOT NULL DEFAULT 0,
    response_match                BOOLEAN NULL,
    error_code                    TEXT NULL,
    created_at                    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
