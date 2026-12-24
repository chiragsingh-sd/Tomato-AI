-- Step 7: Persisted cross-model prompt evaluation matrix runs.

CREATE TABLE IF NOT EXISTS eval_runs (
    id              TEXT PRIMARY KEY,
    status          TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    dataset_name    TEXT NOT NULL,
    prompt_name     TEXT NOT NULL,
    prompt_versions JSONB NOT NULL DEFAULT '[]'::jsonb,
    models          JSONB NOT NULL DEFAULT '[]'::jsonb,
    config          JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary         JSONB NULL,
    results         JSONB NULL,
    error           TEXT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at      TIMESTAMPTZ NULL,
    completed_at    TIMESTAMPTZ NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at
    ON eval_runs (created_at DESC);
