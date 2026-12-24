-- Step 6: Prompt Registry (prompts + prompt_versions) and trace attribution.

CREATE TABLE IF NOT EXISTS prompts (
    name           TEXT PRIMARY KEY,
    description    TEXT NOT NULL DEFAULT '',
    active_version INTEGER NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS prompt_versions (
    id          BIGSERIAL PRIMARY KEY,
    prompt_name TEXT NOT NULL REFERENCES prompts(name) ON DELETE CASCADE,
    version     INTEGER NOT NULL CHECK (version >= 1),
    template    TEXT NOT NULL,
    variables   JSONB NOT NULL DEFAULT '[]'::jsonb,
    model_hint  TEXT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (prompt_name, version)
);

CREATE INDEX IF NOT EXISTS idx_prompt_versions_name_version
    ON prompt_versions (prompt_name, version DESC);

ALTER TABLE request_traces
    ADD COLUMN IF NOT EXISTS prompt_name TEXT NULL,
    ADD COLUMN IF NOT EXISTS prompt_version INTEGER NULL;
