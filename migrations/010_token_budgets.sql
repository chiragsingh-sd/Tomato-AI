-- Step 2: M1 API key labels + M3 per-team token budgets and atomic reservations.
ALTER TABLE api_keys
    ADD COLUMN IF NOT EXISTS label TEXT NULL;

ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS token_budget BIGINT NULL CHECK (token_budget IS NULL OR token_budget >= 0);

ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS tokens_used BIGINT NOT NULL DEFAULT 0 CHECK (tokens_used >= 0);

ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS tokens_reserved BIGINT NOT NULL DEFAULT 0 CHECK (tokens_reserved >= 0);
