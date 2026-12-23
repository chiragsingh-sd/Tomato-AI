ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS output_guardrail_mode TEXT NOT NULL DEFAULT 'off'
        CHECK (output_guardrail_mode IN ('off', 'block', 'redact'));

ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS blocked_output_topics TEXT[] NOT NULL DEFAULT '{}';

ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS redact_output_secrets BOOLEAN NOT NULL DEFAULT false;
