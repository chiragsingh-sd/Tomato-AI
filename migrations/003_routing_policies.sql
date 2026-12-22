CREATE TABLE IF NOT EXISTS routing_policies (
    name        TEXT PRIMARY KEY,
    candidates  JSONB NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO routing_policies (name, candidates, description)
VALUES ('default', '[]'::jsonb, 'Default configured provider order starting at DEFAULT_PROVIDER')
ON CONFLICT (name) DO NOTHING;

ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS routing_policy TEXT REFERENCES routing_policies(name);
