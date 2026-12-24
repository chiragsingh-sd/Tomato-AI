CREATE TABLE IF NOT EXISTS ab_experiments (
    id                 BIGSERIAL PRIMARY KEY,
    name               TEXT NOT NULL UNIQUE,
    team_id            BIGINT NULL REFERENCES teams(id) ON DELETE CASCADE,
    variant_a_provider TEXT NOT NULL,
    variant_a_model    TEXT NOT NULL,
    weight_a           INTEGER NOT NULL CHECK (weight_a >= 0 AND weight_a <= 100),
    variant_b_provider TEXT NOT NULL,
    variant_b_model    TEXT NOT NULL,
    weight_b           INTEGER NOT NULL CHECK (weight_b >= 0 AND weight_b <= 100),
    active             BOOLEAN NOT NULL DEFAULT true,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ab_feedback (
    id            BIGSERIAL PRIMARY KEY,
    trace_id      TEXT NOT NULL UNIQUE,
    team_id       BIGINT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    experiment_id BIGINT NOT NULL REFERENCES ab_experiments(id) ON DELETE CASCADE,
    variant       TEXT NOT NULL CHECK (variant IN ('A', 'B')),
    score         INTEGER NOT NULL CHECK (score >= -1 AND score <= 5),
    comment       TEXT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE request_traces ADD COLUMN IF NOT EXISTS ab_experiment_id BIGINT NULL;
ALTER TABLE request_traces ADD COLUMN IF NOT EXISTS ab_variant TEXT NULL;
