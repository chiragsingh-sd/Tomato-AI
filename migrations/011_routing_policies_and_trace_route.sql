-- Step 3: M2 built-in routing policies (cheapest, fastest, best_quality) + M7 trace policy_name.
ALTER TABLE provider_models
    ADD COLUMN IF NOT EXISTS quality_tier INTEGER NOT NULL DEFAULT 50
        CHECK (quality_tier >= 1 AND quality_tier <= 100);

ALTER TABLE provider_models
    ADD COLUMN IF NOT EXISTS latency_prior_ms INTEGER NOT NULL DEFAULT 1000
        CHECK (latency_prior_ms > 0);

ALTER TABLE routing_policies
    ADD COLUMN IF NOT EXISTS strategy TEXT NOT NULL DEFAULT 'manual'
        CHECK (strategy IN ('manual', 'cheapest', 'fastest', 'best_quality'));

INSERT INTO routing_policies (name, candidates, strategy, description)
VALUES
    ('cheapest', '[]'::jsonb, 'cheapest', 'Route by lowest blended token cost'),
    ('fastest', '[]'::jsonb, 'fastest', 'Route by lowest observed/prior latency'),
    ('best_quality', '[]'::jsonb, 'best_quality', 'Route by highest configured quality_tier')
ON CONFLICT (name) DO NOTHING;

ALTER TABLE request_traces
    ADD COLUMN IF NOT EXISTS policy_name TEXT NULL;
