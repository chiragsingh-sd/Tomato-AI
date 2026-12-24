-- Step 5: Track JSON-schema validation repair attempts on request_traces.

ALTER TABLE request_traces
    ADD COLUMN IF NOT EXISTS schema_repair_attempted BOOLEAN NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS schema_repaired BOOLEAN NOT NULL DEFAULT false;
