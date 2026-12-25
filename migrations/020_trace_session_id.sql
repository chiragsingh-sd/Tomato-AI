-- M8: Optional session_id trace grouping across multi-turn agent calls.

ALTER TABLE request_traces
    ADD COLUMN IF NOT EXISTS session_id TEXT NULL;

CREATE INDEX IF NOT EXISTS idx_request_traces_session_id
    ON request_traces (session_id)
    WHERE session_id IS NOT NULL;
