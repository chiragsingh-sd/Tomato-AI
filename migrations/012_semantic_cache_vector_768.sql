-- Step 4: Upgrade semantic cache embeddings from vector(64) to vector(768)
-- for gemini-embedding-001 (MRL 768d) and add supporting index on request_traces
-- for runtime cache hit-rate aggregation.

DO $$
DECLARE
    v_atttypmod INTEGER;
BEGIN
    SELECT a.atttypmod
    INTO v_atttypmod
    FROM pg_attribute a
    JOIN pg_class c ON c.oid = a.attrelid
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = current_schema()
      AND c.relname = 'response_cache'
      AND a.attname = 'embedding'
      AND NOT a.attisdropped;

    IF v_atttypmod IS DISTINCT FROM 768 THEN
        DROP INDEX IF EXISTS idx_response_cache_semantic_hnsw;
        TRUNCATE TABLE response_cache;
        ALTER TABLE response_cache ALTER COLUMN embedding TYPE vector(768);
        CREATE INDEX IF NOT EXISTS idx_response_cache_semantic_hnsw
            ON response_cache USING hnsw (embedding vector_cosine_ops);
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_request_traces_created_cache_status
    ON request_traces (created_at DESC, cache_status);
