CREATE TABLE IF NOT EXISTS response_cache (
    id                     BIGSERIAL PRIMARY KEY,
    team_id                BIGINT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    scope_hash             TEXT NOT NULL,
    embedder_id            TEXT NOT NULL,
    cache_key              TEXT NOT NULL,
    embedding              vector(64),
    response_body          JSONB NOT NULL,
    provider               TEXT NOT NULL,
    model_id               TEXT NOT NULL,
    prompt_tokens          INTEGER NOT NULL DEFAULT 0,
    billable_output_tokens INTEGER NOT NULL DEFAULT 0,
    expires_at             TIMESTAMPTZ NOT NULL,
    hit_count              INTEGER NOT NULL DEFAULT 0,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (team_id, cache_key)
);

CREATE INDEX IF NOT EXISTS idx_response_cache_exact
    ON response_cache (team_id, scope_hash, embedder_id, cache_key, expires_at);

CREATE INDEX IF NOT EXISTS idx_response_cache_semantic_hnsw
    ON response_cache USING hnsw (embedding vector_cosine_ops);
