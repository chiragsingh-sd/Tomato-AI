CREATE TABLE IF NOT EXISTS provider_models (
    id                       BIGSERIAL PRIMARY KEY,
    provider                 TEXT NOT NULL,
    model_id                 TEXT NOT NULL,
    supports_stream          BOOLEAN NOT NULL DEFAULT TRUE,
    supports_tools           BOOLEAN NOT NULL DEFAULT TRUE,
    supports_json            BOOLEAN NOT NULL DEFAULT TRUE,
    input_usd_per_1m         NUMERIC(10, 4) NOT NULL DEFAULT 0,
    output_usd_per_1m        NUMERIC(10, 4) NOT NULL DEFAULT 0,
    reasoning_effort_default TEXT,
    enabled                  BOOLEAN NOT NULL DEFAULT TRUE,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (provider, model_id)
);
