from functools import lru_cache

from pydantic_settings import BaseSettings

from shared.providers import ProviderConfig, parse_providers


class Settings(BaseSettings):
    database_url: str
    redis_url: str = "redis://redis:6379/0"
    providers_config: str
    default_provider: str = "mock-a"
    upstream_timeout_seconds: float = 60.0
    provider_connect_timeout_seconds: float = 5.0
    provider_request_timeout_seconds: float = 15.0
    provider_stream_read_timeout_seconds: float = 30.0
    total_request_deadline_seconds: float = 30.0
    max_retries_per_provider: int = 1
    retry_base_backoff_ms: int = 150
    cb_failure_threshold: int = 3
    cb_min_request_volume: int = 5
    cb_recovery_timeout_seconds: int = 30
    cb_probe_ttl_seconds: int = 15
    cb_half_open_max_probes: int = 1
    cb_half_open_success_threshold: int = 2
    rate_limit_default_cooldown_seconds: int = 5
    rate_limit_max_cooldown_seconds: int = 30
    cooldown_wait_max_seconds: float = 3.0
    model_max_concurrency: int = 4
    model_queue_wait_seconds: float = 2.0
    chaos_affects_shared_cb: bool = False
    latency_ewma_alpha: float = 0.3
    fastest_min_samples: int = 3
    latency_ewma_ttl_seconds: int = 86400
    usd_to_inr_rate: str = "92.74"
    eval_daily_budget_cap_inr: float = 500.0
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    cache_similarity_threshold: float = 0.95
    embedding_provider: str = "local_hash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    embedding_timeout_ms: int = 3000
    embedding_base_url: str = "https://generativelanguage.googleapis.com"
    gemini_api_key: str = ""
    traces_enabled: bool = True
    traces_stream_key: str = "tomato:traces"
    traces_stream_maxlen: int = 10000
    traces_include_previews: bool = True
    traces_preview_max_chars: int = 240
    output_guardrail_fail_mode: str = "open"
    allow_mock_headers: bool = False

    @property
    def providers(self) -> list[ProviderConfig]:
        return parse_providers(self.providers_config)


@lru_cache
def get_settings() -> Settings:
    return Settings()
