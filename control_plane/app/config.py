from functools import lru_cache

from pydantic_settings import BaseSettings

from shared.providers import ProviderConfig, parse_providers


class Settings(BaseSettings):
    database_url: str
    redis_url: str = "redis://redis:6379/0"
    eval_hooks_enabled: bool = False
    test_eval_routes_enabled: bool = False
    admin_api_key: str = ""
    eval_team_default_rpm: int = 30
    eval_team_max_rpm: int = 120
    eval_team_default_budget_inr: float = 10.0
    eval_team_max_budget_inr: float = 100.0
    eval_team_max_token_budget: int = 100_000
    eval_daily_budget_cap_inr: float = 500.0
    providers_config: str
    migrations_dir: str = "/app/migrations"
    gateway_internal_url: str = "http://gateway:8000"
    evals_datasets_dir: str = "/app/evals/datasets"

    @property
    def providers(self) -> list[ProviderConfig]:
        return parse_providers(self.providers_config)


@lru_cache
def get_settings() -> Settings:
    return Settings()
