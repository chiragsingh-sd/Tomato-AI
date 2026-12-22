from functools import lru_cache

from pydantic_settings import BaseSettings

from shared.providers import ProviderConfig, parse_providers


class Settings(BaseSettings):
    database_url: str
    redis_url: str = "redis://redis:6379/0"
    eval_hooks_enabled: bool = False
    providers_config: str
    migrations_dir: str = "/app/migrations"

    @property
    def providers(self) -> list[ProviderConfig]:
        return parse_providers(self.providers_config)


@lru_cache
def get_settings() -> Settings:
    return Settings()
