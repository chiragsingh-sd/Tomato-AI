from functools import lru_cache

from pydantic_settings import BaseSettings

from shared.providers import ProviderConfig, parse_providers


class Settings(BaseSettings):
    database_url: str
    providers_config: str
    default_provider: str = "mock-a"
    upstream_timeout_seconds: float = 60.0
    allow_mock_headers: bool = False

    @property
    def providers(self) -> list[ProviderConfig]:
        return parse_providers(self.providers_config)


@lru_cache
def get_settings() -> Settings:
    return Settings()
