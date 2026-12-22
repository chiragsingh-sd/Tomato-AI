from dataclasses import dataclass
import json


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    url: str


def parse_providers(raw: str) -> list[ProviderConfig]:
    """Parse PROVIDERS_CONFIG JSON array into validated ProviderConfig objects."""
    data = json.loads(raw)
    if not isinstance(data, list) or not data:
        raise ValueError("PROVIDERS_CONFIG must be a non-empty JSON list.")

    providers: list[ProviderConfig] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict) or "name" not in item or "url" not in item:
            raise ValueError("Each provider entry must have 'name' and 'url'.")
        name = str(item["name"]).strip()
        url = str(item["url"]).strip().rstrip("/")
        if not name or not url:
            raise ValueError("Provider 'name' and 'url' must be non-empty.")
        if name in seen:
            raise ValueError(f"Duplicate provider name: {name}")
        seen.add(name)
        providers.append(ProviderConfig(name=name, url=url))
    return providers
