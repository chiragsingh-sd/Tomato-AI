"""Candidate ordering, policy lookup, and routing header helpers."""

from dataclasses import dataclass
import json
from typing import Any

from shared.providers import ProviderConfig


ALLOWED_PASSTHROUGH_HEADERS = frozenset(
    {
        "x-mock-delay-ms",
        "x-mock-force-tool",
        "x-mock-quirk",
        "x-mock-inspect",
        "x-mock-fail-map",
        "x-mock-thinking-tokens",
    }
)


def filter_passthrough_headers(headers: dict[str, str] | Any, allow_mock_headers: bool) -> dict[str, str]:
    """Return allowed x-mock-* headers only when ALLOW_MOCK_HEADERS is enabled."""
    if not allow_mock_headers:
        return {}
    return {
        k: v
        for k, v in headers.items()
        if k.lower() in ALLOWED_PASSTHROUGH_HEADERS
    }


@dataclass(frozen=True)
class Candidate:
    provider: ProviderConfig
    model: str


def parse_allow_fallback(raw_header: str | None) -> bool:
    """Strictly parse X-Tomato-Allow-Fallback ('true' | 'false', case-insensitive)."""
    if raw_header is None or raw_header.strip() == "":
        return True
    normalized = raw_header.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError("X-Tomato-Allow-Fallback must be 'true' or 'false'.")


def parse_chaos_fail_providers(raw_header: str | None) -> frozenset[str]:
    """Parse X-Tomato-Chaos: fail-provider=<name> (works with real providers, single request only)."""
    if raw_header is None or raw_header.strip() == "":
        return frozenset()
    names: set[str] = set()
    for part in raw_header.split(","):
        token = part.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError("X-Tomato-Chaos must use format 'fail-provider=<name>'.")
        directive, value = token.split("=", 1)
        if directive.strip().lower() != "fail-provider":
            raise ValueError("X-Tomato-Chaos supports only directive 'fail-provider=<name>'.")
        name = value.strip()
        if not name:
            raise ValueError("X-Tomato-Chaos 'fail-provider=' requires a provider name.")
        names.add(name)
    return frozenset(names)


def default_chain(
    providers: list[ProviderConfig],
    default_provider_name: str,
) -> list[Candidate]:
    """DEFAULT_PROVIDER first, then remaining providers in PROVIDERS_CONFIG order."""
    by_name = {p.name: p for p in providers}
    ordered = [by_name[default_provider_name]] + [
        p for p in providers if p.name != default_provider_name
    ]
    return [Candidate(provider=p, model=p.default_model) for p in ordered]


def build_candidates_from_policy(
    policy_candidates_raw: Any,
    providers: list[ProviderConfig],
    default_provider_name: str,
) -> list[Candidate]:
    """Convert stored routing_policies.candidates JSON into validated Candidate objects."""
    if isinstance(policy_candidates_raw, str):
        policy_candidates_raw = json.loads(policy_candidates_raw)
    if not isinstance(policy_candidates_raw, list) or len(policy_candidates_raw) == 0:
        return default_chain(providers, default_provider_name)

    by_name = {p.name: p for p in providers}
    chain: list[Candidate] = []
    seen_providers: set[str] = set()
    for entry in policy_candidates_raw:
        if not isinstance(entry, dict):
            continue
        prov_name = str(entry.get("provider", "")).strip()
        model_id = str(entry.get("model", "")).strip()
        provider = by_name.get(prov_name)
        if provider is None or prov_name in seen_providers:
            continue
        if model_id not in provider.models:
            continue
        seen_providers.add(prov_name)
        chain.append(Candidate(provider=provider, model=model_id))

    if not chain:
        return default_chain(providers, default_provider_name)
    return chain


def build_candidate_chain(
    requested_model: str,
    policy_candidates: list[Candidate],
    providers: list[ProviderConfig],
    allow_fallback: bool,
) -> list[Candidate]:
    """Build final ordered candidate list, pinning explicit model/provider first."""
    by_name = {p.name: p for p in providers}
    pinned: Candidate | None = None

    if requested_model and requested_model != "auto":
        if requested_model in by_name:
            prov = by_name[requested_model]
            pinned = Candidate(provider=prov, model=prov.default_model)
        else:
            for prov in providers:
                if requested_model in prov.models:
                    pinned = Candidate(provider=prov, model=requested_model)
                    break

    if pinned is not None:
        ordered = [pinned] + [
            c for c in policy_candidates if c.provider.name != pinned.provider.name
        ]
    else:
        ordered = list(policy_candidates)

    if not allow_fallback:
        return ordered[:1]
    return ordered
