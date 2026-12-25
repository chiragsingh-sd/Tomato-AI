"""Candidate ordering, policy lookup, strategy ranking, and routing header helpers."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
import json
from typing import Any

from shared.providers import ProviderConfig


_BUILTIN_POLICIES = frozenset({"cheapest", "fastest", "best_quality"})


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


@dataclass(frozen=True)
class StrategyModelRow:
    provider: str
    model_id: str
    supports_stream: bool
    supports_tools: bool
    supports_json: bool
    input_usd_per_1m: Decimal
    output_usd_per_1m: Decimal
    enabled: bool
    quality_tier: int
    latency_prior_ms: int


def normalize_policy_name(raw_name: str | None) -> str | None:
    """Normalize built-in aliases ('best quality', 'best-quality' -> 'best_quality').

    Custom manual policy names are stripped and otherwise left untouched.
    """
    if raw_name is None:
        return None
    stripped = raw_name.strip()
    if not stripped:
        return None
    canonical = "_".join(stripped.lower().replace("-", " ").split())
    if canonical in _BUILTIN_POLICIES:
        return canonical
    return stripped


def rank_strategy_candidates(
    *,
    strategy: str,
    model_rows: Sequence[StrategyModelRow],
    providers: Sequence[ProviderConfig],
    latency_stats: dict[tuple[str, str], tuple[float, int]] | None = None,
    min_samples: int = 3,
    is_stream: bool = False,
    needs_tools: bool = False,
    needs_json: bool = False,
) -> list[Candidate]:
    """Filter capable enabled models and rank deterministically by routing strategy.

    Blended cost formula: input_usd_per_1m + output_usd_per_1m (per 1M tokens).
    """
    by_name = {p.name: p for p in providers}
    stats = latency_stats or {}
    eligible: list[StrategyModelRow] = []

    for row in model_rows:
        if not row.enabled or row.provider not in by_name:
            continue
        if is_stream and not row.supports_stream:
            continue
        if needs_tools and not row.supports_tools:
            continue
        if needs_json and not row.supports_json:
            continue
        eligible.append(row)

    def _blended_cost(r: StrategyModelRow) -> Decimal:
        return r.input_usd_per_1m + r.output_usd_per_1m

    def _effective_latency(r: StrategyModelRow) -> float:
        entry = stats.get((r.provider, r.model_id))
        if entry is not None:
            ewma_ms, count = entry
            if count >= min_samples and ewma_ms > 0:
                return ewma_ms
        return float(r.latency_prior_ms)

    if strategy == "cheapest":
        eligible.sort(
            key=lambda r: (
                _blended_cost(r),
                r.output_usd_per_1m,
                r.latency_prior_ms,
                r.provider,
                r.model_id,
            )
        )
    elif strategy == "fastest":
        eligible.sort(
            key=lambda r: (
                _effective_latency(r),
                _blended_cost(r),
                r.provider,
                r.model_id,
            )
        )
    elif strategy == "best_quality":
        eligible.sort(
            key=lambda r: (
                -r.quality_tier,
                _blended_cost(r),
                r.latency_prior_ms,
                r.provider,
                r.model_id,
            )
        )
    else:
        raise ValueError(f"Unsupported routing strategy: {strategy}")

    return [Candidate(provider=by_name[r.provider], model=r.model_id) for r in eligible]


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
    """Parse X-Tomato-Chaos: fail-provider=<name>[,<name2>] or repeated directives."""
    if raw_header is None or raw_header.strip() == "":
        return frozenset()
    names: set[str] = set()
    active_fail_provider = False
    for part in raw_header.split(","):
        token = part.strip()
        if not token:
            continue
        if "=" in token:
            directive, value = token.split("=", 1)
            if directive.strip().lower() != "fail-provider":
                raise ValueError("X-Tomato-Chaos supports only directive 'fail-provider=<name>'.")
            name = value.strip()
            if not name:
                raise ValueError("X-Tomato-Chaos 'fail-provider=' requires a provider name.")
            names.add(name)
            active_fail_provider = True
        elif active_fail_provider:
            names.add(token)
        else:
            raise ValueError("X-Tomato-Chaos must use format 'fail-provider=<name>'.")
    return frozenset(names)


def _expand_provider_models(provider: ProviderConfig) -> list[Candidate]:
    ordered_models = [provider.default_model] + [
        m for m in provider.models if m != provider.default_model
    ]
    return [Candidate(provider=provider, model=m) for m in ordered_models]


def default_chain(
    providers: list[ProviderConfig],
    default_provider_name: str,
) -> list[Candidate]:
    """ALL configured models across providers: DEFAULT_PROVIDER first, then remaining providers."""
    by_name = {p.name: p for p in providers}
    ordered_provs = [by_name[default_provider_name]] + [
        p for p in providers if p.name != default_provider_name
    ]
    chain: list[Candidate] = []
    for p in ordered_provs:
        chain.extend(_expand_provider_models(p))
    return chain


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
    seen_pairs: set[tuple[str, str]] = set()
    for entry in policy_candidates_raw:
        if not isinstance(entry, dict):
            continue
        prov_name = str(entry.get("provider", "")).strip()
        model_id = str(entry.get("model", "")).strip()
        provider = by_name.get(prov_name)
        if provider is None or (prov_name, model_id) in seen_pairs:
            continue
        if model_id not in provider.models:
            continue
        seen_pairs.add((prov_name, model_id))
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
    """Build final ordered candidate list across ALL configured models when fallback is allowed."""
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

    ordered: list[Candidate] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add(cand: Candidate) -> None:
        key = (cand.provider.name, cand.model)
        if key not in seen_pairs:
            seen_pairs.add(key)
            ordered.append(cand)

    if pinned is not None:
        _add(pinned)
        for c in policy_candidates:
            if (c.provider.name, c.model) != (pinned.provider.name, pinned.model):
                _add(c)
    else:
        for c in policy_candidates:
            _add(c)

    if not allow_fallback:
        return ordered[:1]

    # Always append remaining configured (provider, model) pairs after policy candidates
    # so a 429 on one model falls back to another model/provider before failing.
    for prov in providers:
        for cand in _expand_provider_models(prov):
            _add(cand)
    return ordered
