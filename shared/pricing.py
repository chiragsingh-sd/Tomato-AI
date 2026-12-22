"""Billable token and USD cost accounting helpers (shared by gateway & future Stage 4 billing).

Gemini's OpenAI-compatible endpoint excludes internal thinking tokens from
`completion_tokens` while including them in `total_tokens`, and omits
`completion_tokens_details.reasoning_tokens`. Per Google's Gemini API pricing
docs, thinking tokens are billed at the standard output token rate.

Using `billable_output_tokens = max(completion_tokens, total_tokens - prompt_tokens)`
bills all hidden thinking tokens on Gemini without double-counting on OpenAI/Groq
models that already include `reasoning_tokens` inside `completion_tokens`.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

_ONE_MILLION = Decimal("1000000")


@dataclass(frozen=True)
class BillableTokens:
    prompt_tokens: int
    visible_completion_tokens: int
    reasoning_tokens: int
    billable_output_tokens: int
    total_tokens: int


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def extract_billable_tokens(usage: dict[str, Any]) -> BillableTokens:
    """Compute billable input/output token counts from an OpenAI-style usage dict."""
    prompt_raw = usage.get("prompt_tokens", 0)
    completion_raw = usage.get("completion_tokens", 0)
    total_raw = usage.get("total_tokens", 0)

    prompt_tokens = prompt_raw if _is_non_bool_int(prompt_raw) and prompt_raw >= 0 else 0
    completion_tokens = completion_raw if _is_non_bool_int(completion_raw) and completion_raw >= 0 else 0
    total_tokens = total_raw if _is_non_bool_int(total_raw) and total_raw >= 0 else 0

    hidden_thinking = max(0, total_tokens - prompt_tokens - completion_tokens)
    billable_output = max(completion_tokens, total_tokens - prompt_tokens)

    explicit_reasoning = 0
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        rt = details.get("reasoning_tokens")
        if _is_non_bool_int(rt) and rt >= 0:
            explicit_reasoning = rt

    # Never double-count if upstream already nested reasoning_tokens inside completion_tokens.
    reasoning_tokens = max(explicit_reasoning, hidden_thinking)

    return BillableTokens(
        prompt_tokens=prompt_tokens,
        visible_completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        billable_output_tokens=billable_output,
        total_tokens=max(total_tokens, prompt_tokens + billable_output),
    )


def calculate_cost_usd(
    usage: dict[str, Any],
    input_usd_per_1m: Decimal | float | str,
    output_usd_per_1m: Decimal | float | str,
) -> Decimal:
    """Calculate exact USD cost for a request, billing thinking tokens as output."""
    tokens = extract_billable_tokens(usage)
    in_rate = Decimal(str(input_usd_per_1m))
    out_rate = Decimal(str(output_usd_per_1m))
    return (
        Decimal(tokens.prompt_tokens) * in_rate
        + Decimal(tokens.billable_output_tokens) * out_rate
    ) / _ONE_MILLION
