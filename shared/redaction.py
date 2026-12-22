"""Deterministic pure-stdlib PII and secret redaction for request traces.

Redaction runs strictly before XADD into Redis Streams so raw secrets and PII
never sit in Redis memory, AOF, or Postgres. Never logs raw input text.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Strict ordering:
# 1. Bearer tokens
# 2. Prefixed API keys (tmt_, gsk_, sk-, AIza, AKIA)
# 3. Emails
# 4. SSN
# 5. PAN
# 6. Credit cards (Luhn-valid)
# 7. Aadhaar-like (12 digits starting 2-9)
# 8. Phone numbers

_BEARER_RE = re.compile(
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{6,}",
)
_API_KEY_RE = re.compile(
    r"\b(?:tmt_[A-Za-z0-9_-]{6,}|gsk_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{16,}|AKIA[0-9A-Z]{16})\b"
)
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_SSN_RE = re.compile(
    r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
)
_PAN_RE = re.compile(
    r"\b[A-Z]{5}\d{4}[A-Z]\b"
)
_CARD_RE = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
)
_AADHAAR_RE = re.compile(
    r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"
)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)|(?<!\d)(?:\+91[\s.-]?)?[6-9]\d{9}(?!\d)"
)


def _passes_luhn(value: str) -> bool:
    digits = [int(ch) for ch in value if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, d in enumerate(reverse):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Redact secrets and PII from text, returning (redacted_text, counts_by_category)."""
    counts: dict[str, int] = {}

    def _bump(category: str, n: int = 1) -> None:
        if n > 0:
            counts[category] = counts.get(category, 0) + n

    # 1. Bearer tokens
    result, n = _BEARER_RE.subn("Bearer [REDACTED_TOKEN]", text)
    _bump("bearer_token", n)

    # 2. Prefixed API keys
    result, n = _API_KEY_RE.subn("[REDACTED_API_KEY]", result)
    _bump("api_key", n)

    # 3. Emails
    result, n = _EMAIL_RE.subn("[REDACTED_EMAIL]", result)
    _bump("email", n)

    # 4. SSN
    result, n = _SSN_RE.subn("[REDACTED_SSN]", result)
    _bump("ssn", n)

    # 5. PAN
    result, n = _PAN_RE.subn("[REDACTED_PAN]", result)
    _bump("pan", n)

    # 6. Credit cards (Luhn check to avoid false positives on order IDs / UUIDs)
    def _card_sub(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _passes_luhn(raw):
            _bump("card", 1)
            return "[REDACTED_CARD]"
        return raw

    result = _CARD_RE.sub(_card_sub, result)

    # 7. Aadhaar-like
    result, n = _AADHAAR_RE.subn("[REDACTED_AADHAAR]", result)
    _bump("aadhaar", n)

    # 8. Phone numbers
    result, n = _PHONE_RE.subn("[REDACTED_PHONE]", result)
    _bump("phone", n)

    return result, counts


def build_preview(
    text: str | None,
    *,
    include_previews: bool,
    max_chars: int,
) -> tuple[str | None, dict[str, int]]:
    """Redact FIRST, then truncate to max_chars so partial secrets cannot leak at the boundary."""
    if not include_previews or not text:
        return None, {}
    redacted, counts = redact_text(text)
    limit = max(0, int(max_chars))
    if limit == 0:
        return "", counts
    if len(redacted) > limit:
        return redacted[:limit], counts
    return redacted, counts


def merge_redaction_counts(*dicts: dict[str, int]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for d in dicts:
        for k, v in d.items():
            if v > 0:
                merged[k] = merged.get(k, 0) + int(v)
    return merged


def extract_prompt_text(messages: Any) -> str:
    """Flatten OpenAI messages into plain text for trace preview generation."""
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip()
        content = msg.get("content")
        text = ""
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            chunks = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            text = " ".join(c for c in chunks if c)
        elif content is None:
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                names = [
                    str(tc.get("function", {}).get("name", "tool"))
                    for tc in tool_calls
                    if isinstance(tc, dict)
                ]
                text = f"[tool_calls:{','.join(names)}]"
            else:
                text = ""
        else:
            text = json.dumps(content, ensure_ascii=False)
        if text:
            parts.append(f"{role}: {text}" if role else text)
    return "\n".join(parts)


def extract_response_text(response_body: Any) -> str:
    """Extract assistant message text or tool_calls summary from a non-stream response."""
    if not isinstance(response_body, dict):
        return ""
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    msg = first.get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str) and content:
        return content
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        summaries: list[str] = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name", "tool"))
                args = fn.get("arguments")
                summaries.append(f"{name}({args})" if args is not None else name)
        return "[tool_calls] " + ", ".join(summaries)
    return ""
