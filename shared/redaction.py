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
    r"\b[A-Z]{5}[0-9\u0966-\u096f]{4}[A-Z]\b"
)
_CONTEXT_PAN_RE = re.compile(
    r"(?i)(?:पैन|pan)(?:\s*(?:कार्ड|card|नंबर|number|no\.?|id)){0,2}\s*[:=\-]?\s*([A-Za-z]{5}[0-9\u0966-\u096f]{4}[A-Za-z])\b"
)
_CARD_RE = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
)
_AADHAAR_RE = re.compile(
    r"(?<!\d)[2-9\u0968-\u096f][0-9\u0966-\u096f]{3}[\s-]?[0-9\u0966-\u096f]{4}[\s-]?[0-9\u0966-\u096f]{4}(?!\d)"
)
_CONTEXT_AADHAAR_RE = re.compile(
    r"(?i)(?:आधार|aadhaar|aadhar|uid)(?:\s*(?:कार्ड|card|नंबर|number|no\.?|id)){0,2}\s*[:=\-]?\s*([0-9\u0966-\u096f]{4}[\s-]?[0-9\u0966-\u096f]{4}[\s-]?[0-9\u0966-\u096f]{4})(?!\d)"
)
_DEVANAGARI_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
_NON_PII_NUMERIC_KEYS = frozenset({
    "timestamp",
    "created_at",
    "updated_at",
    "count",
    "tokens",
    "duration_ms",
    "id",
    "order_id",
})


def _is_compact_timestamp(raw: str) -> bool:
    """Return True for bare 12-digit compact YYYYMMDDHHMM timestamps (avoids Aadhaar false positives)."""
    norm = raw.translate(_DEVANAGARI_TO_ASCII)
    if not norm.isdigit() or len(norm) != 12:
        return False
    yyyy = int(norm[0:4])
    mm = int(norm[4:6])
    dd = int(norm[6:8])
    hh = int(norm[8:10])
    mi = int(norm[10:12])
    return 1900 <= yyyy <= 2100 and 1 <= mm <= 12 and 1 <= dd <= 31 and 0 <= hh <= 23 and 0 <= mi <= 59
_PHONE_RE = re.compile(
    r"(?<!\d)(?<![A-Za-z]-)(?:\+[0-9\u0966-\u096f]{1,3}[\s.-]?)?(?:\([0-9\u0966-\u096f]{2,4}\)[\s.-]?|[0-9\u0966-\u096f]{3}[\s.-])[0-9\u0966-\u096f]{3}[\s.-][0-9\u0966-\u096f]{4}(?!\d)"
    r"|(?<!\d)(?<![A-Za-z]-)(?:\+(?:91|९१)[\s.-]?|[0\u0966])?[6-9\u096c-\u096f][0-9\u0966-\u096f]{4}[\s.-]?[0-9\u0966-\u096f]{5}(?!\d)"
)
_CONTEXT_PHONE_RE = re.compile(
    r"(?i)(?:फ़ोन|फोन|मोबाइल|संपर्क|कॉल|phone|mobile|mob|contact|whatsapp)(?:\s*(?:नंबर|number|no\.?)){0,2}\s*[:=\-]?\s*((?:\+[0-9\u0966-\u096f]{1,3}[\s.-]?)?[0-9\u0966-\u096f]{5}[\s.-]?[0-9\u0966-\u096f]{5}|(?:\+[0-9\u0966-\u096f]{1,3}[\s.-]?)?[0-9\u0966-\u096f]{3,4}[\s.-]?[0-9\u0966-\u096f]{6,8})(?!\d)"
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

    # 5. PAN (bare uppercase + Hindi/Hinglish context-aware)
    result, n = _PAN_RE.subn("[REDACTED_PAN]", result)
    _bump("pan", n)

    def _ctx_pan_sub(match: re.Match[str]) -> str:
        _bump("pan", 1)
        full = match.group(0)
        val = match.group(1)
        idx = full.rfind(val)
        return full[:idx] + "[REDACTED_PAN]" + full[idx + len(val):]

    result = _CONTEXT_PAN_RE.sub(_ctx_pan_sub, result)

    # 6. Credit cards (Luhn check to avoid false positives on order IDs / UUIDs)
    def _card_sub(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _passes_luhn(raw):
            _bump("card", 1)
            return "[REDACTED_CARD]"
        return raw

    result = _CARD_RE.sub(_card_sub, result)

    # 7. Aadhaar-like (skip bare 12-digit compact YYYYMMDDHHMM timestamps)
    def _aadhaar_sub(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _is_compact_timestamp(raw):
            return raw
        _bump("aadhaar", 1)
        return "[REDACTED_AADHAAR]"

    result = _AADHAAR_RE.sub(_aadhaar_sub, result)

    def _ctx_aadhaar_sub(match: re.Match[str]) -> str:
        val = match.group(1)
        if _is_compact_timestamp(val):
            return match.group(0)
        _bump("aadhaar", 1)
        full = match.group(0)
        idx = full.rfind(val)
        return full[:idx] + "[REDACTED_AADHAAR]" + full[idx + len(val):]

    result = _CONTEXT_AADHAAR_RE.sub(_ctx_aadhaar_sub, result)

    # 8. Phone numbers (bare + Hindi/Hinglish context-aware)
    result, n = _PHONE_RE.subn("[REDACTED_PHONE]", result)
    _bump("phone", n)

    def _ctx_phone_sub(match: re.Match[str]) -> str:
        _bump("phone", 1)
        full = match.group(0)
        val = match.group(1)
        idx = full.rfind(val)
        return full[:idx] + "[REDACTED_PHONE]" + full[idx + len(val):]

    result = _CONTEXT_PHONE_RE.sub(_ctx_phone_sub, result)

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


def _redact_json_value(value: Any, *, key_name: str | None = None) -> tuple[Any, dict[str, int], bool]:
    """Recursively redact strings and numeric PII inside parsed JSON while keeping structure valid."""
    if isinstance(value, str):
        redacted, counts = redact_text(value)
        return redacted, counts, bool(counts)
    if isinstance(value, int) and not isinstance(value, bool):
        if key_name is not None and key_name.strip().lower() in _NON_PII_NUMERIC_KEYS:
            return value, {}, False
        if _is_compact_timestamp(str(abs(value))):
            return value, {}, False
        redacted, counts = redact_text(str(value))
        if counts:
            return redacted, counts, True
        return value, {}, False
    if isinstance(value, list):
        counts: dict[str, int] = {}
        changed = False
        out: list[Any] = []
        for item in value:
            new_item, item_counts, item_changed = _redact_json_value(item)
            out.append(new_item)
            if item_changed:
                changed = True
                counts = merge_redaction_counts(counts, item_counts)
        return (out if changed else value), counts, changed
    if isinstance(value, dict):
        counts = {}
        changed = False
        out_dict: dict[str, Any] = {}
        for k, v in value.items():
            new_v, v_counts, v_changed = _redact_json_value(v, key_name=str(k))
            out_dict[k] = new_v
            if v_changed:
                changed = True
                counts = merge_redaction_counts(counts, v_counts)
        return (out_dict if changed else value), counts, changed
    return value, {}, False


def _redact_arguments_string(args: str) -> tuple[str, dict[str, int], bool]:
    """Redact PII/secrets in a tool/function call arguments string.

    Preserves valid JSON structure when parseable; falls back to raw text redaction.
    """
    try:
        parsed = json.loads(args)
    except ValueError:
        redacted, counts = redact_text(args)
        return redacted, counts, bool(counts)
    redacted_obj, counts, changed = _redact_json_value(parsed)
    if not changed:
        return args, {}, False
    return json.dumps(redacted_obj, ensure_ascii=False), counts, True


def redact_messages(messages: Any) -> tuple[Any, dict[str, int]]:
    """Redact PII and secrets across every OpenAI message BEFORE leaving the gateway.

    Covers:
    - content strings (all roles including system, user, assistant, tool, developer)
    - content list items with type == "text"
    - tool_calls[].function.arguments (JSON-aware)
    - legacy function_call.arguments (JSON-aware)

    Never mutates input dicts/lists. Preserves tool_call metadata such as
    id, type, extra_content, and thought_signature untouched.
    """
    if not isinstance(messages, list):
        return messages, {}

    total_counts: dict[str, int] = {}
    any_changed = False
    out_messages: list[Any] = []

    for msg in messages:
        if not isinstance(msg, dict):
            out_messages.append(msg)
            continue

        msg_changed = False
        new_msg = msg

        content = msg.get("content")
        if isinstance(content, str):
            redacted_content, counts = redact_text(content)
            if counts:
                if not msg_changed:
                    new_msg = dict(msg)
                    msg_changed = True
                new_msg["content"] = redacted_content
                total_counts = merge_redaction_counts(total_counts, counts)
        elif isinstance(content, list):
            parts_changed = False
            new_parts: list[Any] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    redacted_text, counts = redact_text(part["text"])
                    if counts:
                        part_copy = dict(part)
                        part_copy["text"] = redacted_text
                        new_parts.append(part_copy)
                        parts_changed = True
                        total_counts = merge_redaction_counts(total_counts, counts)
                        continue
                new_parts.append(part)
            if parts_changed:
                if not msg_changed:
                    new_msg = dict(msg)
                    msg_changed = True
                new_msg["content"] = new_parts

        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            tcs_changed = False
            new_tcs: list[Any] = []
            for tc in tool_calls:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn = tc["function"]
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        redacted_args, counts, arg_changed = _redact_arguments_string(raw_args)
                        if arg_changed:
                            fn_copy = dict(fn)
                            fn_copy["arguments"] = redacted_args
                            tc_copy = dict(tc)
                            tc_copy["function"] = fn_copy
                            new_tcs.append(tc_copy)
                            tcs_changed = True
                            total_counts = merge_redaction_counts(total_counts, counts)
                            continue
                new_tcs.append(tc)
            if tcs_changed:
                if not msg_changed:
                    new_msg = dict(msg)
                    msg_changed = True
                new_msg["tool_calls"] = new_tcs

        function_call = msg.get("function_call")
        if isinstance(function_call, dict) and isinstance(function_call.get("arguments"), str):
            redacted_args, counts, arg_changed = _redact_arguments_string(function_call["arguments"])
            if arg_changed:
                if not msg_changed:
                    new_msg = dict(msg)
                    msg_changed = True
                fc_copy = dict(function_call)
                fc_copy["arguments"] = redacted_args
                new_msg["function_call"] = fc_copy
                total_counts = merge_redaction_counts(total_counts, counts)

        if msg_changed:
            any_changed = True
        out_messages.append(new_msg)

    return (out_messages if any_changed else messages), total_counts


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
