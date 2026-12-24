"""JSON-schema request validation and single-shot repair helpers (non-streaming)."""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

SCHEMA_REPAIR_MARKER = "[TOMATO_SCHEMA_REPAIR]"


def parse_json_schema_format(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Validate response_format.type == 'json_schema' before hitting upstream.

    Returns (schema_dict, error_message). Both None when not a json_schema request.
    """
    rf = payload.get("response_format")
    if rf is None:
        return None, None
    if not isinstance(rf, dict):
        return None, "response_format must be an object."
    rf_type = rf.get("type")
    if rf_type != "json_schema":
        return None, None
    json_schema_obj = rf.get("json_schema")
    if not isinstance(json_schema_obj, dict):
        return None, "response_format.json_schema must be an object."
    schema = json_schema_obj.get("schema")
    if not isinstance(schema, dict):
        return None, "response_format.json_schema.schema must be a JSON object."
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        msg = (exc.message or "Invalid JSON schema.")[:200]
        return None, f"Invalid JSON schema: {msg}"
    return schema, None


def extract_assistant_content(response_body: Any) -> str | None:
    if not isinstance(response_body, dict):
        return None
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    msg = first.get("message")
    if not isinstance(msg, dict):
        return None
    content = msg.get("content")
    return content if isinstance(content, str) else None


def _summarize_validation_error(exc: ValidationError) -> str:
    path = ".".join(str(p) for p in exc.absolute_path) if exc.absolute_path else "$"
    # Describe validator failure without echoing raw instance values (which could contain PII).
    if exc.validator == "required":
        detail = str(exc.message)[:120]
    elif exc.validator == "type":
        detail = f"expected type {exc.validator_value}"
    elif exc.validator == "enum":
        detail = "value not in allowed enum"
    elif exc.validator == "additionalProperties":
        detail = "unexpected additional property"
    else:
        detail = f"failed '{exc.validator}' constraint"
    return f"{path}: {detail}"[:200]


def validate_json_output(response_body: Any, schema: dict[str, Any]) -> tuple[bool, str | None, str]:
    """Strictly parse assistant content as JSON and validate against schema.

    Returns (is_valid, concise_error_summary, raw_content).
    """
    raw_content = extract_assistant_content(response_body)
    if raw_content is None or not raw_content.strip():
        return False, "assistant content is missing or empty", raw_content or ""
    try:
        parsed = json.loads(raw_content)
    except ValueError:
        return False, "output is not valid JSON", raw_content
    validator = Draft202012Validator(schema)
    err = next(iter(validator.iter_errors(parsed)), None)
    if err is not None:
        return False, _summarize_validation_error(err), raw_content
    return True, None, raw_content


def build_repair_payload(
    original_payload: dict[str, Any],
    bad_content: str,
    error_summary: str,
) -> dict[str, Any]:
    """Construct a single-shot repair request without mutating original_payload."""
    orig_messages = original_payload.get("messages")
    messages = list(orig_messages) if isinstance(orig_messages, list) else []
    messages.append({"role": "assistant", "content": (bad_content or "")[:4000]})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Your previous response did not match the required JSON schema ({error_summary}). "
                f"Return ONLY valid JSON matching the schema with no markdown fences or extra text. "
                f"{SCHEMA_REPAIR_MARKER}"
            ),
        }
    )
    return {**original_payload, "messages": messages}
