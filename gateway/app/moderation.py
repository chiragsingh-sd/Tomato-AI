"""Pluggable output guardrails and deterministic offline moderation provider (Stage 6B).

Never logs raw model outputs, matched text, or secrets. External LLM judge
adapters can implement ModerationProvider without changing gateway call sites.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass, field
import logging
from typing import Any

from app.limits import _compile_topic_pattern
from shared.redaction import merge_redaction_counts, redact_text

logger = logging.getLogger("gateway.moderation")

VALID_GUARDRAIL_MODES = frozenset({"off", "block", "redact"})


@dataclass(frozen=True)
class ModerationVerdict:
    action: str  # "pass" | "block" | "redact" | "error_open" | "error_closed"
    header_value: str  # "OFF" | "PASS" | "BLOCKED" | "REDACTED" | "ERROR_OPEN"
    reason: str | None = None
    redacted_body: dict[str, Any] | None = None
    redacted_counts: dict[str, int] = field(default_factory=dict)


def parse_fail_mode(raw_mode: str | None) -> str:
    mode = (raw_mode or "open").strip().lower()
    if mode not in ("open", "closed"):
        raise ValueError(f"OUTPUT_GUARDRAIL_FAIL_MODE must be 'open' or 'closed', got {raw_mode!r}.")
    return mode


def rolling_window_tail_size(blocked_output_topics: list[str] | None) -> int:
    max_topic = 0
    if blocked_output_topics:
        for t in blocked_output_topics:
            if isinstance(t, str):
                max_topic = max(max_topic, len(t.strip()))
    return max(256, max_topic + 128)


def find_blocked_output_topic(text: str, blocked_output_topics: list[str] | None) -> str | None:
    if not text or not blocked_output_topics:
        return None
    for raw in blocked_output_topics:
        if not isinstance(raw, str):
            continue
        topic = raw.strip()
        if not topic:
            continue
        if _compile_topic_pattern(topic).search(text):
            return topic
    return None


def _redact_output_topics(text: str, blocked_output_topics: list[str] | None) -> tuple[str, int]:
    if not text or not blocked_output_topics:
        return text, 0
    total = 0
    result = text
    for raw in blocked_output_topics:
        if not isinstance(raw, str):
            continue
        topic = raw.strip()
        if not topic:
            continue
        result, n = _compile_topic_pattern(topic).subn("[REDACTED_TOPIC]", result)
        total += n
    return result, total


def _has_tool_arg_violation(
    tool_calls: Any,
    blocked_output_topics: list[str] | None,
    redact_output_secrets: bool,
) -> str | None:
    if not isinstance(tool_calls, list):
        return None
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments")
        if not isinstance(args, str) or not args:
            continue
        if find_blocked_output_topic(args, blocked_output_topics) is not None:
            return "blocked_output_topic_in_tool_calls"
        if redact_output_secrets:
            _, counts = redact_text(args)
            if counts:
                return "secret_in_tool_calls"
    return None


class ModerationProvider(ABC):
    """Pluggable interface for output moderation (offline heuristic default; LLM judges drop in here)."""

    @abstractmethod
    async def check_non_stream(
        self,
        response_body: dict[str, Any],
        *,
        mode: str,
        blocked_output_topics: list[str] | None,
        redact_output_secrets: bool,
    ) -> ModerationVerdict:
        """Inspect a non-stream chat completion dict and return a verdict."""

    @abstractmethod
    async def check_stream_window(
        self,
        window_text: str,
        *,
        blocked_output_topics: list[str] | None,
        redact_output_secrets: bool,
    ) -> str | None:
        """Inspect a rolling stream text window. Returns violation reason string or None."""


class HeuristicModerationProvider(ModerationProvider):
    """Pure-stdlib offline output guardrail reusing _compile_topic_pattern and shared.redaction."""

    async def check_non_stream(
        self,
        response_body: dict[str, Any],
        *,
        mode: str,
        blocked_output_topics: list[str] | None,
        redact_output_secrets: bool,
    ) -> ModerationVerdict:
        if mode == "off":
            return ModerationVerdict(action="pass", header_value="OFF")

        choices = response_body.get("choices")
        if not isinstance(choices, list) or not choices:
            return ModerationVerdict(action="pass", header_value="PASS")

        if mode == "block":
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                msg = ch.get("message")
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, str) and content:
                    if find_blocked_output_topic(content, blocked_output_topics) is not None:
                        return ModerationVerdict(
                            action="block",
                            header_value="BLOCKED",
                            reason="blocked_output_topic",
                        )
                    if redact_output_secrets:
                        _, counts = redact_text(content)
                        if counts:
                            return ModerationVerdict(
                                action="block",
                                header_value="BLOCKED",
                                reason="secret_detected",
                                redacted_counts=counts,
                            )
                tool_violation = _has_tool_arg_violation(
                    msg.get("tool_calls"),
                    blocked_output_topics,
                    redact_output_secrets,
                )
                if tool_violation is not None:
                    return ModerationVerdict(
                        action="block",
                        header_value="BLOCKED",
                        reason=tool_violation,
                    )
            return ModerationVerdict(action="pass", header_value="PASS")

        # mode == "redact":
        # - Never mutate JSON tool_calls[].function.arguments; if violated, BLOCK with 422.
        # - Redact assistant content ONLY (never truncating long outputs).
        mutated: dict[str, Any] | None = None
        total_counts: dict[str, int] = {}

        for idx, ch in enumerate(choices):
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message")
            if not isinstance(msg, dict):
                continue
            tool_violation = _has_tool_arg_violation(
                msg.get("tool_calls"),
                blocked_output_topics,
                redact_output_secrets,
            )
            if tool_violation is not None:
                return ModerationVerdict(
                    action="block",
                    header_value="BLOCKED",
                    reason=tool_violation,
                )
            content = msg.get("content")
            if not isinstance(content, str) or not content:
                continue

            new_content = content
            counts_here: dict[str, int] = {}
            if redact_output_secrets:
                new_content, sec_counts = redact_text(new_content)
                counts_here = merge_redaction_counts(counts_here, sec_counts)
            new_content, topic_hits = _redact_output_topics(new_content, blocked_output_topics)
            if topic_hits > 0:
                counts_here = merge_redaction_counts(counts_here, {"output_topic": topic_hits})

            if new_content != content:
                if mutated is None:
                    mutated = copy.deepcopy(response_body)
                mutated["choices"][idx]["message"]["content"] = new_content
                total_counts = merge_redaction_counts(total_counts, counts_here)

        if mutated is not None:
            return ModerationVerdict(
                action="redact",
                header_value="REDACTED",
                reason="output_redacted",
                redacted_body=mutated,
                redacted_counts=total_counts,
            )
        return ModerationVerdict(action="pass", header_value="PASS")

    async def check_stream_window(
        self,
        window_text: str,
        *,
        blocked_output_topics: list[str] | None,
        redact_output_secrets: bool,
    ) -> str | None:
        if not window_text:
            return None
        if find_blocked_output_topic(window_text, blocked_output_topics) is not None:
            return "blocked_output_topic"
        if redact_output_secrets:
            _, counts = redact_text(window_text)
            if counts:
                return "secret_detected"
        return None


async def safe_check_non_stream(
    provider: ModerationProvider,
    response_body: dict[str, Any],
    *,
    mode: str,
    blocked_output_topics: list[str] | None,
    redact_output_secrets: bool,
    fail_mode: str,
    trace_id: str,
    team_id: int,
) -> ModerationVerdict:
    try:
        return await provider.check_non_stream(
            response_body,
            mode=mode,
            blocked_output_topics=blocked_output_topics,
            redact_output_secrets=redact_output_secrets,
        )
    except Exception as exc:
        # Log exception class name ONLY — never raw output text or secrets.
        logger.warning(
            "moderation.error trace_id=%s team_id=%s fail_mode=%s error_type=%s",
            trace_id,
            team_id,
            fail_mode,
            exc.__class__.__name__,
        )
        if fail_mode == "closed":
            return ModerationVerdict(action="error_closed", header_value="BLOCKED", reason="moderation_error")
        return ModerationVerdict(action="error_open", header_value="ERROR_OPEN", reason="moderation_error")
