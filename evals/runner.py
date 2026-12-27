"""Standalone HTTP-only automated eval runner for the Tomato AI Platform (Stage 6A).

Usage:
  python -m evals.runner --dataset evals/datasets/stage6a_core.jsonl
  python -m evals.runner --mode live --confirm-live --dataset evals/datasets/custom.jsonl

Security & hygiene guarantees:
- Talks strictly to Caddy over HTTP (no direct DB or Redis connections).
- Refuses --mode live without --confirm-live, skips mock_only cases, and strips x-mock-* headers.
- Never writes API keys, Authorization headers, or unredacted prompts/errors into reports.
- Uses Decimal for all cost math and nearest-rank percentiles for latency.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.redaction import redact_text  # noqa: E402


@dataclass
class EvalStepResult:
    name: str
    status: str  # "passed" | "failed"
    status_code: int | None = None
    latency_ms: int = 0
    provider: str | None = None
    cache_status: str | None = None
    fallback_used: bool = False
    trace_id: str | None = None
    prompt_tokens: int = 0
    billable_output_tokens: int = 0
    cost_inr: Decimal = Decimal("0")
    failures: list[str] = field(default_factory=list)


@dataclass
class EvalCaseResult:
    case_id: str
    category: str
    status: str  # "passed" | "failed" | "skipped"
    skip_reason: str | None = None
    steps: list[EvalStepResult] = field(default_factory=list)
    latency_ms: int = 0
    prompt_tokens: int = 0
    billable_output_tokens: int = 0
    cost_inr: Decimal = Decimal("0")
    failures: list[str] = field(default_factory=list)


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    redacted, _ = redact_text(str(value))
    return redacted


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    try:
        d = Decimal(str(value))
        return d if d.is_finite() else Decimal("0")
    except (InvalidOperation, ValueError):
        return Decimal("0")


def _get_dotted(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


def percentile_nearest_rank(values: list[int], pct: float) -> int | None:
    """Return the nearest-rank percentile for `pct` in the inclusive range [0, 100].

    Returns `None` for an empty list, and the single element when `len(values) == 1`.
    Raises `ValueError` if `pct` is a bool, non-finite, or outside `[0, 100]`.
    """
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not math.isfinite(pct) or pct < 0 or pct > 100:
        raise ValueError("pct must be a finite number between 0 and 100.")
    if not values:
        return None
    sorted_vals = sorted(values)
    if pct == 0:
        return int(sorted_vals[0])
    rank = max(1, min(len(sorted_vals), math.ceil((pct / 100.0) * len(sorted_vals))))
    return int(sorted_vals[rank - 1])


_SIX_DP = Decimal("0.000001")


def compute_cost_per_1k_requests(total_cost_inr: Decimal | str, non_error_count: int) -> str | None:
    """Compute `(total_cost_inr / Decimal(non_error_count)) * Decimal(1000)` quantized to 6 decimal places.

    Returns `None` when `non_error_count <= 0` to avoid ZeroDivisionError or misleading zero cost.
    """
    if non_error_count <= 0:
        return None
    cost = _to_decimal(total_cost_inr)
    val = (cost / Decimal(non_error_count)) * Decimal(1000)
    return str(val.quantize(_SIX_DP, rounding=ROUND_HALF_UP))


def classify_eval_run_outcome(cells: list[dict[str, Any]]) -> tuple[str, str | None]:
    """Classify an eval run against eval_runs.status CHECK ('queued','running','completed','failed').

    - All cases errored (total_cases > 0 and total_errors == total_cases) -> ('failed', concise summary)
    - Partial errors (0 < total_errors < total_cases) -> ('completed', concise partial error summary)
    - Clean run -> ('completed', None)
    """
    total_cases = sum(max(0, int(c.get("total", 0))) for c in cells)
    total_errors = 0
    error_counts: dict[str, int] = {}
    for cell in cells:
        for case in cell.get("cases") or []:
            if case.get("status") == "error":
                total_errors += 1
                fails = case.get("failures") or []
                label = _safe_text(fails[0])[:64] if fails else "unknown_error"
                error_counts[label] = error_counts.get(label, 0) + 1
        if not cell.get("cases"):
            cell_errs = max(0, int(cell.get("errors", 0)))
            if cell_errs:
                total_errors += cell_errs
                error_counts["unknown_error"] = error_counts.get("unknown_error", 0) + cell_errs
    if total_errors == 0:
        return "completed", None
    breakdown = ", ".join(
        f"{label}: {count}"
        for label, count in sorted(error_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    if total_cases > 0 and total_errors >= total_cases:
        return "failed", f"All {total_cases} cases errored ({breakdown})"
    return "completed", f"{total_errors} of {total_cases} cases errored ({breakdown})"


def strip_mock_headers(headers: dict[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {k: v for k, v in headers.items() if not k.lower().startswith("x-mock-")}


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Dataset file not found: {path}")
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON on line {lineno} of {path}: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Line {lineno} must be a JSON object.")
        case_id = obj.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Line {lineno}: missing non-empty string field 'id'.")
        if case_id in seen_ids:
            raise ValueError(f"Line {lineno}: duplicate case id '{case_id}'.")
        seen_ids.add(case_id)
        category = obj.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Line {lineno} ({case_id}): missing non-empty string field 'category'.")
        steps = obj.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Line {lineno} ({case_id}): 'steps' must be a non-empty list.")
        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                raise ValueError(f"Line {lineno} ({case_id}): step {idx} must be an object.")
            if not isinstance(step.get("name"), str) or not step["name"].strip():
                raise ValueError(f"Line {lineno} ({case_id}): step {idx} missing 'name'.")
            req = step.get("request")
            if not isinstance(req, dict) or not isinstance(req.get("method"), str) or not isinstance(req.get("path"), str):
                raise ValueError(f"Line {lineno} ({case_id}): step {idx} missing valid 'request.method'/'request.path'.")
            if not isinstance(step.get("expect", {}), dict):
                raise ValueError(f"Line {lineno} ({case_id}): step {idx} 'expect' must be an object.")
        cases.append(obj)
    if not cases:
        raise ValueError(f"Dataset {path} contains no cases.")
    return cases


def parse_sse_events(raw_bytes: bytes) -> tuple[list[dict[str, Any]], bool]:
    """Parse SSE text into (json_events, saw_done)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    events: list[dict[str, Any]] = []
    saw_done = False
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].removeprefix(" ").strip()
        if data == "[DONE]":
            saw_done = True
            continue
        try:
            obj = json.loads(data)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            continue
    return events, saw_done


def reassemble_stream_tool_calls(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    by_index: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    for ev in events:
        choices = ev.get("choices")
        if not isinstance(choices, list):
            continue
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            fr = ch.get("finish_reason")
            if fr is not None:
                finish_reason = str(fr)
            delta = ch.get("delta")
            if not isinstance(delta, dict):
                continue
            tcs = delta.get("tool_calls")
            if not isinstance(tcs, list):
                continue
            for pos, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                idx_raw = tc.get("index")
                idx = idx_raw if isinstance(idx_raw, int) and not isinstance(idx_raw, bool) else pos
                entry = by_index.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function")
                if isinstance(fn, dict):
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["arguments"] += str(fn["arguments"])
    return [by_index[k] for k in sorted(by_index)], finish_reason


def extract_stream_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    usage_objs = [ev["usage"] for ev in events if isinstance(ev.get("usage"), dict)]
    text_parts: list[str] = []
    for ev in events:
        choices = ev.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                if isinstance(ch, dict):
                    delta = ch.get("delta")
                    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                        text_parts.append(delta["content"])
    tool_calls, finish_reason = reassemble_stream_tool_calls(events)
    return {
        "usage_chunk_count": len(usage_objs),
        "usage": usage_objs[-1] if usage_objs else None,
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
    }


def evaluate_assertions(
    expect: dict[str, Any],
    *,
    status_code: int,
    headers: dict[str, str],
    json_body: dict[str, Any] | None,
    raw_body_text: str | None = None,
    sse_events: list[dict[str, Any]] | None = None,
    sse_saw_done: bool = False,
    trace: dict[str, Any] | None = None,
    usage_delta_inr: Decimal | None = None,
) -> list[str]:
    """Return a list of redacted failure descriptions (empty list = pass)."""
    failures: list[str] = []
    hdrs = {k.lower(): v for k, v in headers.items()}

    if "status" in expect and status_code != int(expect["status"]):
        failures.append(f"Expected status {expect['status']}, got {status_code}.")

    for hname, hval in (expect.get("headers") or {}).items():
        actual = hdrs.get(hname.lower())
        if actual != str(hval):
            failures.append(f"Header '{hname}': expected '{hval}', got '{actual}'.")

    for hname in expect.get("headers_present") or []:
        if not hdrs.get(hname.lower()):
            failures.append(f"Expected header '{hname}' to be present and non-empty.")

    for hname, substr in (expect.get("headers_contains") or {}).items():
        actual = hdrs.get(hname.lower()) or ""
        if str(substr) not in actual:
            failures.append(f"Header '{hname}': expected substring '{substr}' in '{actual}'.")

    if "error_code" in expect:
        actual_code = _get_dotted(json_body, "error.code")
        if actual_code != expect["error_code"]:
            failures.append(f"error.code: expected '{expect['error_code']}', got '{actual_code}'.")

    for path, expected in (expect.get("json_equals") or {}).items():
        actual = _get_dotted(json_body, path)
        if actual != expected:
            failures.append(f"JSON '{path}': expected {expected!r}, got {actual!r}.")

    for path in expect.get("json_non_empty") or []:
        actual = _get_dotted(json_body, path)
        if not actual:
            failures.append(f"JSON '{path}': expected non-empty value, got {actual!r}.")

    for path in expect.get("json_positive") or []:
        actual = _get_dotted(json_body, path)
        if isinstance(actual, bool) or not isinstance(actual, (int, float)) or actual <= 0:
            failures.append(f"JSON '{path}': expected positive number, got {actual!r}.")

    for path, expected_sub in (expect.get("json_contains") or {}).items():
        actual = _get_dotted(json_body, path)
        actual_str = actual if isinstance(actual, str) else ""
        needles = expected_sub if isinstance(expected_sub, list) else [expected_sub]
        for needle in needles:
            if str(needle) not in actual_str:
                failures.append(f"JSON '{path}': expected substring '{needle}' in response field.")

    for path, forbidden_sub in (expect.get("json_not_contains") or {}).items():
        actual = _get_dotted(json_body, path)
        actual_str = actual if isinstance(actual, str) else ""
        needles = forbidden_sub if isinstance(forbidden_sub, list) else [forbidden_sub]
        for needle in needles:
            if str(needle) in actual_str:
                failures.append(f"JSON '{path}': forbidden substring present in response field.")

    if expect.get("raw_body_not_contains"):
        body_str = raw_body_text if raw_body_text is not None else (json.dumps(json_body) if json_body is not None else "")
        for needle in expect["raw_body_not_contains"]:
            if str(needle) in body_str:
                failures.append("Raw HTTP response body leaked a forbidden substring.")

    stream_only_keys = ("stream_done", "stream_has_text", "stream_usage_chunks", "stream_error_code")
    if sse_events is not None:
        sm = extract_stream_metrics(sse_events)
        if "stream_done" in expect:
            if expect["stream_done"] is True and not sse_saw_done:
                failures.append("SSE stream did not end with 'data: [DONE]'.")
            elif expect["stream_done"] is False and sse_saw_done:
                failures.append("SSE stream unexpectedly ended with 'data: [DONE]'.")
        if "stream_error_code" in expect:
            found_codes = [
                ev["error"].get("code")
                for ev in sse_events
                if isinstance(ev.get("error"), dict) and ev["error"].get("code") is not None
            ]
            if expect["stream_error_code"] not in found_codes:
                failures.append(
                    f"SSE stream error.code: expected '{expect['stream_error_code']}', got {found_codes!r}."
                )
        if expect.get("stream_has_text") is True and not sm["text"]:
            failures.append("SSE stream contained no content text deltas.")
        if "stream_usage_chunks" in expect and sm["usage_chunk_count"] != int(expect["stream_usage_chunks"]):
            failures.append(
                f"SSE usage dict chunks: expected {expect['stream_usage_chunks']}, got {sm['usage_chunk_count']}."
            )
        if "tool_calls_finish_reason" in expect and sm["finish_reason"] != expect["tool_calls_finish_reason"]:
            failures.append(
                f"Stream finish_reason: expected '{expect['tool_calls_finish_reason']}', got '{sm['finish_reason']}'."
            )
        if expect.get("tool_calls_valid_json") is True:
            if not sm["tool_calls"]:
                failures.append("Expected streamed tool_calls, got none.")
            for tc in sm["tool_calls"]:
                try:
                    parsed = json.loads(tc["arguments"])
                    if not isinstance(parsed, dict):
                        failures.append("Streamed tool_call arguments JSON must be an object.")
                except json.JSONDecodeError:
                    failures.append("Streamed tool_call arguments did not reassemble to valid JSON.")
    else:
        if any(k in expect for k in stream_only_keys):
            failures.append("Expected SSE stream response, but received a non-SSE response.")
        if "tool_calls_finish_reason" in expect:
            actual_fr = _get_dotted(json_body, "choices.0.finish_reason")
            if actual_fr != expect["tool_calls_finish_reason"]:
                failures.append(
                    f"finish_reason: expected '{expect['tool_calls_finish_reason']}', got '{actual_fr}'."
                )
        if expect.get("tool_calls_valid_json") is True:
            tcs = _get_dotted(json_body, "choices.0.message.tool_calls")
            if not isinstance(tcs, list) or not tcs:
                failures.append("Expected non-stream tool_calls, got none.")
            else:
                for tc in tcs:
                    args_str = _get_dotted(tc, "function.arguments")
                    if not isinstance(args_str, str):
                        failures.append("tool_call function.arguments must be a JSON string.")
                        continue
                    try:
                        parsed = json.loads(args_str)
                        if not isinstance(parsed, dict):
                            failures.append("tool_call arguments JSON must be an object.")
                    except json.JSONDecodeError:
                        failures.append("tool_call arguments is not valid JSON.")

    needs_trace = any(k.startswith("trace_") for k in expect)
    if needs_trace:
        if trace is None:
            failures.append("Expected trace in request_traces, but none was found.")
        else:
            if "trace_outcome" in expect and trace.get("outcome") != expect["trace_outcome"]:
                failures.append(
                    f"trace.outcome: expected '{expect['trace_outcome']}', got '{trace.get('outcome')}'."
                )
            if "trace_cache_status" in expect and trace.get("cache_status") != expect["trace_cache_status"]:
                failures.append(
                    f"trace.cache_status: expected '{expect['trace_cache_status']}', got '{trace.get('cache_status')}'."
                )
            if "trace_fallback_used" in expect and bool(trace.get("fallback_used")) != bool(expect["trace_fallback_used"]):
                failures.append(
                    f"trace.fallback_used: expected {expect['trace_fallback_used']}, got {trace.get('fallback_used')}."
                )
            if "trace_attempts_contains" in expect:
                attempts_str = str(trace.get("attempts") or "")
                if str(expect["trace_attempts_contains"]) not in attempts_str:
                    failures.append(
                        f"trace.attempts: expected substring '{expect['trace_attempts_contains']}' in '{attempts_str}'."
                    )
            if expect.get("trace_tokens_positive") is True:
                pt = int(trace.get("prompt_tokens") or 0)
                ot = int(trace.get("billable_output_tokens") or 0)
                if pt <= 0 or ot <= 0:
                    failures.append(
                        f"trace tokens: expected prompt>0 and billable_output>0, got prompt={pt}, billable_output={ot}."
                    )
            if expect.get("trace_cost_zero") is True:
                if _to_decimal(trace.get("cost_inr")) != Decimal("0"):
                    failures.append(f"trace.cost_inr: expected 0, got {trace.get('cost_inr')}.")
            if expect.get("trace_cost_equals_usage_delta") is True:
                if usage_delta_inr is None:
                    failures.append(
                        "trace_cost_equals_usage_delta requested, but team spent_inr delta was unavailable."
                    )
                else:
                    tc = _to_decimal(trace.get("cost_inr"))
                    if tc != usage_delta_inr:
                        failures.append(
                            f"trace.cost_inr ({tc}) != team spent_inr delta ({usage_delta_inr})."
                        )
            if expect.get("trace_not_contains"):
                p_prev = str(trace.get("prompt_preview") or "")
                r_prev = str(trace.get("response_preview") or "")
                for needle in expect["trace_not_contains"]:
                    if needle in p_prev or needle in r_prev:
                        failures.append("trace preview leaked a forbidden/PII string.")
            if expect.get("trace_response_not_contains"):
                r_prev = str(trace.get("response_preview") or "")
                for needle in expect["trace_response_not_contains"]:
                    if needle in r_prev:
                        failures.append("trace response_preview leaked a forbidden/PII string.")
            for cat, min_n in (expect.get("trace_redacted_counts_min") or {}).items():
                rc = trace.get("redacted_counts") if isinstance(trace.get("redacted_counts"), dict) else {}
                actual_n = int(rc.get(cat, 0))
                if actual_n < int(min_n):
                    failures.append(
                        f"trace.redacted_counts['{cat}']: expected >= {min_n}, got {actual_n}."
                    )

    return [_safe_text(msg) for msg in failures]


def summarize_results(case_results: list[EvalCaseResult]) -> dict[str, Any]:
    total = len(case_results)
    skipped = sum(1 for c in case_results if c.status == "skipped")
    executed = total - skipped
    passed = sum(1 for c in case_results if c.status == "passed")
    failed = sum(1 for c in case_results if c.status == "failed")
    pass_rate = round(passed / executed, 6) if executed > 0 else 0.0

    step_latencies = [s.latency_ms for c in case_results if c.status != "skipped" for s in c.steps]
    total_prompt_tokens = sum(c.prompt_tokens for c in case_results if c.status != "skipped")
    total_billable_output_tokens = sum(c.billable_output_tokens for c in case_results if c.status != "skipped")
    total_cost_inr = sum((c.cost_inr for c in case_results if c.status != "skipped"), Decimal("0"))

    executed_steps = [s for c in case_results if c.status != "skipped" for s in c.steps]
    cache_hits = sum(1 for s in executed_steps if s.cache_status in ("HIT", "HIT_SEMANTIC"))
    cache_hit_rate = round(cache_hits / len(executed_steps), 6) if executed_steps else 0.0
    fallback_count = sum(1 for s in executed_steps if s.fallback_used)

    by_category: dict[str, dict[str, int]] = {}
    for c in case_results:
        bucket = by_category.setdefault(c.category, {"total": 0, "executed": 0, "passed": 0, "failed": 0, "skipped": 0})
        bucket["total"] += 1
        if c.status == "skipped":
            bucket["skipped"] += 1
        else:
            bucket["executed"] += 1
            if c.status == "passed":
                bucket["passed"] += 1
            else:
                bucket["failed"] += 1

    return {
        "total": total,
        "executed": executed,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "pass_rate": pass_rate,
        "p50_latency_ms": percentile_nearest_rank(step_latencies, 50),
        "p95_latency_ms": percentile_nearest_rank(step_latencies, 95),
        "total_prompt_tokens": total_prompt_tokens,
        "total_billable_output_tokens": total_billable_output_tokens,
        "total_cost_inr": str(total_cost_inr),
        "cache_hits": cache_hits,
        "cache_hit_rate": cache_hit_rate,
        "fallback_count": fallback_count,
        "by_category": by_category,
    }


def check_thresholds(
    summary: dict[str, Any],
    *,
    min_pass_rate: float = 1.0,
    max_p95_ms: int | None = None,
    max_cost_inr: Decimal | None = None,
) -> list[str]:
    reasons: list[str] = []
    if summary["executed"] == 0:
        reasons.append("No eval cases were executed (executed == 0).")
        return reasons
    if summary["pass_rate"] < min_pass_rate:
        reasons.append(f"pass_rate {summary['pass_rate']} < min_pass_rate {min_pass_rate}.")
    if max_p95_ms is not None and summary["p95_latency_ms"] is not None:
        if summary["p95_latency_ms"] > max_p95_ms:
            reasons.append(f"p95_latency_ms {summary['p95_latency_ms']} > max_p95_ms {max_p95_ms}.")
    if max_cost_inr is not None:
        actual_cost = _to_decimal(summary["total_cost_inr"])
        if actual_cost > max_cost_inr:
            reasons.append(f"total_cost_inr {actual_cost} > max_cost_inr {max_cost_inr}.")
    return reasons


def build_report_dict(
    *,
    run_id: str,
    mode: str,
    dataset_path: str,
    base_url: str,
    summary: dict[str, Any],
    threshold_failures: list[str],
    case_results: list[EvalCaseResult],
) -> dict[str, Any]:
    sanitized_cases: list[dict[str, Any]] = []
    for c in case_results:
        sanitized_cases.append(
            {
                "id": c.case_id,
                "category": c.category,
                "status": c.status,
                "skip_reason": _safe_text(c.skip_reason) if c.skip_reason else None,
                "latency_ms": c.latency_ms,
                "prompt_tokens": c.prompt_tokens,
                "billable_output_tokens": c.billable_output_tokens,
                "cost_inr": str(c.cost_inr),
                "failures": [_safe_text(f) for f in c.failures],
                "steps": [
                    {
                        "name": s.name,
                        "status": s.status,
                        "status_code": s.status_code,
                        "latency_ms": s.latency_ms,
                        "provider": s.provider,
                        "cache_status": s.cache_status,
                        "fallback_used": s.fallback_used,
                        "trace_id": s.trace_id,
                        "prompt_tokens": s.prompt_tokens,
                        "billable_output_tokens": s.billable_output_tokens,
                        "cost_inr": str(s.cost_inr),
                        "failures": [_safe_text(f) for f in s.failures],
                    }
                    for s in c.steps
                ],
            }
        )
    return {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "dataset": dataset_path,
        "base_url": base_url,
        "summary": summary,
        "threshold_failures": [_safe_text(r) for r in threshold_failures],
        "cases": sanitized_cases,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# Tomato AI Eval Report — `{report['run_id']}`",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Mode:** `{report['mode']}`",
        f"- **Dataset:** `{report['dataset']}`",
        f"- **Target:** `{report['base_url']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total / Executed / Skipped | {s['total']} / {s['executed']} / {s['skipped']} |",
        f"| Passed / Failed | {s['passed']} / {s['failed']} |",
        f"| Pass Rate | {s['pass_rate'] * 100:.2f}% |",
        f"| Latency p50 / p95 (ms) | {s['p50_latency_ms']} / {s['p95_latency_ms']} |",
        f"| Tokens (prompt / billable output) | {s['total_prompt_tokens']} / {s['total_billable_output_tokens']} |",
        f"| Total Cost (INR) | {s['total_cost_inr']} |",
        f"| Cache Hits (rate) | {s['cache_hits']} ({s['cache_hit_rate'] * 100:.2f}%) |",
        f"| Fallbacks | {s['fallback_count']} |",
        "",
    ]
    if report["threshold_failures"]:
        lines.append("## Threshold Failures")
        lines.append("")
        for reason in report["threshold_failures"]:
            lines.append(f"- {_safe_text(reason)}")
        lines.append("")

    lines.append("## Cases")
    lines.append("")
    lines.append("| Case | Category | Status | Latency (ms) | Cost (INR) | Notes |")
    lines.append("|---|---|---|---|---|---|")
    for c in report["cases"]:
        if c["status"] == "skipped":
            notes = _safe_text(c.get("skip_reason") or "skipped")
        elif c["failures"]:
            notes = _safe_text("; ".join(c["failures"]))
        else:
            notes = "ok"
        notes = notes.replace("|", "\\|")
        lines.append(
            f"| `{c['id']}` | `{c['category']}` | {c['status'].upper()} | {c['latency_ms']} | {c['cost_inr']} | {notes} |"
        )
    lines.append("")
    return "\n".join(lines)


def _wait_for_trace(client: httpx.Client, base_url: str, trace_id: str, timeout_s: float) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"{base_url}/api/eval/traces", params={"trace_id": trace_id}, timeout=10.0)
        if resp.status_code == 200:
            traces = resp.json().get("traces") or []
            if traces:
                return traces[0]
        time.sleep(0.2)
    return None


def _get_team_spent_inr(client: httpx.Client, base_url: str, team_id: int) -> Decimal | None:
    resp = client.get(f"{base_url}/api/eval/team/{team_id}/usage", timeout=10.0)
    if resp.status_code != 200:
        return None
    return _to_decimal(resp.json().get("spent_inr"))


def run_eval(
    *,
    dataset_path: Path,
    base_url: str,
    mode: str,
    confirm_live: bool,
    api_key: str | None,
    output_dir: Path,
    reset_state: bool,
    trace_timeout_s: float,
    min_pass_rate: float,
    max_p95_ms: int | None,
    max_cost_inr: Decimal | None,
) -> tuple[int, dict[str, Any], Path, Path]:
    if mode == "live" and not confirm_live:
        print("Refusing to run with --mode live without --confirm-live.", file=sys.stderr)
        return 1, {}, Path(), Path()

    cases = load_dataset(dataset_path)
    base_url = base_url.rstrip("/")
    run_id = f"eval-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"

    with httpx.Client(timeout=30.0) as client:
        # Probe eval hooks up front.
        hooks_probe = client.get(f"{base_url}/api/eval/providers", timeout=10.0)
        hooks_enabled = hooks_probe.status_code == 200
        if not hooks_enabled:
            if not api_key:
                print(
                    f"Eval hooks unavailable (HTTP {hooks_probe.status_code} from GET /api/eval/providers). "
                    "Enable EVAL_HOOKS_ENABLED=true or supply --api-key / EVAL_API_KEY.",
                    file=sys.stderr,
                )
                return 1, {}, Path(), Path()

        if hooks_enabled and mode == "mock":
            reset_resp = client.post(f"{base_url}/api/eval/providers/health/reset", timeout=10.0)
            if not (200 <= reset_resp.status_code < 300):
                print(
                    f"Failed to reset provider health state: HTTP {reset_resp.status_code}",
                    file=sys.stderr,
                )
                return 1, {}, Path(), Path()
            if reset_state:
                for path in ("/api/eval/cache", "/api/eval/traces"):
                    del_resp = client.delete(f"{base_url}{path}", timeout=10.0)
                    if not (200 <= del_resp.status_code < 300):
                        print(
                            f"Failed to reset state via DELETE {path}: HTTP {del_resp.status_code}",
                            file=sys.stderr,
                        )
                        return 1, {}, Path(), Path()

        case_results: list[EvalCaseResult] = []
        for case in cases:
            cid = case["id"]
            cat = case["category"]
            if mode == "live" and case.get("mock_only"):
                case_results.append(
                    EvalCaseResult(
                        case_id=cid,
                        category=cat,
                        status="skipped",
                        skip_reason="mock_only case skipped in live mode",
                    )
                )
                continue
            if not hooks_enabled and case.get("needs_eval_hooks"):
                case_results.append(
                    EvalCaseResult(
                        case_id=cid,
                        category=cat,
                        status="skipped",
                        skip_reason="needs_eval_hooks case skipped because eval hooks are disabled",
                    )
                )
                continue

            team_id: int | None = None
            case_api_key = api_key
            if hooks_enabled:
                team_resp = client.post(
                    f"{base_url}/api/eval/team",
                    json=case.get("team") or {},
                    timeout=10.0,
                )
                if team_resp.status_code != 200:
                    case_results.append(
                        EvalCaseResult(
                            case_id=cid,
                            category=cat,
                            status="failed",
                            failures=[_safe_text(f"Failed to provision eval team: HTTP {team_resp.status_code}")],
                        )
                    )
                    continue
                team_data = team_resp.json()
                team_id = int(team_data["team_id"])
                case_api_key = team_data["api_key"]

            step_results: list[EvalStepResult] = []
            case_failures: list[str] = []
            case_prompt_tokens = 0
            case_output_tokens = 0
            case_cost_inr = Decimal("0")
            case_latency_ms = 0

            for step in case["steps"]:
                req_spec = step["request"]
                method = req_spec["method"].upper()
                req_path = req_spec["path"]
                url = f"{base_url}{req_path if req_path.startswith('/') else '/' + req_path}"
                req_headers = dict(req_spec.get("headers") or {})
                if mode == "live":
                    req_headers = strip_mock_headers(req_headers)
                if case_api_key:
                    req_headers["Authorization"] = f"Bearer {case_api_key}"
                req_json = req_spec.get("json")
                is_stream = isinstance(req_json, dict) and req_json.get("stream") is True
                expect = step.get("expect") or {}

                spent_before = (
                    _get_team_spent_inr(client, base_url, team_id)
                    if hooks_enabled and team_id is not None
                    else None
                )

                t0 = time.monotonic()
                json_body: dict[str, Any] | None = None
                raw_body_text: str = ""
                sse_events: list[dict[str, Any]] | None = None
                sse_saw_done = False
                if is_stream:
                    with client.stream(method, url, headers=req_headers, json=req_json, timeout=30.0) as resp:
                        raw_bytes = resp.read()
                        status_code = resp.status_code
                        resp_headers = dict(resp.headers)
                    raw_body_text = raw_bytes.decode("utf-8", errors="replace")
                    if "text/event-stream" in resp_headers.get("content-type", "").lower():
                        sse_events, sse_saw_done = parse_sse_events(raw_bytes)
                    else:
                        try:
                            parsed = json.loads(raw_body_text)
                            json_body = parsed if isinstance(parsed, dict) else None
                        except ValueError:
                            json_body = None
                else:
                    resp = client.request(method, url, headers=req_headers, json=req_json, timeout=30.0)
                    status_code = resp.status_code
                    resp_headers = dict(resp.headers)
                    raw_body_text = resp.text
                    try:
                        parsed = resp.json()
                        json_body = parsed if isinstance(parsed, dict) else None
                    except ValueError:
                        json_body = None
                latency_ms = int((time.monotonic() - t0) * 1000)

                trace_id = resp_headers.get("x-tomato-trace-id")
                trace_obj: dict[str, Any] | None = None
                if hooks_enabled and trace_id and (step.get("wait_for_trace") or any(k.startswith("trace_") for k in expect)):
                    trace_obj = _wait_for_trace(client, base_url, trace_id, trace_timeout_s)

                spent_after = (
                    _get_team_spent_inr(client, base_url, team_id)
                    if hooks_enabled and team_id is not None
                    else None
                )
                usage_delta_inr = (
                    (spent_after - spent_before)
                    if (spent_before is not None and spent_after is not None)
                    else None
                )

                failures = evaluate_assertions(
                    expect,
                    status_code=status_code,
                    headers=resp_headers,
                    json_body=json_body,
                    raw_body_text=raw_body_text,
                    sse_events=sse_events,
                    sse_saw_done=sse_saw_done,
                    trace=trace_obj,
                    usage_delta_inr=usage_delta_inr,
                )

                p_tok = int(trace_obj.get("prompt_tokens") or 0) if trace_obj else 0
                o_tok = int(trace_obj.get("billable_output_tokens") or 0) if trace_obj else 0
                step_cost = _to_decimal(trace_obj.get("cost_inr")) if trace_obj else (usage_delta_inr or Decimal("0"))

                sr = EvalStepResult(
                    name=step["name"],
                    status="passed" if not failures else "failed",
                    status_code=status_code,
                    latency_ms=latency_ms,
                    provider=resp_headers.get("x-tomato-provider"),
                    cache_status=resp_headers.get("x-tomato-cache"),
                    fallback_used=resp_headers.get("x-tomato-fallback", "").lower() == "true",
                    trace_id=trace_id,
                    prompt_tokens=p_tok,
                    billable_output_tokens=o_tok,
                    cost_inr=step_cost,
                    failures=failures,
                )
                step_results.append(sr)
                case_latency_ms += latency_ms
                case_prompt_tokens += p_tok
                case_output_tokens += o_tok
                case_cost_inr += step_cost
                for f in failures:
                    case_failures.append(f"[{step['name']}] {f}")

            if hooks_enabled and mode == "mock" and case.get("reset_cb_after"):
                reset_resp = client.post(f"{base_url}/api/eval/providers/health/reset", timeout=10.0)
                if not (200 <= reset_resp.status_code < 300):
                    print(
                        f"Failed to reset provider health after case '{cid}': HTTP {reset_resp.status_code}",
                        file=sys.stderr,
                    )
                    return 1, {}, Path(), Path()

            case_results.append(
                EvalCaseResult(
                    case_id=cid,
                    category=cat,
                    status="passed" if not case_failures else "failed",
                    steps=step_results,
                    latency_ms=case_latency_ms,
                    prompt_tokens=case_prompt_tokens,
                    billable_output_tokens=case_output_tokens,
                    cost_inr=case_cost_inr,
                    failures=case_failures,
                )
            )

    summary = summarize_results(case_results)
    threshold_failures = check_thresholds(
        summary,
        min_pass_rate=min_pass_rate,
        max_p95_ms=max_p95_ms,
        max_cost_inr=max_cost_inr,
    )
    report = build_report_dict(
        run_id=run_id,
        mode=mode,
        dataset_path=str(dataset_path),
        base_url=base_url,
        summary=summary,
        threshold_failures=threshold_failures,
        case_results=case_results,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{run_id}.json"
    md_path = output_dir / f"{run_id}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    exit_code = 0 if not threshold_failures else 1
    return exit_code, report, json_path, md_path


def _parse_optional_decimal(raw: str | None) -> Decimal | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        val = Decimal(raw)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("Must be a finite non-negative decimal.") from exc
    if not val.is_finite() or val < 0:
        raise argparse.ArgumentTypeError("Must be a finite non-negative decimal.")
    return val


def load_matrix_dataset(dataset_path: Path, *, max_cases: int = 50) -> list[dict[str, Any]]:
    if not dataset_path.is_file():
        raise ValueError(f"Matrix dataset not found: {dataset_path.name}")
    cases: list[dict[str, Any]] = []
    for line_no, raw in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no}: expected JSON object")
        for req in ("case_id", "messages", "expect"):
            if req not in obj:
                raise ValueError(f"Line {line_no}: missing required field '{req}'")
        if not isinstance(obj["messages"], list) or not isinstance(obj["expect"], dict):
            raise ValueError(f"Line {line_no}: invalid messages/expect types")
        cases.append(obj)
        if len(cases) > max_cases:
            raise ValueError(f"Matrix dataset exceeds max_cases={max_cases}")
    if not cases:
        raise ValueError("Matrix dataset is empty.")
    return cases


def evaluate_matrix_expectation(content: str | None, expect: dict[str, Any]) -> tuple[bool, list[str]]:
    text = content or ""
    failures: list[str] = []
    if expect.get("non_empty") is True and not text.strip():
        failures.append("output is empty")
    if "max_chars" in expect:
        limit = expect["max_chars"]
        if isinstance(limit, int) and not isinstance(limit, bool) and len(text) > limit:
            failures.append(f"output length {len(text)} exceeds max_chars={limit}")
    if "equals" in expect and text.strip() != str(expect["equals"]).strip():
        failures.append("equals mismatch")
    if "contains" in expect:
        needles = expect["contains"] if isinstance(expect["contains"], list) else [expect["contains"]]
        for needle in needles:
            if str(needle) not in text:
                failures.append(f"missing substring: {_safe_text(needle)[:40]}")
    if "contains_ci" in expect:
        needles = expect["contains_ci"] if isinstance(expect["contains_ci"], list) else [expect["contains_ci"]]
        lowered = text.lower()
        for needle in needles:
            if str(needle).lower() not in lowered:
                failures.append(f"missing substring (ci): {_safe_text(needle)[:40]}")
    if "json_equals" in expect or "json_contains" in expect:
        try:
            parsed = json.loads(text)
        except ValueError:
            failures.append("output is not valid JSON")
            return False, failures
        if "json_equals" in expect and parsed != expect["json_equals"]:
            failures.append("json_equals mismatch")
        if "json_contains" in expect:
            expected_kv = expect["json_contains"]
            if not isinstance(parsed, dict) or not isinstance(expected_kv, dict):
                failures.append("json_contains expects objects")
            else:
                for k, v in expected_kv.items():
                    if k not in parsed or parsed[k] != v:
                        failures.append(f"json_contains mismatch for key '{_safe_text(k)}'")
    return not failures, failures


def summarize_matrix_cells(
    cells: list[dict[str, Any]],
    prompt_versions: list[int],
    models: list[str],
) -> dict[str, Any]:
    by_key = {(int(c["prompt_version"]), str(c["model"])): c for c in cells}
    deltas_v2_minus_v1: dict[str, dict[str, Any]] = {}
    if len(prompt_versions) >= 2:
        v_low, v_high = int(prompt_versions[0]), int(prompt_versions[-1])
        for model in models:
            c1 = by_key.get((v_low, model))
            c2 = by_key.get((v_high, model))
            if c1 is not None and c2 is not None:
                p95_1 = c1["p95_ms"]
                p95_2 = c2["p95_ms"]
                deltas_v2_minus_v1[model] = {
                    "from_version": v_low,
                    "to_version": v_high,
                    "accuracy_delta": round(float(c2["accuracy"]) - float(c1["accuracy"]), 6),
                    "p95_ms_delta": (p95_2 - p95_1) if (p95_1 is not None and p95_2 is not None) else None,
                    "cost_inr_delta": str(Decimal(str(c2["total_cost_inr"])) - Decimal(str(c1["total_cost_inr"]))),
                }

    def _has_non_error_cases(c: dict[str, Any]) -> bool:
        if "passed" in c or "failed" in c:
            return (max(0, int(c.get("passed", 0))) + max(0, int(c.get("failed", 0)))) > 0
        if "total" in c or "errors" in c:
            return (max(0, int(c.get("total", 0))) - max(0, int(c.get("errors", 0)))) > 0
        return float(c.get("accuracy", 0.0)) > 0.0

    eligible_cells = [c for c in cells if _has_non_error_cases(c)]
    best_acc = max(eligible_cells, key=lambda c: (float(c["accuracy"]), -Decimal(str(c["total_cost_inr"])))) if eligible_cells else None
    lowest_cost = min(eligible_cells, key=lambda c: (Decimal(str(c["total_cost_inr"])), -float(c["accuracy"]))) if eligible_cells else None
    timed_cells = [c for c in eligible_cells if c.get("p95_ms") is not None]
    fastest_p95 = min(timed_cells, key=lambda c: (int(c["p95_ms"]), -float(c["accuracy"]))) if timed_cells else None

    def _brief(cell: dict[str, Any] | None) -> dict[str, Any] | None:
        if cell is None:
            return None
        err_cnt = max(0, int(cell.get("errors", 0)))
        return {
            "prompt_version": int(cell["prompt_version"]),
            "model": cell["model"],
            "accuracy": float(cell["accuracy"]),
            "p95_ms": cell["p95_ms"],
            "total_cost_inr": str(cell["total_cost_inr"]),
            "cost_per_1k_requests": cell.get("cost_per_1k_requests"),
            "errors": err_cnt,
            "has_errors": err_cnt > 0,
        }

    cells_with_errors = [
        {
            "prompt_version": int(c["prompt_version"]),
            "model": c["model"],
            "errors": max(0, int(c.get("errors", 0))),
            "total": max(0, int(c.get("total", 0))),
        }
        for c in cells
        if max(0, int(c.get("errors", 0))) > 0
    ]

    total_cases = sum(max(0, int(c.get("total", 0))) for c in cells)
    total_errors = sum(max(0, int(c.get("errors", 0))) for c in cells)
    total_non_error = sum(max(0, int(c.get("passed", 0))) + max(0, int(c.get("failed", 0))) for c in cells)
    run_total_cost = sum((_to_decimal(c.get("total_cost_inr", "0")) for c in cells), Decimal("0"))
    run_total_cost_q = run_total_cost.quantize(_SIX_DP, rounding=ROUND_HALF_UP)

    return {
        "cell_count": len(cells),
        "total_cases": total_cases,
        "total_errors": total_errors,
        "total_non_error": total_non_error,
        "total_cost_inr": str(run_total_cost_q),
        "cost_per_1k_requests": compute_cost_per_1k_requests(run_total_cost_q, total_non_error),
        "deltas_v2_minus_v1": deltas_v2_minus_v1,
        "best_accuracy": _brief(best_acc),
        "lowest_cost": _brief(lowest_cost),
        "fastest_p95": _brief(fastest_p95),
        "cells_with_errors": cells_with_errors,
    }


def _eval_retry_delay_s(resp: httpx.Response, attempt: int, base_backoff_s: float) -> float:
    ra = resp.headers.get("retry-after")
    if ra is not None:
        try:
            parsed = float(ra.strip())
            if math.isfinite(parsed) and parsed > 0:
                return min(5.0, max(0.05, parsed))
        except ValueError:
            pass
    return min(5.0, base_backoff_s * (2**attempt))


async def run_matrix_eval_async(
    *,
    dataset_path: Path,
    base_url: str,
    api_key: str,
    prompt_name: str,
    prompt_versions: list[int],
    models: list[str],
    cost_lookup_fn: Any | None = None,
    timeout_s: float = 30.0,
    max_cells: int = 16,
    max_cases: int = 50,
    max_transient_retries: int = 2,
    retry_base_backoff_s: float = 0.5,
) -> dict[str, Any]:
    if not prompt_versions or not models:
        raise ValueError("prompt_versions and models must both be non-empty.")
    if len(prompt_versions) * len(models) > max_cells:
        raise ValueError(f"Matrix exceeds max_cells={max_cells}.")
    cases = load_matrix_dataset(dataset_path, max_cases=max_cases)
    clean_base = base_url.rstrip("/")
    cells: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        for pv in prompt_versions:
            for model in models:
                latencies: list[int] = []
                total_cost = Decimal("0")
                total_tokens = 0
                passed = 0
                failed = 0
                errors = 0
                case_rows: list[dict[str, Any]] = []
                for case in cases:
                    body: dict[str, Any] = {
                        "model": model,
                        "messages": case["messages"],
                        "tomato_prompt": {
                            "name": prompt_name,
                            "version": int(pv),
                            "variables": case.get("variables") if isinstance(case.get("variables"), dict) else {},
                        },
                    }
                    raw_max_tokens = case.get("max_tokens")
                    if isinstance(raw_max_tokens, int) and not isinstance(raw_max_tokens, bool) and raw_max_tokens > 0:
                        body["max_tokens"] = raw_max_tokens
                    t0 = time.monotonic()
                    trace_id: str | None = None
                    case_cost = Decimal("0")
                    case_tokens = 0
                    try:
                        resp = None
                        attempts_used = 0
                        for attempt in range(max(0, int(max_transient_retries)) + 1):
                            attempts_used = attempt + 1
                            resp = await client.post(
                                f"{clean_base}/v1/chat/completions",
                                headers={
                                    "Authorization": f"Bearer {api_key}",
                                    "X-Tomato-Cache-Control": "no-cache",
                                },
                                json=body,
                            )
                            if resp.status_code in (429, 503) and attempt < max(0, int(max_transient_retries)):
                                import asyncio as _aio

                                await _aio.sleep(_eval_retry_delay_s(resp, attempt, max(0.0, float(retry_base_backoff_s))))
                                continue
                            break
                        assert resp is not None
                        latency_ms = int((time.monotonic() - t0) * 1000)
                        latencies.append(latency_ms)
                        trace_id = resp.headers.get("x-tomato-trace-id")
                        if resp.status_code != 200:
                            errors += 1
                            case_rows.append(
                                {
                                    "case_id": case["case_id"],
                                    "status": "error",
                                    "status_code": resp.status_code,
                                    "latency_ms": latency_ms,
                                    "attempts": attempts_used,
                                    "trace_id": trace_id,
                                    "failures": [f"HTTP {resp.status_code}"],
                                }
                            )
                            continue
                        resp_json = resp.json()
                        usage = resp_json.get("usage") if isinstance(resp_json, dict) else None
                        if isinstance(usage, dict):
                            pt = usage.get("prompt_tokens")
                            tt = usage.get("total_tokens")
                            ct = usage.get("completion_tokens")
                            if isinstance(tt, int) and not isinstance(tt, bool):
                                case_tokens = max(0, tt)
                            elif isinstance(pt, int) and isinstance(ct, int):
                                case_tokens = max(0, pt) + max(0, ct)
                        if cost_lookup_fn is not None and trace_id:
                            looked_up = await cost_lookup_fn(trace_id)
                            if looked_up is not None:
                                case_cost, ledger_tokens = looked_up
                                if ledger_tokens > 0:
                                    case_tokens = ledger_tokens
                        content = ""
                        choices = resp_json.get("choices") if isinstance(resp_json, dict) else None
                        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                            msg = choices[0].get("message")
                            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                                content = msg["content"]
                        ok, fails = evaluate_matrix_expectation(content, case["expect"])
                        if ok:
                            passed += 1
                            status = "passed"
                        else:
                            failed += 1
                            status = "failed"
                        total_cost += case_cost
                        total_tokens += case_tokens
                        case_rows.append(
                            {
                                "case_id": case["case_id"],
                                "status": status,
                                "status_code": 200,
                                "latency_ms": latency_ms,
                                "attempts": attempts_used,
                                "trace_id": trace_id,
                                "cost_inr": str(case_cost),
                                "tokens": case_tokens,
                                "failures": fails,
                            }
                        )
                    except Exception as exc:
                        latency_ms = int((time.monotonic() - t0) * 1000)
                        errors += 1
                        case_rows.append(
                            {
                                "case_id": case["case_id"],
                                "status": "error",
                                "status_code": None,
                                "latency_ms": latency_ms,
                                "trace_id": trace_id,
                                "failures": [type(exc).__name__],
                            }
                        )
                total = len(cases)
                non_error_count = passed + failed
                accuracy = round(passed / total, 6) if total > 0 else 0.0
                total_cost_q = total_cost.quantize(_SIX_DP, rounding=ROUND_HALF_UP)
                cells.append(
                    {
                        "prompt_version": int(pv),
                        "model": model,
                        "total": total,
                        "passed": passed,
                        "failed": failed,
                        "errors": errors,
                        "has_errors": errors > 0,
                        "pass_rate": accuracy,
                        "accuracy": accuracy,
                        "p50_ms": percentile_nearest_rank(latencies, 50),
                        "p95_ms": percentile_nearest_rank(latencies, 95),
                        "total_cost_inr": str(total_cost_q),
                        "cost_per_1k_requests": compute_cost_per_1k_requests(total_cost_q, non_error_count),
                        "total_tokens": total_tokens,
                        "cases": case_rows,
                    }
                )

    summary = summarize_matrix_cells(cells, prompt_versions, models)
    return {
        "dataset_name": dataset_path.name,
        "prompt_name": prompt_name,
        "prompt_versions": [int(v) for v in prompt_versions],
        "models": list(models),
        "summary": summary,
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tomato AI Platform Automated Eval Runner")
    parser.add_argument("--dataset", default="evals/datasets/stage6a_core.jsonl", help="Path to JSONL dataset")
    parser.add_argument("--base-url", default=os.getenv("EVAL_BASE_URL", "http://127.0.0.1:8080"), help="Gateway/Caddy base URL")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock", help="Eval mode (default: mock)")
    parser.add_argument("--confirm-live", action="store_true", help="Required when --mode live is set")
    parser.add_argument("--api-key", default=os.getenv("EVAL_API_KEY"), help="Optional Bearer key when eval hooks are disabled")
    parser.add_argument("--output-dir", default="evals/reports", help="Directory for JSON and Markdown reports")
    parser.add_argument("--reset-state", action="store_true", help="Explicitly clear cache and traces in mock mode")
    parser.add_argument("--trace-timeout-s", type=float, default=10.0, help="Bounded poll timeout for traces")
    parser.add_argument("--min-pass-rate", type=float, default=1.0, help="Minimum pass_rate threshold (0.0-1.0)")
    parser.add_argument("--max-p95-ms", type=int, default=None, help="Optional maximum p95 latency in ms")
    parser.add_argument("--max-cost-inr", type=_parse_optional_decimal, default=None, help="Optional max total cost in INR")
    parser.add_argument("--matrix", action="store_true", help="Run cross-model prompt version matrix mode")
    parser.add_argument("--prompt-name", default=None, help="Prompt name for --matrix mode")
    parser.add_argument("--prompt-versions", default="1,2", help="Comma-separated prompt versions for --matrix mode")
    parser.add_argument("--models", default="mock-a-model,mock-b-model", help="Comma-separated models for --matrix mode")
    args = parser.parse_args(argv)

    if args.matrix:
        import asyncio as _asyncio

        if args.mode == "live" and not args.confirm_live:
            print("Eval runner error: --mode live requires --confirm-live", file=sys.stderr)
            return 1
        if not args.prompt_name or not args.api_key:
            print("Eval runner error: --matrix requires --prompt-name and --api-key", file=sys.stderr)
            return 1
        versions = [int(v.strip()) for v in args.prompt_versions.split(",") if v.strip()]
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        matrix_report = _asyncio.run(
            run_matrix_eval_async(
                dataset_path=Path(args.dataset),
                base_url=args.base_url,
                api_key=args.api_key,
                prompt_name=args.prompt_name,
                prompt_versions=versions,
                models=models,
            )
        )
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"matrix-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        json_path = out_dir / f"{run_id}.json"
        json_path.write_text(json.dumps(matrix_report, indent=2), encoding="utf-8")
        print(f"run_id={run_id} cells={matrix_report['summary']['cell_count']} report={json_path}")
        return 0

    try:
        exit_code, report, json_path, md_path = run_eval(
            dataset_path=Path(args.dataset),
            base_url=args.base_url,
            mode=args.mode,
            confirm_live=args.confirm_live,
            api_key=args.api_key,
            output_dir=Path(args.output_dir),
            reset_state=args.reset_state,
            trace_timeout_s=args.trace_timeout_s,
            min_pass_rate=args.min_pass_rate,
            max_p95_ms=args.max_p95_ms,
            max_cost_inr=args.max_cost_inr,
        )
    except ValueError as exc:
        print(f"Eval runner error: {exc}", file=sys.stderr)
        return 1

    if report:
        s = report["summary"]
        print(
            f"run_id={report['run_id']} mode={report['mode']} "
            f"total={s['total']} executed={s['executed']} passed={s['passed']} "
            f"failed={s['failed']} skipped={s['skipped']} "
            f"pass_rate={s['pass_rate']:.4f} p50_ms={s['p50_latency_ms']} p95_ms={s['p95_latency_ms']} "
            f"total_cost_inr={s['total_cost_inr']} exit_code={exit_code}"
        )
        print(f"reports: {json_path} | {md_path}")
        if report["threshold_failures"]:
            for r in report["threshold_failures"]:
                print(f"threshold_failure: {r}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
