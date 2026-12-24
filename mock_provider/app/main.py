"""Mock OpenAI-compatible provider for offline tests and future load tests ONLY.

Not a real LLM. Never logs message contents or API key values.
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("mock_provider")

PROVIDER_NAME = os.getenv("PROVIDER_NAME", "mock")
MODEL_NAME = os.getenv("MODEL_NAME", f"{PROVIDER_NAME}-model")
_TOOL_MARKER = re.compile(r"\[mock_tool:([A-Za-z0-9_\-]+)\]")

app = FastAPI(title=f"Tomato Mock Provider ({PROVIDER_NAME})")

# Counters only — never store message contents or key values.
_STATS = {
    "requests_total": 0,
    "streams_aborted": 0,
    "saw_tomato_key_count": 0,
}


def _extract_last_user_message(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                return "".join(parts)
            return str(content)
    return ""


def _split_into_chunks(text: str, min_chunks: int = 3) -> list[str]:
    if not text:
        return ["", "", ""]
    if len(text) <= min_chunks:
        return list(text) + [""] * (min_chunks - len(text))
    size = max(1, (len(text) + min_chunks - 1) // min_chunks)
    chunks = [text[i : i + size] for i in range(0, len(text), size)]
    while len(chunks) < min_chunks:
        chunks.append("")
    return chunks


def _deterministic_usage(prompt_text: str, completion_text: str) -> dict[str, int]:
    prompt_tokens = max(1, len(prompt_text.split()))
    completion_tokens = max(1, len(completion_text.split()))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _parse_delay_ms(request: Request) -> int:
    raw = request.headers.get("x-mock-delay-ms", "0").strip()
    try:
        val = int(raw)
    except ValueError:
        return 0
    return max(0, min(val, 2000))


def _parse_thinking_tokens(request: Request) -> int:
    raw = request.headers.get("x-mock-thinking-tokens", "0").strip()
    try:
        val = int(raw)
    except ValueError:
        return 0
    return max(0, min(val, 10000))


def _parse_fail_action(request: Request) -> str | None:
    """Return fault action targeting PROVIDER_NAME from X-Mock-Fail-Map, else None."""
    raw = request.headers.get("x-mock-fail-map", "").strip()
    if not raw:
        return None
    for part in raw.split(","):
        if "=" not in part:
            continue
        target, action = part.split("=", 1)
        if target.strip() == PROVIDER_NAME:
            return action.strip()
    return None


def _pick_tool_name(payload: dict[str, Any], request: Request, last_user: str) -> str | None:
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return None
    force = request.headers.get("x-mock-force-tool", "").lower() == "true"
    match = _TOOL_MARKER.search(last_user)
    if match:
        return match.group(1)
    if force:
        first_fn = tools[0].get("function", {}) if isinstance(tools[0], dict) else {}
        return str(first_fn.get("name") or "mock_fn")
    return None


def _scripted_refund_agent_step(messages: list[dict[str, Any]]) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Deterministic multi-turn tool script for [mock_refund_agent] requests."""
    user_texts = [
        str(m.get("content", ""))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    if not any("[mock_refund_agent]" in t for t in user_texts):
        return None, None, None
    order_match = re.search(r"\bORD-\d+\b", " ".join(user_texts))
    order_id = order_match.group(0) if order_match else "ORD-1001"
    tool_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
    step = len(tool_msgs)
    if step == 0:
        return "lookup_order", {"order_id": order_id}, None
    if step == 1:
        return "check_refund_eligibility", {"order_id": order_id}, None
    if step == 2:
        try:
            elig = json.loads(str(tool_msgs[-1].get("content", "{}")))
        except ValueError:
            elig = {}
        if elig.get("eligible"):
            return "issue_refund", {"order_id": order_id, "amount_inr": elig.get("amount_inr", 0), "reason": "eligible_refund"}, None
        if elig.get("requires_escalation"):
            return "escalate_to_human", {"order_id": order_id, "reason": str(elig.get("reason", "high_value"))}, None
        return None, None, f"Order {order_id} is ineligible for refund: {elig.get('reason', 'unknown')}."
    try:
        last_res = json.loads(str(tool_msgs[-1].get("content", "{}")))
    except ValueError:
        last_res = {}
    if last_res.get("issued"):
        return None, None, f"Refund issued for {order_id} (amount {last_res.get('amount_inr')} INR)."
    if last_res.get("escalated"):
        return None, None, f"Order {order_id} escalated to human review ({last_res.get('reason')})."
    return None, None, f"Order {order_id} resolved: {json.dumps(last_res)}."


_INSPECT_PII_RES = (
    re.compile(r"\btmt_[A-Za-z0-9_-]{6,}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"),
    re.compile(
        r"(?<!\d)(?<![A-Za-z]-)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)"
        r"|(?<!\d)(?<![A-Za-z]-)(?:\+91[\s.-]?|0)?[6-9]\d{4}[\s.-]?\d{5}(?!\d)"
    ),
)


def _collect_json_scalars(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, int) and not isinstance(value, bool):
        out.append(str(value))
    elif isinstance(value, list):
        for item in value:
            _collect_json_scalars(item, out)
    elif isinstance(value, dict):
        for v in value.values():
            _collect_json_scalars(v, out)


def _collect_arguments_texts(raw_args: str, out: list[str]) -> None:
    try:
        parsed = json.loads(raw_args)
    except ValueError:
        out.append(raw_args)
        return
    _collect_json_scalars(parsed, out)


def _collect_message_texts(messages: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    args = tc["function"].get("arguments")
                    if isinstance(args, str):
                        _collect_arguments_texts(args, texts)
        fc = m.get("function_call")
        if isinstance(fc, dict) and isinstance(fc.get("arguments"), str):
            _collect_arguments_texts(fc["arguments"], texts)
    return texts


def _inspect_headers(payload: dict[str, Any], request: Request) -> dict[str, str]:
    if request.headers.get("x-mock-inspect", "").lower() != "true":
        return {}
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    saw_name = any(isinstance(m, dict) and "name" in m for m in messages)
    saw_extra = any(
        isinstance(m, dict)
        and isinstance(m.get("tool_calls"), list)
        and any(isinstance(tc, dict) and "extra_content" in tc for tc in m["tool_calls"])
        for m in messages
    )
    saw_thought_sig = any(
        isinstance(m, dict)
        and isinstance(m.get("tool_calls"), list)
        and any(
            isinstance(tc, dict) and ("extra_content" in tc or "thought_signature" in tc)
            for tc in m["tool_calls"]
        )
        for m in messages
    )
    saw_reasoning = "reasoning_effort" in payload
    saw_tomato_prompt = "tomato_prompt" in payload
    all_texts = _collect_message_texts(messages)
    saw_unredacted_pii = any(rx.search(text) for text in all_texts for rx in _INSPECT_PII_RES)
    saw_placeholder = any("[REDACTED_" in text for text in all_texts)
    return {
        "X-Mock-Saw-Fields": ",".join(sorted(payload.keys())),
        "X-Mock-Saw-Message-Name": "true" if saw_name else "false",
        "X-Mock-Saw-Extra-Content": "true" if saw_extra else "false",
        "X-Mock-Saw-Thought-Signature": "true" if saw_thought_sig else "false",
        "X-Mock-Saw-Reasoning-Effort": "true" if saw_reasoning else "false",
        "X-Mock-Saw-Tomato-Prompt": "true" if saw_tomato_prompt else "false",
        "X-Mock-Saw-Unredacted-PII": "true" if saw_unredacted_pii else "false",
        "X-Mock-Saw-Placeholder": "true" if saw_placeholder else "false",
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "mock-provider", "provider": PROVIDER_NAME}


@app.get("/debug/stats")
async def debug_stats() -> dict[str, int]:
    return dict(_STATS)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    _STATS["requests_total"] += 1
    auth_header = request.headers.get("authorization", "")
    if "tmt_" in auth_header:
        _STATS["saw_tomato_key_count"] += 1

    fail_action = _parse_fail_action(request)
    if fail_action is not None:
        logger.info("chat.completions fault_injected provider=%s action=%s", PROVIDER_NAME, fail_action)
        if fail_action == "timeout":
            await asyncio.sleep(5.0)
        elif fail_action.startswith("429"):
            retry_after = "2"
            if ":" in fail_action:
                retry_after = fail_action.split(":", 1)[1].strip() or "2"
            return JSONResponse(
                status_code=429,
                content={"error": {"message": "Mock rate limit", "type": "rate_limit_error"}},
                headers={"Retry-After": retry_after},
            )
        elif fail_action in ("400", "401", "403", "404", "422", "500", "502", "503", "504"):
            code = int(fail_action)
            return JSONResponse(
                status_code=code,
                content={"error": {"message": f"Mock HTTP {code}", "type": "mock_error"}},
            )
        elif fail_action == "drop-before-first":
            async def _empty_stream():
                if False:
                    yield ""
            return StreamingResponse(_empty_stream(), media_type="text/event-stream")
        elif fail_action == "drop-mid-stream":
            async def _mid_drop_stream():
                completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
                created = int(time.time())
                yield _sse_line(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_NAME,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "partial"},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                await asyncio.sleep(0.05)
                raise RuntimeError("mock mid-stream drop")
            return StreamingResponse(_mid_drop_stream(), media_type="text/event-stream")

    payload = await request.json()
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    echo_text = _extract_last_user_message(messages)
    # Deterministic Step 5 JSON-schema repair helpers (scan all user messages since repair appends a new user turn)
    has_repair_marker = any(
        isinstance(m, dict) and "[TOMATO_SCHEMA_REPAIR]" in str(m.get("content", ""))
        for m in messages
    )
    user_contents = [
        str(m.get("content", ""))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    marker_bad_always = any("[mock_json_always_bad]" in c for c in user_contents)
    marker_bad_then_good = next(
        (c for c in user_contents if "[mock_json_bad_then_good:" in c and c.endswith("]")),
        None,
    )
    marker_literal = next(
        (c for c in user_contents if "[mock_json_literal:" in c and c.endswith("]")),
        None,
    )
    if marker_bad_always:
        echo_text = '{"wrong_field": 123}'
    elif marker_bad_then_good is not None:
        raw_after = marker_bad_then_good.split("[mock_json_bad_then_good:", 1)[1][:-1]
        echo_text = raw_after if has_repair_marker else "not-valid-json{"
    elif marker_literal is not None:
        echo_text = marker_literal.split("[mock_json_literal:", 1)[1][:-1]
    elif "[mock_echo_system]" in echo_text:
        sys_parts = [
            str(m.get("content", ""))
            for m in messages
            if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str)
        ]
        echo_text = f"SYSTEM={' | '.join(sys_parts)} || USER={echo_text}"
    elif "[mock_matrix_classify:" in echo_text and echo_text.endswith("]"):
        case_key = echo_text.split("[mock_matrix_classify:", 1)[1][:-1].strip()
        sys_text = " ".join(
            str(m.get("content", ""))
            for m in messages
            if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str)
        )
        truth = {
            "refund_damaged": {"decision": "approve", "tier": "priority"},
            "refund_late": {"decision": "partial_credit", "tier": "standard"},
            "refund_missing": {"decision": "approve", "tier": "urgent"},
            "refund_abuse": {"decision": "deny", "tier": "review"},
        }
        wrong = {"decision": "deny", "tier": "unknown"}
        is_v2 = "PROMPT_V2" in sys_text
        if is_v2 and PROVIDER_NAME == "mock-a":
            chosen = truth.get(case_key, wrong)
        elif is_v2:
            chosen = wrong if case_key == "refund_abuse" else truth.get(case_key, wrong)
        else:
            chosen = truth.get(case_key, wrong) if case_key in ("refund_damaged", "refund_late") else wrong
        echo_text = json.dumps(chosen, sort_keys=True)
    is_stream = bool(payload.get("stream", False))
    include_usage = (
        isinstance(payload.get("stream_options"), dict)
        and payload["stream_options"].get("include_usage") is True
    )
    delay_ms = _parse_delay_ms(request)
    thinking_tokens = _parse_thinking_tokens(request)
    quirk = request.headers.get("x-mock-quirk", "").strip().lower()
    if quirk == "emit-secret":
        # Synthetic upstream-emitted secret so output guardrail tests don't rely on echoing raw user PII.
        echo_text = "upstream leak " + "tmt_" + "EvalOutRedact88" + " and evalout@example.com"
    tool_name = _pick_tool_name(payload, request, echo_text)
    agent_tool_args: dict[str, Any] | None = None
    if isinstance(payload.get("tools"), list) and payload["tools"]:
        ag_tool, ag_args, ag_final = _scripted_refund_agent_step(messages)
        if ag_tool is not None:
            tool_name = ag_tool
            agent_tool_args = ag_args
        elif ag_final is not None:
            tool_name = None
            echo_text = ag_final
    inspect_hdrs = _inspect_headers(payload, request)

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    usage = _deterministic_usage(echo_text, tool_name or echo_text)
    if thinking_tokens > 0:
        # Mirror Gemini's OpenAI-compat behavior: thinking tokens are excluded from
        # completion_tokens while included in total_tokens.
        usage["total_tokens"] += thinking_tokens

    # Never log message contents or auth headers.
    logger.info(
        "chat.completions provider=%s model=%s stream=%s tool=%s",
        PROVIDER_NAME,
        MODEL_NAME,
        is_stream,
        tool_name is not None,
    )

    if not is_stream:
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)
        if tool_name is not None:
            args_json = json.dumps(agent_tool_args if agent_tool_args is not None else {"echo": echo_text, "provider": PROVIDER_NAME})
            content_body = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_NAME,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{uuid.uuid4().hex[:16]}",
                                    "type": "function",
                                    "function": {"name": tool_name, "arguments": args_json},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": usage,
            }
        else:
            content_body = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_NAME,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": echo_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            }
        return JSONResponse(content=content_body, headers=inspect_hdrs)

    async def event_stream():
        completed = False
        try:
            async def _maybe_delay():
                if delay_ms > 0:
                    await asyncio.sleep(delay_ms / 1000.0)
                if await request.is_disconnected():
                    raise asyncio.CancelledError()

            def _maybe_add_usage(chunk_obj: dict[str, Any]) -> dict[str, Any]:
                if quirk == "per-chunk-usage":
                    chunk_obj["usage"] = usage
                return chunk_obj

            # Chunk 1: assistant role announcement
            yield _sse_line(
                _maybe_add_usage(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_NAME,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            )

            if tool_name is not None:
                call_id = f"call_{uuid.uuid4().hex[:16]}"
                args_json = json.dumps({"echo": echo_text, "provider": PROVIDER_NAME})
                part1 = args_json[: len(args_json) // 2]
                part2 = args_json[len(args_json) // 2 :]

                tc_first: dict[str, Any] = {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": part1},
                }
                tc_second: dict[str, Any] = {
                    "function": {"arguments": part2},
                }
                if quirk != "gemini-tool-stop":
                    tc_first["index"] = 0
                    tc_second["index"] = 0

                await _maybe_delay()
                yield _sse_line(
                    _maybe_add_usage(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_NAME,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [tc_first]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                )
                await _maybe_delay()
                yield _sse_line(
                    _maybe_add_usage(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_NAME,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [tc_second]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                )
                terminal_reason = "stop" if quirk == "gemini-tool-stop" else "tool_calls"
            else:
                for piece in _split_into_chunks(echo_text, min_chunks=3):
                    await _maybe_delay()
                    yield _sse_line(
                        _maybe_add_usage(
                            {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": MODEL_NAME,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": piece},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    )
                terminal_reason = "stop"

            await _maybe_delay()
            yield _sse_line(
                _maybe_add_usage(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_NAME,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": terminal_reason,
                            }
                        ],
                    }
                )
            )

            if include_usage:
                yield _sse_line(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_NAME,
                        "choices": [],
                        "usage": usage,
                    }
                )

            yield "data: [DONE]\n\n"
            completed = True
        except (asyncio.CancelledError, GeneratorExit):
            raise
        finally:
            if not completed:
                _STATS["streams_aborted"] += 1

    stream_headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        **inspect_hdrs,
    }
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=stream_headers,
    )
