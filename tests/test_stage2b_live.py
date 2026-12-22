"""Quota-safe live smoke tests for Groq and Gemini via Caddy.

Skipped unless RUN_LIVE_LLM_TESTS=1.
Total live LLM calls: 6 tiny requests (3 Groq + 3 Gemini), max_tokens=128, max_retries=0.
Never prints API keys or prompt text.
"""

import json
import os
import time

import httpx
import pytest
from openai import APIStatusError, OpenAI

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "1",
    reason="Live LLM tests skipped unless RUN_LIVE_LLM_TESTS=1 (requires GROQ_API_KEY and GEMINI_API_KEY in .env)",
)

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
GROQ_MODEL = "openai/gpt-oss-20b"
GEMINI_MODEL = "gemini-3.1-flash-lite"

ORDER_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up the status of an order by its order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }
]


def _create_team_key() -> str:
    resp = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    assert resp.status_code == 201, f"status={resp.status_code} body={resp.text}"
    return resp.json()["api_key"]


def _fail_with_sanitized_status(provider: str, exc: APIStatusError) -> None:
    try:
        body = exc.response.json()
    except ValueError:
        body = {"raw_status": exc.status_code}
    pytest.fail(f"{provider} returned HTTP {exc.status_code}: {json.dumps(body)}", pytrace=False)


def _assert_non_stream(provider: str, model: str) -> None:
    api_key = _create_team_key()
    t0 = time.monotonic()
    raw_resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Reply with one short word: ok"}],
        },
        timeout=30.0,
    )
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if raw_resp.status_code != 200:
        pytest.fail(
            f"{provider} non-stream returned HTTP {raw_resp.status_code}: {raw_resp.text}",
            pytrace=False,
        )
    body = raw_resp.json()
    assert raw_resp.headers.get("x-tomato-provider") == provider
    assert body["model"] == model
    text = (body["choices"][0]["message"].get("content") or "").strip()
    assert len(text) > 0
    usage = body.get("usage") or {}
    assert usage.get("total_tokens", 0) > 0
    print(
        f"[{provider} non-stream] model={body['model']} latency_ms={elapsed_ms} "
        f"prompt_tokens={usage.get('prompt_tokens')} completion_tokens={usage.get('completion_tokens')} "
        f"total_tokens={usage.get('total_tokens')}"
    )


def _assert_stream_usage(provider: str, model: str) -> None:
    api_key = _create_team_key()
    t0 = time.monotonic()
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "max_tokens": 256,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "Say hello in two words."}],
        },
        timeout=30.0,
    ) as resp:
        if resp.status_code != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            pytest.fail(
                f"{provider} stream returned HTTP {resp.status_code}: {err_body}",
                pytrace=False,
            )
        assert resp.headers.get("x-tomato-provider") == provider
        assert "text/event-stream" in resp.headers.get("content-type", "")
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    assert lines and lines[-1] == "data: [DONE]", f"{provider} stream missing [DONE]"

    text_parts: list[str] = []
    usage_events: list[dict] = []
    models_seen: set[str] = set()
    for line in lines[:-1]:
        ev = json.loads(line.removeprefix("data: "))
        if ev.get("model"):
            models_seen.add(ev["model"])
        if ev.get("usage") is not None:
            usage_events.append(ev["usage"])
        for ch in ev.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content"):
                text_parts.append(delta["content"])

    assert models_seen == {model}
    assert "".join(text_parts).strip()
    assert len(usage_events) == 1, f"{provider} expected 1 usage chunk, got {len(usage_events)}"
    usage = usage_events[0]
    assert usage["total_tokens"] > 0
    print(
        f"[{provider} stream] model={model} latency_ms={elapsed_ms} "
        f"prompt_tokens={usage.get('prompt_tokens')} completion_tokens={usage.get('completion_tokens')} "
        f"total_tokens={usage.get('total_tokens')} usage_chunks=1"
    )


def test_live_eval_providers():
    resp = httpx.get(f"{BASE_URL}/api/eval/providers", timeout=10.0)
    assert resp.status_code == 200, resp.text
    assert set(resp.json()["providers"]) == {"groq", "gemini"}


def test_live_groq_non_stream():
    _assert_non_stream("groq", GROQ_MODEL)


def test_live_groq_stream_usage():
    _assert_stream_usage("groq", GROQ_MODEL)


def test_live_groq_tool_call():
    api_key = _create_team_key()
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key, max_retries=0, timeout=30.0)
    t0 = time.monotonic()
    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=256,
            tools=ORDER_TOOL,
            tool_choice="auto",
            messages=[{"role": "user", "content": "Check the status of order TOM-1042."}],
        )
    except APIStatusError as exc:
        _fail_with_sanitized_status("groq", exc)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    assert resp.model == GROQ_MODEL
    assert resp.choices[0].finish_reason == "tool_calls"
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.function.name == "get_order_status"
    args = json.loads(tc.function.arguments)
    assert args.get("order_id") == "TOM-1042"
    usage = resp.usage
    print(
        f"[groq tool-call] model={resp.model} latency_ms={elapsed_ms} "
        f"prompt_tokens={usage.prompt_tokens if usage else None} "
        f"completion_tokens={usage.completion_tokens if usage else None} "
        f"total_tokens={usage.total_tokens if usage else None}"
    )


def test_live_gemini_non_stream():
    _assert_non_stream("gemini", GEMINI_MODEL)


def test_live_gemini_stream_usage():
    _assert_stream_usage("gemini", GEMINI_MODEL)


def test_live_gemini_tool_call_streaming():
    api_key = _create_team_key()
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key, max_retries=0, timeout=30.0)
    t0 = time.monotonic()
    try:
        stream = client.chat.completions.create(
            model=GEMINI_MODEL,
            max_tokens=256,
            tools=ORDER_TOOL,
            tool_choice="auto",
            stream=True,
            stream_options={"include_usage": True},
            messages=[{"role": "user", "content": "Check the status of order TOM-1042."}],
        )
        args_parts: list[str] = []
        indices_seen: set[int] = set()
        name_seen: str | None = None
        finish_reasons: list[str] = []
        usage_objs = []
        for chunk in stream:
            if chunk.usage is not None:
                usage_objs.append(chunk.usage)
            for ch in chunk.choices:
                if ch.delta.tool_calls:
                    for dtc in ch.delta.tool_calls:
                        indices_seen.add(dtc.index)
                        if dtc.function and dtc.function.name:
                            name_seen = dtc.function.name
                        if dtc.function and dtc.function.arguments:
                            args_parts.append(dtc.function.arguments)
                if ch.finish_reason:
                    finish_reasons.append(ch.finish_reason)
    except APIStatusError as exc:
        _fail_with_sanitized_status("gemini", exc)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    assert name_seen == "get_order_status"
    assert indices_seen == {0}
    assert finish_reasons and finish_reasons[-1] == "tool_calls"
    args = json.loads("".join(args_parts))
    assert args.get("order_id") == "TOM-1042"
    assert len(usage_objs) == 1
    usage = usage_objs[0]
    print(
        f"[gemini stream tool-call] model={GEMINI_MODEL} latency_ms={elapsed_ms} "
        f"prompt_tokens={usage.prompt_tokens if usage else None} "
        f"completion_tokens={usage.completion_tokens if usage else None} "
        f"total_tokens={usage.total_tokens if usage else None} "
        f"usage_chunks={len(usage_objs)}"
    )
