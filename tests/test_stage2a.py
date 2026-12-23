import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from openai import OpenAI

# Allow importing adapter/provider helpers directly for unit checks.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "gateway") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "gateway"))

from shared.providers import ProviderConfig, parse_providers  # noqa: E402
from shared.pricing import calculate_cost_usd, extract_billable_tokens  # noqa: E402
from app.adapters.openai_compat import OpenAICompatibleAdapter, _sanitize_usage  # noqa: E402

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
POSTGRES_USER = os.getenv("POSTGRES_USER", "tomato")
POSTGRES_DB = os.getenv("POSTGRES_DB", "tomato")

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def _create_team(payload: dict | None = None) -> str:
    if payload is None:
        resp = httpx.post(f"{BASE_URL}/api/eval/team", timeout=10.0)
    else:
        resp = httpx.post(f"{BASE_URL}/api/eval/team", json=payload, timeout=10.0)
    assert resp.status_code == 200, resp.text
    return resp.json()["api_key"]


def _get_mock_stats(service: str) -> dict[str, int]:
    port = 8001 if service == "mock-a" else 8002
    result = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "gateway",
            "python",
            "-c",
            f"import urllib.request; print(urllib.request.urlopen('http://{service}:{port}/debug/stats').read().decode())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.strip())


def test_migrations_idempotent_and_provider_models_table_exists():
    for _ in range(2):
        res = subprocess.run(
            ["docker", "compose", "exec", "-T", "control-plane", "python", "-m", "shared.migrate"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.returncode == 0

    rows = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            POSTGRES_USER,
            "-d",
            POSTGRES_DB,
            "-t",
            "-A",
            "-c",
            "SELECT filename FROM schema_migrations ORDER BY filename;",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    filenames = [line.strip() for line in rows.stdout.splitlines() if line.strip()]
    assert "001_init.sql" in filenames
    assert "002_provider_models.sql" in filenames


def test_stream_non_boolean_rejected_with_400():
    api_key = _create_team()
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "auto",
            "stream": "false",
            "messages": [{"role": "user", "content": "hi"}],
        },
        timeout=10.0,
    )
    assert resp.status_code == 400
    err = resp.json()
    assert err["error"]["type"] == "invalid_request_error"
    assert err["error"]["param"] == "stream"
    assert "x-tomato-trace-id" in resp.headers


def test_rpm_overflow_rejected_with_422_without_input_echo():
    resp = httpx.post(
        f"{BASE_URL}/api/eval/team",
        json={"rpm": 9_999_999_999},
        timeout=10.0,
    )
    assert resp.status_code == 422
    body = resp.json()
    assert "detail" in body
    assert all("input" not in err for err in body["detail"])


def test_model_auto_resolves_to_mock_a_model_with_tomato_headers():
    api_key = _create_team()
    raw_resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "stage2a check"}]},
        timeout=10.0,
    )
    assert raw_resp.status_code == 200
    assert raw_resp.json()["model"] == "mock-a-model"
    assert raw_resp.headers.get("x-tomato-trace-id")
    assert raw_resp.headers.get("x-tomato-provider") == "mock-a"
    assert raw_resp.headers.get("x-tomato-cache") == "MISS"
    assert raw_resp.headers.get("x-tomato-fallback") == "false"

    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key)
    sdk_resp = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "sdk model check"}],
    )
    assert sdk_resp.model == "mock-a-model"
    assert sdk_resp.usage is not None
    assert sdk_resp.usage.total_tokens > 0


def test_explicit_mock_b_model_routes_to_mock_b():
    api_key = _create_team()
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "mock-b-model", "messages": [{"role": "user", "content": "route to b"}]},
        timeout=10.0,
    )
    assert resp.status_code == 200
    assert resp.json()["model"] == "mock-b-model"
    assert resp.headers.get("x-tomato-provider") == "mock-b"
    assert resp.headers.get("x-tomato-fallback") == "false"


def test_streaming_include_usage_emits_single_usage_chunk():
    api_key = _create_team()
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key)

    stream = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "count tokens in streaming response"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    models_seen = set()
    usage_chunks = []
    text_parts = []
    for chunk in stream:
        models_seen.add(chunk.model)
        if chunk.usage is not None:
            usage_chunks.append(chunk.usage)
        if chunk.choices and chunk.choices[0].delta.content:
            text_parts.append(chunk.choices[0].delta.content)

    assert models_seen == {"mock-a-model"}
    assert "".join(text_parts) == "count tokens in streaming response"
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens > 0
    assert usage_chunks[0].completion_tokens > 0
    assert usage_chunks[0].total_tokens == (
        usage_chunks[0].prompt_tokens + usage_chunks[0].completion_tokens
    )


def test_tool_calls_non_streaming_and_streaming_sdk():
    api_key = _create_team()
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_key)

    # Non-streaming tool call
    resp = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "weather please [mock_tool:get_weather]"}],
        tools=SAMPLE_TOOLS,
    )
    assert resp.model == "mock-a-model"
    assert resp.choices[0].finish_reason == "tool_calls"
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.function.name == "get_weather"
    parsed_args = json.loads(tc.function.arguments)
    assert parsed_args["provider"] == "mock-a"

    # Streaming tool call with fragmented arguments
    stream = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "stream weather [mock_tool:get_weather]"}],
        tools=SAMPLE_TOOLS,
        stream=True,
    )
    args_parts = []
    name_seen = None
    indices_seen = set()
    finish_reasons = []
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.tool_calls:
            for dtc in choice.delta.tool_calls:
                indices_seen.add(dtc.index)
                if dtc.function and dtc.function.name:
                    name_seen = dtc.function.name
                if dtc.function and dtc.function.arguments:
                    args_parts.append(dtc.function.arguments)
        if choice.finish_reason:
            finish_reasons.append(choice.finish_reason)

    assert name_seen == "get_weather"
    assert indices_seen == {0}
    assert "tool_calls" in finish_reasons
    reassembled = json.loads("".join(args_parts))
    assert reassembled["provider"] == "mock-a"


def test_quirk_gemini_tool_stop_is_normalized():
    api_key = _create_team()
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Quirk": "gemini-tool-stop",
            "X-Mock-Force-Tool": "true",
        },
        json={
            "model": "auto",
            "stream": True,
            "tools": SAMPLE_TOOLS,
            "messages": [{"role": "user", "content": "trigger quirk"}],
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                data = line[6:]
                if data != "[DONE]":
                    events.append(json.loads(data))

    tc_indices = [
        tc["index"]
        for ev in events
        for ch in ev.get("choices", [])
        for tc in ch.get("delta", {}).get("tool_calls", [])
    ]
    assert tc_indices and all(i == 0 for i in tc_indices)
    finish_reasons = [
        ch.get("finish_reason")
        for ev in events
        for ch in ev.get("choices", [])
        if ch.get("finish_reason") is not None
    ]
    assert finish_reasons[-1] == "tool_calls"


def test_quirk_per_chunk_usage_emits_only_one_usage_chunk():
    api_key = _create_team()
    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Quirk": "per-chunk-usage",
        },
        json={
            "model": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "per chunk usage quirk test"}],
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                data = line[6:]
                if data != "[DONE]":
                    events.append(json.loads(data))

    usage_events = [ev for ev in events if ev.get("usage") is not None]
    assert len(usage_events) == 1
    assert usage_events[0]["choices"] == []
    assert usage_events[0]["usage"]["total_tokens"] > 0


def test_extra_content_preserved_and_no_tomato_key_leaks_upstream():
    api_key = _create_team()
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Inspect": "true",
        },
        json={
            "model": "auto",
            "messages": [
                {"role": "user", "content": "call tool"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                            "extra_content": {"google": {"thought_signature": "sig123"}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                {"role": "user", "content": "summarize"},
            ],
        },
        timeout=10.0,
    )
    assert resp.status_code == 200
    assert resp.headers.get("x-mock-saw-extra-content") == "true"

    stats_a = _get_mock_stats("mock-a")
    stats_b = _get_mock_stats("mock-b")
    assert stats_a["saw_tomato_key_count"] == 0
    assert stats_b["saw_tomato_key_count"] == 0


def test_incremental_streaming_through_caddy_not_buffered():
    api_key = _create_team()
    start = time.monotonic()
    first_content_time = None

    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Delay-Ms": "250",
        },
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "one two three four five six"}],
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta = (chunk.get("choices") or [{}])[0].get("delta", {})
            if delta.get("content") and first_content_time is None:
                first_content_time = time.monotonic()

    end = time.monotonic()
    assert first_content_time is not None
    # With 3+ content chunks + terminal chunk each delayed 250ms, total is ~1.0s
    # while first content chunk arrives around ~0.25s.
    assert (first_content_time - start) < (end - start) - 0.35


def test_client_disconnect_aborts_upstream_stream():
    api_key = _create_team()
    before = _get_mock_stats("mock-a")["streams_aborted"]

    with httpx.stream(
        "POST",
        f"{BASE_URL}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Mock-Delay-Ms": "400",
        },
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "abort me after first chunk please"}],
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                break
        # Exiting the context closes the client socket immediately.

    # Wait briefly for upstream cancellation to propagate.
    deadline = time.monotonic() + 3.0
    aborted_now = before
    while time.monotonic() < deadline:
        aborted_now = _get_mock_stats("mock-a")["streams_aborted"]
        if aborted_now > before:
            break
        time.sleep(0.1)

    assert aborted_now > before

    # Gateway remains healthy after client disconnect.
    health_resp = httpx.get(
        f"{BASE_URL}/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=5.0,
    )
    assert health_resp.status_code == 200


def test_adapter_payload_stripping_and_fail_fast_missing_key(monkeypatch):
    raw_cfg = json.dumps(
        [
            {
                "name": "groq-sim",
                "url": "http://127.0.0.1:9999",
                "default_model": "llama-sim",
                "reasoning_effort_default": "low",
                "strip_fields": ["logprobs", "logit_bias"],
                "strip_message_name": True,
            }
        ]
    )
    provider = parse_providers(raw_cfg)[0]
    adapter = OpenAICompatibleAdapter(provider)
    try:
        prepared = adapter.prepare_payload(
            {
                "model": "auto",
                "logprobs": True,
                "logit_bias": {"1": 1},
                "messages": [
                    {
                        "role": "user",
                        "name": "alice",
                        "content": "hi",
                        "extra_keep": "yes",
                    }
                ],
            },
            resolved_model="llama-sim",
        )
        assert prepared["model"] == "llama-sim"
        assert "logprobs" not in prepared
        assert "logit_bias" not in prepared
        assert prepared["reasoning_effort"] == "low"
        assert "name" not in prepared["messages"][0]
        assert prepared["messages"][0]["extra_keep"] == "yes"
    finally:
        import asyncio

        asyncio.run(adapter.close())

    # Fail-fast when api_key_env is configured and missing/blank.
    monkeypatch.delenv("MISSING_PROVIDER_KEY", raising=False)
    bad_provider = ProviderConfig(
        name="needs-key",
        url="http://127.0.0.1:9999",
        default_model="m1",
        api_key_env="MISSING_PROVIDER_KEY",
    )
    with pytest.raises(RuntimeError, match="MISSING_PROVIDER_KEY"):
        OpenAICompatibleAdapter(bad_provider)


def test_provider_config_validation_strict_bool_and_default_model():
    with pytest.raises(ValueError, match="strip_message_name"):
        parse_providers(
            json.dumps(
                [
                    {
                        "name": "bad-bool",
                        "url": "http://127.0.0.1:9999",
                        "strip_message_name": "false",
                    }
                ]
            )
        )

    p = parse_providers(
        json.dumps(
            [
                {
                    "name": "multi-model",
                    "url": "http://127.0.0.1:9999",
                    "models": ["m-primary", "m-secondary"],
                }
            ]
        )
    )[0]
    assert p.default_model == "m-primary"

    with pytest.raises(ValueError, match="default_model"):
        parse_providers(
            json.dumps(
                [
                    {
                        "name": "mismatch",
                        "url": "http://127.0.0.1:9999",
                        "default_model": "not-listed",
                        "models": ["m-a"],
                    }
                ]
            )
        )


def test_truncated_stream_emits_error_and_usage_rejects_bool():
    import asyncio
    import httpx as _httpx

    assert _sanitize_usage({"prompt_tokens": True, "completion_tokens": 2, "total_tokens": 3}) is None
    assert _sanitize_usage({"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}) == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }

    class _TruncatedStream(_httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"id":"c1","created":1,"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
            # Ends abruptly with no finish_reason and no [DONE]

    async def _run():
        provider = ProviderConfig(name="trunc", url="http://mock.local", default_model="trunc-model")
        adapter = OpenAICompatibleAdapter(provider)
        await adapter._client.aclose()
        adapter._client = _httpx.AsyncClient(
            base_url="http://mock.local",
            transport=_httpx.MockTransport(
                lambda _req: _httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_TruncatedStream(),
                )
            ),
        )
        try:
            err, sse_iter, close_cb = await adapter.open_stream(
                {"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                resolved_model="trunc-model",
            )
            assert err is None and sse_iter is not None and close_cb is not None
            chunks = [c async for c in sse_iter]
            await close_cb()
            return chunks
        finally:
            await adapter.close()

    chunks = asyncio.run(_run())
    decoded = [c.decode("utf-8") for c in chunks]
    assert not any("[DONE]" in d for d in decoded)
    last_payload = json.loads(decoded[-1].removeprefix("data: ").strip())
    assert last_payload["error"]["code"] == "upstream_stream_truncated"


def test_adapter_url_joining_and_reject_n_not_one():
    import asyncio
    import httpx as _httpx

    seen_urls: list[str] = []

    async def _check_url(raw_url: str, expected: str, reject_n: bool = False):
        seen_urls.clear()
        provider = ProviderConfig(
            name="p",
            url=raw_url,
            default_model="m1",
            reject_n_not_one=reject_n,
        )
        adapter = OpenAICompatibleAdapter(provider)
        assert str(adapter._client.base_url) == f"{raw_url.rstrip('/')}/"
        await adapter._client.aclose()
        adapter._client = _httpx.AsyncClient(
            base_url=f"{provider.url.rstrip('/')}/",
            transport=_httpx.MockTransport(
                lambda req: (
                    seen_urls.append(str(req.url)),
                    _httpx.Response(200, json={"id": "c1", "model": "m1", "choices": []}),
                )[1]
            ),
        )
        try:
            res = await adapter.chat_completion(
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                resolved_model="m1",
            )
            assert res.status_code == 200
            assert seen_urls == [expected]

            if reject_n:
                bad = await adapter.chat_completion(
                    {"model": "auto", "n": 2, "messages": [{"role": "user", "content": "hi"}]},
                    resolved_model="m1",
                )
                assert bad.status_code == 400
                assert bad.error_type == "invalid_request_error"
                assert bad.error_param == "n"
        finally:
            await adapter.close()

    asyncio.run(
        _check_url(
            "https://api.groq.com/openai/v1",
            "https://api.groq.com/openai/v1/chat/completions",
            reject_n=True,
        )
    )
    asyncio.run(
        _check_url(
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
    )
    asyncio.run(
        _check_url(
            "http://mock-a:8001/v1",
            "http://mock-a:8001/v1/chat/completions",
        )
    )


def test_pricing_bills_gemini_hidden_thinking_tokens_as_output():
    from decimal import Decimal

    # Observed Gemini OpenAI-compat tool-call usage (omits completion_tokens_details):
    # 178 - 69 - 25 = 84 hidden thinking tokens billed at output rate.
    gemini_tool_usage = {"prompt_tokens": 69, "completion_tokens": 25, "total_tokens": 178}
    tokens = extract_billable_tokens(gemini_tool_usage)
    assert tokens.prompt_tokens == 69
    assert tokens.visible_completion_tokens == 25
    assert tokens.reasoning_tokens == 84
    assert tokens.billable_output_tokens == 109
    assert tokens.total_tokens == 178

    # gemini-3.1-flash-lite: $0.25/1M input, $1.50/1M output
    cost = calculate_cost_usd(gemini_tool_usage, "0.25", "1.50")
    expected = (Decimal(69) * Decimal("0.25") + Decimal(109) * Decimal("1.50")) / Decimal("1000000")
    assert cost == expected
    # Must be strictly greater than billing only visible completion_tokens (25)
    naive_cost = (Decimal(69) * Decimal("0.25") + Decimal(25) * Decimal("1.50")) / Decimal("1000000")
    assert cost > naive_cost

    # Raw captured Gemini non-stream usage: prompt=8, completion=1, total=132 -> 123 thinking tokens
    gemini_raw = {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 132}
    raw_tokens = extract_billable_tokens(gemini_raw)
    assert raw_tokens.reasoning_tokens == 123
    assert raw_tokens.billable_output_tokens == 124

    # Groq (no hidden tokens): prompt=78, completion=20, total=98
    groq_tokens = extract_billable_tokens({"prompt_tokens": 78, "completion_tokens": 20, "total_tokens": 98})
    assert groq_tokens.reasoning_tokens == 0
    assert groq_tokens.billable_output_tokens == 20

    # Provider that nests reasoning_tokens inside completion_tokens: never double-count.
    openai_reasoning = {
        "prompt_tokens": 10,
        "completion_tokens": 100,
        "total_tokens": 110,
        "completion_tokens_details": {"reasoning_tokens": 80},
    }
    oai_tokens = extract_billable_tokens(openai_reasoning)
    assert oai_tokens.reasoning_tokens == 80
    assert oai_tokens.billable_output_tokens == 100
    assert oai_tokens.total_tokens == 110

    # _sanitize_usage preserves valid reasoning_tokens details and ignores bools
    assert _sanitize_usage(openai_reasoning) == {
        "prompt_tokens": 10,
        "completion_tokens": 100,
        "total_tokens": 110,
        "completion_tokens_details": {"reasoning_tokens": 80},
    }
    assert _sanitize_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 100,
            "total_tokens": 110,
            "completion_tokens_details": {"reasoning_tokens": True},
        }
    ) == {"prompt_tokens": 10, "completion_tokens": 100, "total_tokens": 110}


def test_non_dict_upstream_json_returns_502():
    import asyncio
    import httpx as _httpx

    async def _run():
        provider = ProviderConfig(name="arr", url="http://mock.local/v1", default_model="arr-m")
        adapter = OpenAICompatibleAdapter(provider)
        await adapter._client.aclose()
        adapter._client = _httpx.AsyncClient(
            base_url="http://mock.local/v1/",
            transport=_httpx.MockTransport(
                lambda _req: _httpx.Response(200, json=["not", "a", "dict"])
            ),
        )
        try:
            return await adapter.chat_completion(
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                resolved_model="arr-m",
            )
        finally:
            await adapter.close()

    res = asyncio.run(_run())
    assert res.status_code == 502
    assert res.error_type == "server_error"
    assert res.error_code == "upstream_error"


def test_allow_mock_headers_false_blocks_x_mock_headers():
    from app.routing import filter_passthrough_headers

    incoming = {
        "x-mock-fail-map": "mock-a=503",
        "x-mock-delay-ms": "200",
        "authorization": "Bearer tmt_secret",
    }
    assert filter_passthrough_headers(incoming, allow_mock_headers=False) == {}
    assert filter_passthrough_headers(incoming, allow_mock_headers=True) == {
        "x-mock-fail-map": "mock-a=503",
        "x-mock-delay-ms": "200",
    }
