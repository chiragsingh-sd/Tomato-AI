from collections.abc import AsyncIterator, Awaitable, Callable
import codecs
import json
import logging
import os
import time
import uuid
from typing import Any

import httpx

from app.adapters.base import ProviderAdapter, UpstreamResult
from shared.providers import ProviderConfig

logger = logging.getLogger("gateway.adapter")


def _extract_include_usage(payload: dict[str, Any]) -> bool:
    stream_options = payload.get("stream_options")
    if isinstance(stream_options, dict):
        return stream_options.get("include_usage") is True
    return False


def _sanitize_usage(raw_usage: Any) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    prompt_tokens = raw_usage.get("prompt_tokens")
    completion_tokens = raw_usage.get("completion_tokens")
    total_tokens = raw_usage.get("total_tokens")
    if not all(
        isinstance(v, int) and not isinstance(v, bool)
        for v in (prompt_tokens, completion_tokens, total_tokens)
    ):
        return None
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _sse_bytes(obj: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode("utf-8")


async def _iter_sse_data_lines(byte_stream: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """Line-buffer partial UTF-8 SSE chunks and yield each 'data:' payload string."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    async for chunk in byte_stream:
        buffer += decoder.decode(chunk, final=False)
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.rstrip("\r")
            if line.startswith("data:"):
                yield line[5:].removeprefix(" ")
    buffer += decoder.decode(b"", final=True)
    if buffer:
        line = buffer.rstrip("\r")
        if line.startswith("data:"):
            yield line[5:].removeprefix(" ")


class OpenAICompatibleAdapter(ProviderAdapter):
    """Adapter for OpenAI-compatible chat completions endpoints."""

    def __init__(self, provider: ProviderConfig, timeout_seconds: float = 60.0) -> None:
        self.provider = provider
        self._api_key: str | None = None

        if provider.api_key_env:
            key = os.getenv(provider.api_key_env, "").strip()
            if not key:
                raise RuntimeError(
                    f"Provider '{provider.name}' requires env var '{provider.api_key_env}', "
                    "but it is missing or blank."
                )
            self._api_key = key

        timeout = httpx.Timeout(timeout_seconds, connect=10.0)
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
        # Trailing slash + relative "chat/completions" preserves base paths such as
        # Groq (/openai/v1/), Gemini (/v1beta/openai/), and mocks (/v1/).
        base_url = f"{provider.url.rstrip('/')}/"
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            limits=limits,
        )

    def _validate_provider_params(self, payload: dict[str, Any]) -> UpstreamResult | None:
        if self.provider.reject_n_not_one and "n" in payload and payload["n"] is not None:
            n_val = payload["n"]
            if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val != 1:
                return UpstreamResult(
                    status_code=400,
                    error_type="invalid_request_error",
                    error_code="unsupported_parameter",
                    error_message=f"Provider '{self.provider.name}' only supports n=1.",
                    error_param="n",
                )
        return None

    def _build_headers(self, passthrough_headers: dict[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if passthrough_headers:
            headers.update(passthrough_headers)
        # Never forward the caller's Tomato API key; only attach provider's own key.
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def prepare_payload(self, payload: dict[str, Any], resolved_model: str) -> dict[str, Any]:
        """Build upstream JSON body preserving unknown/extra fields (e.g. extra_content)."""
        prepared = dict(payload)
        prepared["model"] = resolved_model

        for field_name in self.provider.strip_fields:
            prepared.pop(field_name, None)

        if self.provider.strip_message_name and isinstance(prepared.get("messages"), list):
            cleaned_messages = []
            for msg in prepared["messages"]:
                if isinstance(msg, dict) and "name" in msg:
                    msg_copy = dict(msg)
                    msg_copy.pop("name", None)
                    cleaned_messages.append(msg_copy)
                else:
                    cleaned_messages.append(msg)
            prepared["messages"] = cleaned_messages

        if self.provider.reasoning_effort_default and "reasoning_effort" not in prepared:
            prepared["reasoning_effort"] = self.provider.reasoning_effort_default

        return prepared

    def normalize_error(self, status_code: int, provider_name: str) -> tuple[str, str, str]:
        if status_code == 429:
            return (
                "rate_limit_error",
                "rate_limit_exceeded",
                f"Upstream provider '{provider_name}' rate limit exceeded.",
            )
        if 400 <= status_code < 500:
            return (
                "invalid_request_error",
                "upstream_error",
                f"Upstream provider '{provider_name}' returned status {status_code}.",
            )
        return (
            "server_error",
            "upstream_error",
            f"Upstream provider '{provider_name}' returned status {status_code}.",
        )

    async def chat_completion(
        self,
        payload: dict[str, Any],
        resolved_model: str,
        passthrough_headers: dict[str, str] | None = None,
    ) -> UpstreamResult:
        param_err = self._validate_provider_params(payload)
        if param_err is not None:
            return param_err

        upstream_payload = self.prepare_payload(payload, resolved_model)
        headers = self._build_headers(passthrough_headers)
        try:
            resp = await self._client.post(
                "chat/completions",
                json=upstream_payload,
                headers=headers,
            )
        except httpx.HTTPError:
            logger.warning("upstream request failed provider=%s", self.provider.name)
            return UpstreamResult(
                status_code=502,
                error_type="server_error",
                error_code="upstream_error",
                error_message=f"Upstream provider '{self.provider.name}' is unavailable.",
            )

        if resp.status_code >= 400:
            err_type, err_code, err_msg = self.normalize_error(resp.status_code, self.provider.name)
            return UpstreamResult(
                status_code=resp.status_code,
                error_type=err_type,
                error_code=err_code,
                error_message=err_msg,
            )

        try:
            body = resp.json()
        except ValueError:
            logger.warning("upstream returned invalid json provider=%s", self.provider.name)
            return UpstreamResult(
                status_code=502,
                error_type="server_error",
                error_code="upstream_error",
                error_message=f"Upstream provider '{self.provider.name}' returned invalid JSON.",
            )

        if not isinstance(body, dict):
            logger.warning("upstream returned non-object json provider=%s", self.provider.name)
            return UpstreamResult(
                status_code=502,
                error_type="server_error",
                error_code="upstream_error",
                error_message=f"Upstream provider '{self.provider.name}' returned invalid JSON object.",
            )

        body["model"] = resolved_model

        inspect_headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower().startswith("x-mock-")
        }
        return UpstreamResult(status_code=resp.status_code, headers=inspect_headers, body=body)

    async def open_stream(
        self,
        payload: dict[str, Any],
        resolved_model: str,
        passthrough_headers: dict[str, str] | None = None,
    ) -> tuple[UpstreamResult | None, AsyncIterator[bytes] | None, Callable[[], Awaitable[None]] | None]:
        param_err = self._validate_provider_params(payload)
        if param_err is not None:
            return param_err, None, None

        upstream_payload = self.prepare_payload(payload, resolved_model)
        headers = self._build_headers(passthrough_headers)
        include_usage = _extract_include_usage(payload)

        req = self._client.build_request(
            "POST",
            "chat/completions",
            json=upstream_payload,
            headers=headers,
        )
        try:
            resp = await self._client.send(req, stream=True)
        except httpx.HTTPError:
            logger.warning("upstream stream failed provider=%s", self.provider.name)
            return (
                UpstreamResult(
                    status_code=502,
                    error_type="server_error",
                    error_code="upstream_error",
                    error_message=f"Upstream provider '{self.provider.name}' is unavailable.",
                ),
                None,
                None,
            )

        if resp.status_code >= 400:
            await resp.aclose()
            err_type, err_code, err_msg = self.normalize_error(resp.status_code, self.provider.name)
            return (
                UpstreamResult(
                    status_code=resp.status_code,
                    error_type=err_type,
                    error_code=err_code,
                    error_message=err_msg,
                ),
                None,
                None,
            )

        closed = False

        async def close_upstream() -> None:
            nonlocal closed
            if not closed:
                closed = True
                await resp.aclose()

        async def normalized_sse() -> AsyncIterator[bytes]:
            saw_tool_call = False
            saw_done = False
            saw_finish_reason = False
            latest_usage: dict[str, int] | None = None
            last_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            last_created = int(time.time())

            try:
                async for data_str in _iter_sse_data_lines(resp.aiter_bytes()):
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = json.loads(data_str)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue

                    # Track metadata for a possible final usage chunk.
                    if isinstance(chunk.get("id"), str):
                        last_id = chunk["id"]
                    if isinstance(chunk.get("created"), int) and not isinstance(chunk.get("created"), bool):
                        last_created = chunk["created"]

                    # Always report the actual upstream model served.
                    chunk["model"] = resolved_model

                    # Never accumulate/sum usage — keep only the latest non-null object.
                    chunk_usage = _sanitize_usage(chunk.pop("usage", None))
                    if chunk_usage is not None:
                        latest_usage = chunk_usage

                    choices = chunk.get("choices")
                    if not isinstance(choices, list):
                        continue

                    # Skip pure-usage chunks from upstream; we emit at most one at the end.
                    if len(choices) == 0:
                        continue

                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta")
                        if isinstance(delta, dict):
                            tool_calls = delta.get("tool_calls")
                            if isinstance(tool_calls, list) and tool_calls:
                                saw_tool_call = True
                                for idx, tc in enumerate(tool_calls):
                                    if isinstance(tc, dict):
                                        tc_idx = tc.get("index")
                                        if not isinstance(tc_idx, int) or isinstance(tc_idx, bool):
                                            tc["index"] = idx

                        finish_reason = choice.get("finish_reason")
                        if finish_reason is not None:
                            saw_finish_reason = True
                        # Gemini quirk: terminal chunk may say "stop" even after tool_calls.
                        if saw_tool_call and finish_reason == "stop":
                            choice["finish_reason"] = "tool_calls"

                    yield _sse_bytes(chunk)

                if not saw_done and not saw_finish_reason:
                    logger.warning("upstream stream truncated provider=%s", self.provider.name)
                    yield _sse_bytes(
                        {
                            "error": {
                                "message": "Upstream stream ended unexpectedly.",
                                "type": "server_error",
                                "param": None,
                                "code": "upstream_stream_truncated",
                            }
                        }
                    )
                    return

                if include_usage and latest_usage is not None:
                    yield _sse_bytes(
                        {
                            "id": last_id,
                            "object": "chat.completion.chunk",
                            "created": last_created,
                            "model": resolved_model,
                            "choices": [],
                            "usage": latest_usage,
                        }
                    )
                yield b"data: [DONE]\n\n"
            finally:
                await close_upstream()

        return None, normalized_sse(), close_upstream

    async def close(self) -> None:
        await self._client.aclose()
