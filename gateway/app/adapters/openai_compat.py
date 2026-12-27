import asyncio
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
from shared.pricing import extract_billable_tokens
from shared.providers import ProviderConfig

logger = logging.getLogger("gateway.adapter")


def _extract_include_usage(payload: dict[str, Any]) -> bool:
    stream_options = payload.get("stream_options")
    if isinstance(stream_options, dict):
        return stream_options.get("include_usage") is True
    return False


def _sanitize_usage(raw_usage: Any) -> dict[str, Any] | None:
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
    tokens = extract_billable_tokens(raw_usage)
    billable_out = tokens.billable_output_tokens
    sanitized: dict[str, Any] = {
        "prompt_tokens": tokens.prompt_tokens,
        "completion_tokens": billable_out,
        "total_tokens": tokens.prompt_tokens + billable_out,
    }
    if tokens.reasoning_tokens > 0:
        sanitized["completion_tokens_details"] = {"reasoning_tokens": tokens.reasoning_tokens}
    return sanitized


def normalize_completion_body(
    raw_body: dict[str, Any],
    resolved_model: str,
    *,
    completion_id: str | None = None,
) -> dict[str, Any]:
    """Return strict standard OpenAI chat.completion shape with our own ID."""
    out_id = completion_id or f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created_raw = raw_body.get("created")
    created = (
        created_raw
        if isinstance(created_raw, int) and not isinstance(created_raw, bool)
        else int(time.time())
    )

    norm_choices: list[dict[str, Any]] = []
    raw_choices = raw_body.get("choices")
    if isinstance(raw_choices, list):
        for idx, ch in enumerate(raw_choices):
            if not isinstance(ch, dict):
                continue
            ch_idx = ch.get("index")
            index = ch_idx if isinstance(ch_idx, int) and not isinstance(ch_idx, bool) else idx
            raw_msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
            msg: dict[str, Any] = {
                "role": str(raw_msg.get("role") or "assistant"),
                "content": raw_msg.get("content") if "content" in raw_msg else None,
            }
            if isinstance(raw_msg.get("tool_calls"), list):
                # Keep extra_content.google.thought_signature on tool_calls (required by Gemini follow-ups).
                msg["tool_calls"] = raw_msg["tool_calls"]
            if "refusal" in raw_msg and raw_msg["refusal"] is not None:
                msg["refusal"] = raw_msg["refusal"]
            norm_choices.append(
                {
                    "index": index,
                    "message": msg,
                    "finish_reason": ch.get("finish_reason"),
                }
            )

    normalized: dict[str, Any] = {
        "id": out_id,
        "object": "chat.completion",
        "created": created,
        "model": resolved_model,
        "choices": norm_choices,
    }
    clean_usage = _sanitize_usage(raw_body.get("usage"))
    if clean_usage is not None:
        normalized["usage"] = clean_usage
    return normalized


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

    def __init__(
        self,
        provider: ProviderConfig,
        timeout_seconds: float = 60.0,
        connect_timeout_seconds: float = 5.0,
        stream_read_timeout_seconds: float = 30.0,
    ) -> None:
        self.provider = provider
        self._default_timeout = timeout_seconds
        self._connect_timeout = connect_timeout_seconds
        self._stream_read_timeout = stream_read_timeout_seconds
        self._api_key: str | None = None

        if provider.api_key_env:
            key = os.getenv(provider.api_key_env, "").strip()
            if not key:
                raise RuntimeError(
                    f"Provider '{provider.name}' requires env var '{provider.api_key_env}', "
                    "but it is missing or blank."
                )
            self._api_key = key

        timeout = httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds)
        limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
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

        if self.provider.strip_tool_call_extra_content and isinstance(prepared.get("messages"), list):
            cleaned_messages = []
            for msg in prepared["messages"]:
                if isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list):
                    tcs_changed = False
                    new_tcs = []
                    for tc in msg["tool_calls"]:
                        if isinstance(tc, dict) and ("extra_content" in tc or "thought_signature" in tc):
                            tc_copy = dict(tc)
                            tc_copy.pop("extra_content", None)
                            tc_copy.pop("thought_signature", None)
                            new_tcs.append(tc_copy)
                            tcs_changed = True
                        else:
                            new_tcs.append(tc)
                    if tcs_changed:
                        msg_copy = dict(msg)
                        msg_copy["tool_calls"] = new_tcs
                        cleaned_messages.append(msg_copy)
                        continue
                cleaned_messages.append(msg)
            prepared["messages"] = cleaned_messages

        is_gemini_target = (
            "gemini" in self.provider.name.lower()
            or "generativelanguage.googleapis.com" in self.provider.url.lower()
        )
        if (
            self.provider.inject_missing_thought_signature
            and not self.provider.strip_tool_call_extra_content
            and is_gemini_target
            and isinstance(prepared.get("messages"), list)
        ):
            cleaned_messages = []
            for msg in prepared["messages"]:
                if isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list):
                    tcs_changed = False
                    new_tcs = []
                    for tc in msg["tool_calls"]:
                        if isinstance(tc, dict):
                            extra = tc.get("extra_content")
                            google_block = extra.get("google") if isinstance(extra, dict) else None
                            sig = google_block.get("thought_signature") if isinstance(google_block, dict) else None
                            if not isinstance(sig, str) or not sig.strip():
                                new_google = dict(google_block) if isinstance(google_block, dict) else {}
                                new_google["thought_signature"] = "skip_thought_signature_validator"
                                new_extra = dict(extra) if isinstance(extra, dict) else {}
                                new_extra["google"] = new_google
                                tc_copy = dict(tc)
                                tc_copy["extra_content"] = new_extra
                                new_tcs.append(tc_copy)
                                tcs_changed = True
                                continue
                        new_tcs.append(tc)
                    if tcs_changed:
                        msg_copy = dict(msg)
                        msg_copy["tool_calls"] = new_tcs
                        cleaned_messages.append(msg_copy)
                        continue
                cleaned_messages.append(msg)
            prepared["messages"] = cleaned_messages

        if "reasoning_effort" not in prepared:
            if "gemini-3.1-flash-lite" in resolved_model.lower():
                prepared["reasoning_effort"] = "none"
            elif self.provider.reasoning_effort_default:
                prepared["reasoning_effort"] = self.provider.reasoning_effort_default
            elif any(tok in resolved_model.lower() for tok in ("gpt-oss", "gemini-3")):
                prepared["reasoning_effort"] = "low"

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
        request_timeout_seconds: float | None = None,
    ) -> UpstreamResult:
        param_err = self._validate_provider_params(payload)
        if param_err is not None:
            return param_err

        upstream_payload = self.prepare_payload(payload, resolved_model)
        headers = self._build_headers(passthrough_headers)
        req_timeout = request_timeout_seconds or self._default_timeout
        timeout = httpx.Timeout(
            connect=min(self._connect_timeout, req_timeout),
            read=req_timeout,
            write=req_timeout,
            pool=min(self._connect_timeout, req_timeout),
        )
        try:
            resp = await self._client.post(
                "chat/completions",
                json=upstream_payload,
                headers=headers,
                timeout=timeout,
            )
        except httpx.TimeoutException:
            logger.warning("upstream request timeout provider=%s", self.provider.name)
            return UpstreamResult(
                status_code=504,
                error_type="server_error",
                error_code="upstream_timeout",
                error_message=f"Upstream provider '{self.provider.name}' timed out.",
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
                retry_after=resp.headers.get("retry-after"),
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

        body = normalize_completion_body(body, resolved_model)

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
        request_timeout_seconds: float | None = None,
        stream_read_timeout_seconds: float | None = None,
        usage_sink: dict[str, Any] | None = None,
    ) -> tuple[UpstreamResult | None, AsyncIterator[bytes] | None, Callable[[], Awaitable[None]] | None]:
        param_err = self._validate_provider_params(payload)
        if param_err is not None:
            return param_err, None, None

        # Remember whether the client asked for usage chunks, but ALWAYS request
        # include_usage from upstream so callers cannot bypass billing.
        client_include_usage = _extract_include_usage(payload)
        upstream_payload = self.prepare_payload(payload, resolved_model)
        if "stream_options" not in self.provider.strip_fields:
            raw_so = upstream_payload.get("stream_options")
            upstream_so = dict(raw_so) if isinstance(raw_so, dict) else {}
            upstream_so["include_usage"] = True
            upstream_payload["stream_options"] = upstream_so

        headers = self._build_headers(passthrough_headers)

        req_timeout = request_timeout_seconds or self._default_timeout
        read_timeout = stream_read_timeout_seconds or self._stream_read_timeout
        timeout = httpx.Timeout(
            connect=min(self._connect_timeout, req_timeout),
            read=read_timeout,
            write=req_timeout,
            pool=min(self._connect_timeout, req_timeout),
        )

        req = self._client.build_request(
            "POST",
            "chat/completions",
            json=upstream_payload,
            headers=headers,
            timeout=timeout,
        )
        try:
            resp = await asyncio.wait_for(
                self._client.send(req, stream=True),
                timeout=req_timeout,
            )
        except (httpx.TimeoutException, asyncio.TimeoutError):
            logger.warning("upstream stream timeout provider=%s", self.provider.name)
            return (
                UpstreamResult(
                    status_code=504,
                    error_type="server_error",
                    error_code="upstream_timeout",
                    error_message=f"Upstream provider '{self.provider.name}' timed out.",
                ),
                None,
                None,
            )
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
            retry_after = resp.headers.get("retry-after")
            await resp.aclose()
            err_type, err_code, err_msg = self.normalize_error(resp.status_code, self.provider.name)
            return (
                UpstreamResult(
                    status_code=resp.status_code,
                    error_type=err_type,
                    error_code=err_code,
                    error_message=err_msg,
                    retry_after=retry_after,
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
            latest_usage: dict[str, Any] | None = None
            stream_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            last_created = int(time.time())

            try:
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

                        if isinstance(chunk.get("created"), int) and not isinstance(chunk.get("created"), bool):
                            last_created = chunk["created"]

                        # Never accumulate/sum usage — keep only the latest normalized object.
                        chunk_usage = _sanitize_usage(chunk.pop("usage", None))
                        if chunk_usage is not None:
                            latest_usage = chunk_usage
                            if usage_sink is not None:
                                usage_sink["usage"] = chunk_usage

                        choices = chunk.get("choices")
                        if not isinstance(choices, list) or len(choices) == 0:
                            continue

                        norm_choices: list[dict[str, Any]] = []
                        for idx_c, choice in enumerate(choices):
                            if not isinstance(choice, dict):
                                continue
                            raw_delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                            # Drop non-standard reasoning/channel deltas.
                            clean_delta: dict[str, Any] = {}
                            for dk in ("role", "content", "tool_calls", "refusal"):
                                if dk in raw_delta:
                                    clean_delta[dk] = raw_delta[dk]

                            tool_calls = clean_delta.get("tool_calls")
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
                                finish_reason = "tool_calls"

                            # Skip empty chunks left after dropping reasoning/channel deltas.
                            if not clean_delta and finish_reason is None:
                                continue

                            c_idx = choice.get("index")
                            norm_choices.append(
                                {
                                    "index": c_idx if isinstance(c_idx, int) and not isinstance(c_idx, bool) else idx_c,
                                    "delta": clean_delta,
                                    "finish_reason": finish_reason,
                                }
                            )

                        if not norm_choices:
                            continue

                        yield _sse_bytes(
                            {
                                "id": stream_id,
                                "object": "chat.completion.chunk",
                                "created": last_created,
                                "model": resolved_model,
                                "choices": norm_choices,
                            }
                        )
                except (httpx.HTTPError, asyncio.TimeoutError):
                    logger.warning("upstream stream interrupted provider=%s", self.provider.name)
                    yield _sse_bytes(
                        {
                            "error": {
                                "message": "Upstream stream interrupted.",
                                "type": "server_error",
                                "param": None,
                                "code": "upstream_stream_interrupted",
                            }
                        }
                    )
                    return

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

                if client_include_usage and latest_usage is not None:
                    yield _sse_bytes(
                        {
                            "id": stream_id,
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
