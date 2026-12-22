"""Abstract provider adapter interface.

Future native (non-OpenAI-compatible) providers — e.g. Anthropic Messages or
native Gemini GenerateContent — can implement ProviderAdapter directly and be
registered in gateway startup without changing request handling code.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class NormalizedUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    billable_output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class UpstreamResult:
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None
    error_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_param: str | None = None
    retry_after: str | None = None


class ProviderAdapter(ABC):
    """Contract every upstream LLM provider adapter implements."""

    @abstractmethod
    async def chat_completion(
        self,
        payload: dict[str, Any],
        resolved_model: str,
        passthrough_headers: dict[str, str] | None = None,
        request_timeout_seconds: float | None = None,
    ) -> UpstreamResult:
        """Execute a non-streaming chat completion request."""

    @abstractmethod
    async def open_stream(
        self,
        payload: dict[str, Any],
        resolved_model: str,
        passthrough_headers: dict[str, str] | None = None,
        request_timeout_seconds: float | None = None,
        stream_read_timeout_seconds: float | None = None,
        usage_sink: dict[str, Any] | None = None,
    ) -> tuple[UpstreamResult | None, AsyncIterator[bytes] | None, Callable[[], Awaitable[None]] | None]:
        """Open a streaming chat completion request.

        Returns (error_result, sse_byte_iter, close_coro).
        When error_result is not None, the stream was not opened and callers
        should return an OpenAI-shaped JSON error. Otherwise callers must
        ensure close_coro() is awaited on completion or disconnect.
        """

    @abstractmethod
    def normalize_error(self, status_code: int, provider_name: str) -> tuple[str, str, str]:
        """Map an upstream HTTP status to (error_type, error_code, message)."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying HTTP client resources."""
