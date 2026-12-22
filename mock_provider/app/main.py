import json
import logging
import os
import time
import uuid
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("mock_provider")

PROVIDER_NAME = os.getenv("PROVIDER_NAME", "mock")

app = FastAPI(title=f"Tomato Mock Provider ({PROVIDER_NAME})")


class ChatMessage(BaseModel):
    role: str
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model: str = "mock"
    messages: list[ChatMessage] = []
    stream: bool = False


def extract_last_user_message(messages: list[ChatMessage]) -> str:
    """Return the text of the last user message without logging its contents."""
    for msg in reversed(messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                return msg.content
            if isinstance(msg.content, list):
                parts = [
                    str(part.get("text", ""))
                    for part in msg.content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                return "".join(parts)
            return str(msg.content)
    return ""


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "mock-provider", "provider": PROVIDER_NAME}


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest):
    echo_text = extract_last_user_message(body.messages)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model = body.model

    # Never log message contents.
    logger.info("chat.completions provider=%s model=%s stream=%s", PROVIDER_NAME, model, body.stream)

    if not body.stream:
        return JSONResponse(
            content={
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": echo_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
        )

    async def event_stream():
        # Chunk 1: assistant role announcement
        yield _sse_line(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ],
            }
        )
        # Chunk 2: echoed content
        yield _sse_line(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": echo_text},
                        "finish_reason": None,
                    }
                ],
            }
        )
        # Chunk 3: stop reason
        yield _sse_line(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
            }
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
