"""LLM invocation wrapper.

Isolated from the FastAPI route so the "instrument the call" concern is
separate from the "shape the HTTP response" concern, and so this module can
be unit tested by mocking a single function.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import anthropic

from app.config import settings

_client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    stop_reason: str | None
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


async def call_llm(prompt: str) -> LLMResponse:
    """Invoke the configured Claude model with a single user turn.

    The Anthropic SDK's default client is synchronous; run it in a worker
    thread so a slow completion doesn't block the event loop for other
    concurrent requests.
    """
    response = await asyncio.to_thread(
        _client.messages.create,
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )

    text = "".join(block.text for block in response.content if block.type == "text")

    return LLMResponse(
        text=text,
        model=response.model,
        stop_reason=response.stop_reason,
        prompt_tokens=response.usage.input_tokens,
        completion_tokens=response.usage.output_tokens,
    )
