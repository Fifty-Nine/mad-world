"""Provider-neutral LLM transport layer and OpenAI-compatible client."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import openai
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mad_world.config import LLMParams

_TRANSPORT_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.AuthenticationError,
    openai.APIStatusError,
)


@dataclass(frozen=True)
class TextDelta:
    """A delta of answer text in a streamed completion."""

    text: str


@dataclass(frozen=True)
class ReasoningDelta:
    """A delta of chain-of-thought reasoning in a streamed completion."""

    text: str


class LLMClientError(Exception):
    """Raised when the LLM transport fails to return a completion."""


class Completion(BaseModel):
    """Normalized result of a non-streaming LLM completion."""

    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None


class LLMClient(Protocol):
    """Provider-neutral asynchronous LLM transport protocol."""

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        schema: str | None = None,
        params: LLMParams,
    ) -> Completion: ...

    def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        params: LLMParams,
    ) -> AsyncIterator[TextDelta | ReasoningDelta]: ...


def params_to_openai_kwargs(params: LLMParams) -> dict[str, Any]:
    """Translate applicable ``LLMParams`` fields to OpenAI request kwargs."""
    return {
        "temperature": params.temperature,
        "top_p": params.top_p,
        "max_completion_tokens": params.max_tokens,
    }


async def _iter_stream_deltas(
    response_stream: Any,
) -> AsyncIterator[TextDelta | ReasoningDelta]:
    async for chunk in response_stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if content := delta.content:
            yield TextDelta(text=content)
        # Reasoning-enabled gateways emit chain-of-thought on non-standard
        # delta fields: ``reasoning_content`` (DeepSeek/vLLM) or
        # ``reasoning`` (OpenRouter).
        if reasoning := getattr(delta, "reasoning_content", None) or getattr(
            delta, "reasoning", None
        ):
            yield ReasoningDelta(text=reasoning)


class OpenAIClient:
    """``LLMClient`` implementation backed by ``openai.AsyncOpenAI``.

    Preserves the ``openai`` SDK's built-in retry behavior (``max_retries``,
    default 2, applied to connection errors, 408/409, and 429/5xx).
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._session_id = str(uuid.uuid4())
        self._client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            default_headers={"X-Session-Id": self._session_id},
        )

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        schema: str | None = None,
        params: LLMParams,
    ) -> Completion:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            **params_to_openai_kwargs(params),
        }
        if schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": json.loads(schema),
                },
            }

        try:
            response = await self._client.chat.completions.create(**kwargs)
        except _TRANSPORT_ERRORS as e:
            msg = f"LLM completion request failed for model {model!r}"
            raise LLMClientError(msg) from e

        if not response.choices:
            msg = f"LLM completion returned no choices for model {model!r}"
            raise LLMClientError(msg)

        choice = response.choices[0]
        usage = response.usage
        return Completion(
            content=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage is not None else 0,
            completion_tokens=(
                usage.completion_tokens if usage is not None else 0
            ),
            finish_reason=choice.finish_reason,
        )

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        params: LLMParams,
    ) -> AsyncIterator[TextDelta | ReasoningDelta]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            **params_to_openai_kwargs(params),
        }
        try:
            response_stream = await self._client.chat.completions.create(
                **kwargs
            )
            async for delta in _iter_stream_deltas(response_stream):
                yield delta
        except _TRANSPORT_ERRORS as e:
            msg = f"LLM stream request failed for model {model!r}"
            raise LLMClientError(msg) from e
