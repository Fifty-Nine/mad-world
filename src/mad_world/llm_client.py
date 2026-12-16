"""Provider-neutral LLM client transport layer.

Replaces direct use of the ``ollama`` package with an OpenAI-compatible
transport. Keeping the surface minimal (an opaque ``schema`` argument, no
structured-output mechanics) leaves the planned tool-calling migration a
localized change.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    cast,
    override,
    runtime_checkable,
)

import openai
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai import AsyncStream
    from openai.types.chat import (
        ChatCompletion,
        ChatCompletionChunk,
        ChatCompletionMessageParam,
    )

    from mad_world.config import LLMParams


class Completion(BaseModel):
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None


class LLMClientError(Exception):
    """Transport-level failure that prevented returning a completion."""


@runtime_checkable
class LLMClient(Protocol):
    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        schema: str | None,
        params: LLMParams,
    ) -> Completion: ...

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        params: LLMParams,
    ) -> AsyncIterator[str]:
        """Yield text deltas.

        Declared as a non-``async`` callable returning
        ``AsyncIterator[str]``: async-generator implementations return
        their iterator directly (no coroutine wrapper), so this matches
        the ``async for`` call pattern regardless of implementation
        style. The ``async def`` spelling prescribed by the issue does
        not typecheck for async-generator implementations.
        """
        ...


def llm_params_to_request_kwargs(params: LLMParams) -> dict[str, Any]:
    """Translate ``LLMParams`` fields to OpenAI request kwargs.

    ``context_size`` is never sent; the Ollama-only fields
    (``repeat_penalty``, ``repeat_last_n``) have no OpenAI equivalent and
    are ignored.
    """
    return {
        "temperature": params.temperature,
        "max_completion_tokens": params.token_limit,
    }


_CAUGHT_OPENAI_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.AuthenticationError,
    openai.APIStatusError,
)


class OpenAIClient(LLMClient):
    """``LLMClient`` implementation over the ``openai`` SDK.

    ``api_key`` and ``base_url`` defer to the SDK's own environment
    resolution (``OPENAI_API_KEY``, ``OPENAI_BASE_URL``) when ``None``.

    The SDK's default retry behaviour applies (``max_retries=2`` for
    connection errors, 408/409, and 429/5xx); this class does not retry
    transport failures itself and raises ``LLMClientError`` instead,
    preserving the original ``openai`` exception as ``__cause__``.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._model = model
        self._async_openai = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url
        )

    @override
    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        schema: str | None = None,
        params: LLMParams,
    ) -> Completion:
        """Return a single completion.

        ``schema`` is opaque and deliberately unused: structured output
        remains prompt-embedded until the tool-calling migration.
        """
        try:
            response: ChatCompletion = (
                await self._async_openai.chat.completions.create(
                    model=self._model,
                    messages=cast(
                        "list[ChatCompletionMessageParam]",
                        messages,
                    ),
                    **llm_params_to_request_kwargs(params),
                )
            )
        except _CAUGHT_OPENAI_ERRORS as e:
            detail = f"LLM completion request failed: {e}"
            raise LLMClientError(detail) from e

        choice = response.choices[0]
        usage = response.usage
        return Completion(
            content=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )

    @override
    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        params: LLMParams,
    ) -> AsyncIterator[str]:
        try:
            response_stream: AsyncStream[
                ChatCompletionChunk
            ] = await self._async_openai.chat.completions.create(
                model=self._model,
                messages=cast(
                    "list[ChatCompletionMessageParam]",
                    messages,
                ),
                stream=True,
                **llm_params_to_request_kwargs(params),
            )
            async for delta in _text_deltas(response_stream):
                yield delta
        except _CAUGHT_OPENAI_ERRORS as e:
            detail = f"LLM stream request failed: {e}"
            raise LLMClientError(detail) from e


async def _text_deltas(
    response_stream: AsyncStream[ChatCompletionChunk],
) -> AsyncIterator[str]:
    """Yield non-empty text deltas from a streaming response."""
    async for chunk in response_stream:
        if chunk.choices and (content := chunk.choices[0].delta.content):
            yield content
