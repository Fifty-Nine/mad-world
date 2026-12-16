"""Tests for the OpenAI-compatible LLM client transport layer."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx2
import openai
import pytest

from mad_world.config import LLMParams
from mad_world.llm_client import (
    Completion,
    LLMClient,
    LLMClientError,
    OpenAIClient,
    llm_params_to_request_kwargs,
)


def fake_openai_client(create_mock: AsyncMock) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
    )


def make_client(create_mock: AsyncMock) -> OpenAIClient:
    client = OpenAIClient(model="test-model", api_key="test-key")
    client._async_openai = cast("Any", fake_openai_client(create_mock))
    return client


def httpx_request() -> httpx2.Request:
    return httpx2.Request("POST", "https://gateway.example/v1/chat")


def test_params_to_request_kwargs() -> None:
    kwargs = llm_params_to_request_kwargs(
        LLMParams(temperature=0.2, token_limit=512)
    )
    assert kwargs == {
        "temperature": 0.2,
        "max_completion_tokens": 512,
    }
    assert "context_size" not in kwargs
    assert "repeat_penalty" not in kwargs
    assert "repeat_last_n" not in kwargs


def test_init_uses_env_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    client = OpenAIClient(model="m")
    assert client._model == "m"
    assert client._async_openai.api_key == "from-env"
    assert "api.openai.com" in str(client._async_openai.base_url)


def test_init_explicit_config_overrides_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    client = OpenAIClient(
        model="m", api_key="explicit", base_url="https://gateway.example/v1"
    )
    assert client._async_openai.api_key == "explicit"
    assert client._async_openai.base_url.host == "gateway.example"


def test_implements_llm_client_protocol() -> None:
    client = make_client(AsyncMock())
    assert isinstance(client, LLMClient)


@pytest.mark.asyncio
async def test_complete_returns_completion() -> None:
    create_mock = AsyncMock()
    create_mock.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="hello"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
    )
    client = make_client(create_mock)
    params = LLMParams(temperature=0.3, token_limit=128)

    completion = await client.complete(
        [{"role": "user", "content": "hi"}],
        schema='{"type": "object"}',
        params=params,
    )

    assert completion == Completion(
        content="hello",
        prompt_tokens=11,
        completion_tokens=7,
        finish_reason="stop",
    )
    create_mock.assert_awaited_once_with(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.3,
        max_completion_tokens=128,
    )


@pytest.mark.asyncio
async def test_complete_without_schema_and_usage() -> None:
    create_mock = AsyncMock()
    create_mock.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None),
                finish_reason=None,
            )
        ],
        usage=None,
    )
    client = make_client(create_mock)

    completion = await client.complete(
        [{"role": "user", "content": "hi"}],
        schema=None,
        params=LLMParams(),
    )

    assert completion == Completion(
        content="", prompt_tokens=0, completion_tokens=0, finish_reason=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=httpx_request()),
        openai.APITimeoutError(request=httpx_request()),
        openai.AuthenticationError(
            "bad key",
            response=httpx2.Response(401, request=httpx_request()),
            body=None,
        ),
        openai.APIStatusError(
            "rate limited",
            response=httpx2.Response(429, request=httpx_request()),
            body=None,
        ),
    ],
)
async def test_complete_wraps_transport_errors(error: Exception) -> None:
    create_mock = AsyncMock(side_effect=error)
    client = make_client(create_mock)

    with pytest.raises(
        LLMClientError, match="LLM completion request failed"
    ) as excinfo:
        await client.complete(
            [{"role": "user", "content": "hi"}],
            schema=None,
            params=LLMParams(),
        )

    assert excinfo.value.__cause__ is error


@pytest.mark.asyncio
async def test_stream_yields_text_deltas() -> None:
    def chunk(
        text: str | None = None, *, choices: bool = True
    ) -> SimpleNamespace:
        return SimpleNamespace(
            choices=(
                [SimpleNamespace(delta=SimpleNamespace(content=text))]
                if choices
                else []
            )
        )

    async def response_stream() -> Any:
        yield chunk("Hel")
        yield chunk("lo ")
        yield chunk(None)
        yield chunk(choices=False)
        yield chunk("")
        yield chunk("world")

    create_mock = AsyncMock(return_value=response_stream())
    client = make_client(create_mock)
    params = LLMParams(temperature=0.9, token_limit=64)

    deltas = [
        delta
        async for delta in client.stream(
            [{"role": "user", "content": "hi"}], params=params
        )
    ]

    assert deltas == ["Hel", "lo ", "world"]
    create_mock.assert_awaited_once_with(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        temperature=0.9,
        max_completion_tokens=64,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=httpx_request()),
        openai.APITimeoutError(request=httpx_request()),
        openai.AuthenticationError(
            "bad key",
            response=httpx2.Response(401, request=httpx_request()),
            body=None,
        ),
        openai.APIStatusError(
            "rate limited",
            response=httpx2.Response(429, request=httpx_request()),
            body=None,
        ),
    ],
)
async def test_stream_wraps_transport_errors(error: Exception) -> None:
    create_mock = AsyncMock(side_effect=error)
    client = make_client(create_mock)

    with pytest.raises(
        LLMClientError, match="LLM stream request failed"
    ) as excinfo:
        async for _ in client.stream(
            [{"role": "user", "content": "hi"}], params=LLMParams()
        ):
            pass

    assert excinfo.value.__cause__ is error
