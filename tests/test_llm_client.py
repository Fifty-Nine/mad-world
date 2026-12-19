"""Unit tests for the OpenAI-compatible LLM transport layer."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import openai
import pytest

from mad_world.config import LLMParams
from mad_world.llm_client import (
    Completion,
    LLMClient,
    LLMClientError,
    OpenAIClient,
    ReasoningDelta,
    TextDelta,
    params_to_openai_kwargs,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _make_request() -> httpx2.Request:
    return httpx2.Request("POST", "https://example.test/v1/chat/completions")


def _make_response(status_code: int) -> httpx2.Response:
    return httpx2.Response(status_code=status_code, request=_make_request())


def _transport_exceptions() -> list[Exception]:
    req = _make_request()
    return [
        openai.APIConnectionError(message="conn failed", request=req),
        openai.APITimeoutError(request=req),
        openai.AuthenticationError(
            message="bad key", response=_make_response(401), body=None
        ),
        openai.APIStatusError(
            message="status error", response=_make_response(500), body=None
        ),
        openai.RateLimitError(
            message="rate limited", response=_make_response(429), body=None
        ),
        openai.InternalServerError(
            message="server error", response=_make_response(502), body=None
        ),
    ]


def _make_client_with_mock() -> tuple[OpenAIClient, AsyncMock]:
    create_mock = AsyncMock()
    sdk_mock = MagicMock()
    sdk_mock.chat.completions.create = create_mock
    with patch(
        "mad_world.llm_client.openai.AsyncOpenAI", return_value=sdk_mock
    ):
        client = OpenAIClient(base_url="https://example.test/v1", api_key="k")
    return client, create_mock


def test_params_to_openai_kwargs() -> None:
    params = LLMParams(
        temperature=0.4,
        top_p=0.85,
        context_size=16384,
        max_tokens=2048,
    )
    assert params_to_openai_kwargs(params) == {
        "temperature": 0.4,
        "top_p": 0.85,
        "max_completion_tokens": 2048,
    }


def test_openai_client_init_defaults_and_explicit() -> None:
    with patch("mad_world.llm_client.openai.AsyncOpenAI") as mock_cls:
        client: LLMClient = OpenAIClient()
        assert isinstance(client, OpenAIClient)
        mock_cls.assert_called_once()
        assert mock_cls.call_args.kwargs["base_url"] is None
        assert mock_cls.call_args.kwargs["api_key"] is None
        session_id = mock_cls.call_args.kwargs["default_headers"][
            "X-Session-Id"
        ]
        assert uuid.UUID(session_id).version == 4

    with patch("mad_world.llm_client.openai.AsyncOpenAI") as mock_cls:
        OpenAIClient(base_url="https://gw.test/v1", api_key="secret")
        mock_cls.assert_called_once()
        assert mock_cls.call_args.kwargs["base_url"] == "https://gw.test/v1"
        assert mock_cls.call_args.kwargs["api_key"] == "secret"
        session_id = mock_cls.call_args.kwargs["default_headers"][
            "X-Session-Id"
        ]
        assert uuid.UUID(session_id).version == 4


def test_openai_client_generates_unique_session_id_per_instance() -> None:
    with patch("mad_world.llm_client.openai.AsyncOpenAI") as mock_cls:
        OpenAIClient()
        first_session_id = mock_cls.call_args.kwargs["default_headers"][
            "X-Session-Id"
        ]
        OpenAIClient()
        second_session_id = mock_cls.call_args.kwargs["default_headers"][
            "X-Session-Id"
        ]
    assert first_session_id != second_session_id


@pytest.mark.asyncio
async def test_complete_without_schema() -> None:
    client, create_mock = _make_client_with_mock()
    create_mock.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="hello world"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5),
    )

    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    params = LLMParams(temperature=0.3, max_tokens=512)
    result = await client.complete("gpt-test", messages, params=params)

    assert result == Completion(
        content="hello world",
        prompt_tokens=12,
        completion_tokens=5,
        finish_reason="stop",
    )
    create_mock.assert_awaited_once_with(
        model="gpt-test",
        messages=messages,
        temperature=0.3,
        top_p=1.0,
        max_completion_tokens=512,
    )


@pytest.mark.asyncio
async def test_complete_with_schema() -> None:
    client, create_mock = _make_client_with_mock()
    create_mock.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"ok": true}'),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8),
    )

    schema_obj = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    schema_str = json.dumps(schema_obj)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "status"}]
    params = LLMParams(temperature=0.1, max_tokens=100)

    result = await client.complete(
        "gpt-test", messages, schema=schema_str, params=params
    )

    assert result.content == '{"ok": true}'
    create_mock.assert_awaited_once_with(
        model="gpt-test",
        messages=messages,
        temperature=0.1,
        top_p=1.0,
        max_completion_tokens=100,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "schema": schema_obj,
            },
        },
    )


@pytest.mark.asyncio
async def test_complete_handles_missing_content_and_usage() -> None:
    client, create_mock = _make_client_with_mock()
    create_mock.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None),
                finish_reason=None,
            )
        ],
        usage=None,
    )

    result = await client.complete(
        "gpt-test",
        [{"role": "user", "content": "hi"}],
        params=LLMParams(),
    )

    assert result == Completion(
        content="",
        prompt_tokens=0,
        completion_tokens=0,
        finish_reason=None,
    )


@pytest.mark.asyncio
async def test_complete_raises_on_empty_choices() -> None:
    client, create_mock = _make_client_with_mock()
    create_mock.return_value = SimpleNamespace(choices=[], usage=None)

    with pytest.raises(LLMClientError, match="no choices"):
        await client.complete(
            "gpt-test",
            [{"role": "user", "content": "hi"}],
            params=LLMParams(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", _transport_exceptions())
async def test_complete_translates_openai_errors(exc: Exception) -> None:
    client, create_mock = _make_client_with_mock()
    create_mock.side_effect = exc

    with pytest.raises(LLMClientError, match="gpt-test") as exc_info:
        await client.complete(
            "gpt-test",
            [{"role": "user", "content": "hi"}],
            params=LLMParams(),
        )

    assert exc_info.value.__cause__ is exc


@pytest.mark.asyncio
async def test_stream_yields_text_deltas() -> None:
    client, create_mock = _make_client_with_mock()

    async def _fake_chunks() -> AsyncIterator[Any]:
        yield SimpleNamespace(choices=[])
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=""))]
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello, "))]
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="world!"))]
        )

    create_mock.return_value = _fake_chunks()
    messages: list[dict[str, Any]] = [{"role": "user", "content": "greet"}]
    params = LLMParams(temperature=0.5, top_p=0.9, max_tokens=256)

    chunks = [
        delta
        async for delta in client.stream("gpt-test", messages, params=params)
    ]

    assert chunks == [TextDelta(text="Hello, "), TextDelta(text="world!")]
    create_mock.assert_awaited_once_with(
        model="gpt-test",
        messages=messages,
        stream=True,
        temperature=0.5,
        top_p=0.9,
        max_completion_tokens=256,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", _transport_exceptions())
async def test_stream_translates_openai_errors_on_create(
    exc: Exception,
) -> None:
    client, create_mock = _make_client_with_mock()
    create_mock.side_effect = exc

    stream = client.stream(
        "gpt-test",
        [{"role": "user", "content": "hi"}],
        params=LLMParams(),
    )
    with pytest.raises(LLMClientError, match="gpt-test") as exc_info:
        await anext(stream)

    assert exc_info.value.__cause__ is exc


@pytest.mark.asyncio
async def test_stream_translates_openai_errors_mid_stream() -> None:
    client, create_mock = _make_client_with_mock()
    err = openai.APIConnectionError(message="dropped", request=_make_request())

    async def _failing_chunks() -> AsyncIterator[Any]:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="part"))]
        )
        raise err

    create_mock.return_value = _failing_chunks()

    stream = client.stream(
        "gpt-test",
        [{"role": "user", "content": "hi"}],
        params=LLMParams(),
    )
    assert await anext(stream) == TextDelta(text="part")
    with pytest.raises(LLMClientError, match="gpt-test") as exc_info:
        await anext(stream)

    assert exc_info.value.__cause__ is err


@pytest.mark.asyncio
async def test_stream_yields_reasoning_deltas() -> None:
    client, create_mock = _make_client_with_mock()

    async def _run(field: str) -> None:
        async def _fake_chunks() -> AsyncIterator[Any]:
            yield SimpleNamespace(choices=[])
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None, **{field: "thinking"}
                        )
                    )
                ]
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(delta=SimpleNamespace(content="answer"))
                ]
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="", **{field: ""})
                    )
                ]
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="both", **{field: "m"})
                    )
                ]
            )

        create_mock.return_value = _fake_chunks()
        deltas = [
            delta
            async for delta in client.stream(
                "gpt-test",
                [{"role": "user", "content": "hi"}],
                params=LLMParams(),
            )
        ]
        assert deltas == [
            ReasoningDelta(text="thinking"),
            TextDelta(text="answer"),
            TextDelta(text="both"),
            ReasoningDelta(text="m"),
        ]

    await _run("reasoning_content")
    await _run("reasoning")
