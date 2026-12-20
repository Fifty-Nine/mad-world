"""Tests for streaming LLM response rendering."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mad_world.llm_client import ReasoningDelta, TextDelta
from mad_world.llm_ui import render_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


async def _stream(
    deltas: list[TextDelta | ReasoningDelta],
) -> AsyncIterator[TextDelta | ReasoningDelta]:
    for delta in deltas:
        yield delta


@pytest.mark.asyncio
async def test_render_stream_shows_reasoning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = await render_stream(
        _stream(
            [
                ReasoningDelta(text="thinking"),
                TextDelta(text="answer"),
            ]
        )
    )
    assert result == "answer"
    assert capsys.readouterr().out == "\nthinking\nanswer"


@pytest.mark.asyncio
async def test_render_stream_hides_reasoning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = await render_stream(
        _stream(
            [
                ReasoningDelta(text="thinking"),
                TextDelta(text="answer"),
            ]
        ),
        show_reasoning=False,
    )
    assert result == "answer"
    assert capsys.readouterr().out == "answer"


@pytest.mark.asyncio
async def test_render_stream_alternates_reasoning_and_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = await render_stream(
        _stream(
            [
                ReasoningDelta(text="first"),
                TextDelta(text="answer "),
                ReasoningDelta(text="second"),
                TextDelta(text="text"),
            ]
        )
    )
    assert result == "answer text"
    assert capsys.readouterr().out == "\nfirst\nanswer \nsecond\ntext"


@pytest.mark.asyncio
async def test_render_stream_skips_later_reasoning_when_hidden(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = await render_stream(
        _stream(
            [
                TextDelta(text="answer"),
                ReasoningDelta(text="hidden"),
                TextDelta(text="!"),
            ]
        ),
        show_reasoning=False,
    )
    assert result == "answer!"
    assert capsys.readouterr().out == "answer!"
