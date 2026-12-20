"""Streaming terminal rendering for LLM responses."""

from __future__ import annotations

from typing import TYPE_CHECKING

import click

from mad_world.llm_client import ReasoningDelta, TextDelta

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


async def render_stream(
    stream: AsyncIterator[TextDelta | ReasoningDelta],
    *,
    show_reasoning: bool = True,
) -> str:
    """Render stream deltas as they arrive and return the answer text."""
    full_response = ""
    in_reasoning = False
    async for delta in stream:
        is_reasoning = isinstance(delta, ReasoningDelta)
        if not show_reasoning and is_reasoning:
            continue
        if in_reasoning != is_reasoning:
            click.echo()
            in_reasoning = is_reasoning
        if in_reasoning:
            # Reasoning deltas use an explicit dark color and italic; the
            # SGR faint attribute is unreliable under multiplexers such
            # as zellij.
            click.secho(delta.text, fg="bright_black", italic=True, nl=False)
        else:
            click.echo(delta.text, nl=False)
            full_response += delta.text
    return full_response
