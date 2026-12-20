"""Tests for the Mad World log summarizer script."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from click.testing import CliRunner

from mad_world.config import LLMParams
from mad_world.llm_client import (
    Completion,
    LLMClientError,
    ReasoningDelta,
    TextDelta,
)
from mad_world.log_summarizer import main, summarize_log

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest


class FakeStreamClient:
    """Minimal LLMClient returning canned stream deltas for tests."""

    def __init__(
        self,
        deltas: list[TextDelta | ReasoningDelta] | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.deltas = deltas or []
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        schema: str | None = None,
        params: LLMParams,
    ) -> Completion:
        raise NotImplementedError

    def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        params: LLMParams,
    ) -> AsyncIterator[TextDelta | ReasoningDelta]:
        self.calls.append(
            {"model": model, "messages": messages, "params": params}
        )

        async def agen() -> AsyncIterator[TextDelta | ReasoningDelta]:
            for delta in self.deltas:
                yield delta
            if self.exc is not None:
                raise self.exc

        return agen()


def test_summarize_log_file_not_found() -> None:
    """Test summarize_log with a non-existent file."""
    assert summarize_log(Path("non_existent_file.txt"), "model") == 1


def test_summarize_log_empty_file(tmp_path: Path) -> None:
    """Test summarize_log with an empty file."""
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("")
    assert summarize_log(empty_file, "model") == 1


def test_summarize_log_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test summarize_log normal execution."""
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1\nLine 2\n")

    client = FakeStreamClient(
        deltas=[
            ReasoningDelta(text="ignored reasoning"),
            TextDelta(text="Summary "),
            TextDelta(text="part 2."),
        ]
    )

    with patch(
        "mad_world.log_summarizer.OpenAIClient", return_value=client
    ) as client_cls:
        result = summarize_log(
            log_file,
            "test_model",
            base_url="https://gw.test/v1",
            api_key="secret",
        )

    assert result == 0
    client_cls.assert_called_once_with(
        base_url="https://gw.test/v1", api_key="secret"
    )
    assert len(client.calls) == 1

    call = client.calls[0]
    assert call["model"] == "test_model"
    assert call["params"] == LLMParams(max_tokens=2**15)
    assert "0001: Line 1" in call["messages"][0]["content"]
    assert "0002: Line 2" in call["messages"][0]["content"]

    captured = capsys.readouterr()
    assert "Summary part 2." in captured.out
    assert "ignored reasoning" not in captured.out


def test_summarize_log_show_reasoning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1")

    client = FakeStreamClient(
        deltas=[
            ReasoningDelta(text="thinking"),
            TextDelta(text="Summary"),
        ]
    )

    with patch("mad_world.log_summarizer.OpenAIClient", return_value=client):
        result = summarize_log(log_file, "model", show_reasoning=True)

    assert result == 0
    out = capsys.readouterr().out
    assert out.endswith("\nthinking\nSummary\n")


def test_summarize_log_streams_reasoning_incrementally(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1")
    snapshots: list[str] = []

    class IncrementalClient(FakeStreamClient):
        def stream(
            self,
            model: str,
            messages: list[dict[str, Any]],
            *,
            params: LLMParams,
        ) -> AsyncIterator[TextDelta | ReasoningDelta]:
            self.calls.append(
                {"model": model, "messages": messages, "params": params}
            )

            async def agen() -> AsyncIterator[TextDelta | ReasoningDelta]:
                yield ReasoningDelta(text="first")
                snapshots.append(capsys.readouterr().out)
                yield ReasoningDelta(text="second")
                snapshots.append(capsys.readouterr().out)

            return agen()

    client = IncrementalClient()
    with patch("mad_world.log_summarizer.OpenAIClient", return_value=client):
        result = summarize_log(log_file, "model", show_reasoning=True)

    assert result == 0
    assert "first" in snapshots[0]
    assert "second" not in snapshots[0]
    assert snapshots[1] == "second"


def test_summarize_log_uses_env_connection_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1")
    monkeypatch.setenv("MAD_WORLD_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("MAD_WORLD_API_KEY", "env-key")

    client = FakeStreamClient(deltas=[TextDelta(text="Summary")])
    with patch(
        "mad_world.log_summarizer.OpenAIClient", return_value=client
    ) as client_cls:
        result = summarize_log(log_file, "gemma4:e4b")

    assert result == 0
    client_cls.assert_called_once_with(
        base_url="https://env.test/v1", api_key="env-key"
    )
    assert client.calls[0]["params"] == LLMParams(
        max_tokens=2**15, context_size=131072
    )


def test_summarize_log_preserves_larger_model_default(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1")

    client = FakeStreamClient(deltas=[TextDelta(text="Summary")])
    with (
        patch.object(
            LLMParams,
            "defaults_for_model",
            return_value=LLMParams(max_tokens=65536),
        ),
        patch("mad_world.log_summarizer.OpenAIClient", return_value=client),
    ):
        result = summarize_log(log_file, "model")

    assert result == 0
    assert client.calls[0]["params"] == LLMParams(max_tokens=65536)


def test_summarize_log_explicit_params_override(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1")

    params = LLMParams(temperature=0.2, max_tokens=128, context_size=4096)
    client = FakeStreamClient(deltas=[TextDelta(text="Summary")])
    with patch("mad_world.log_summarizer.OpenAIClient", return_value=client):
        result = summarize_log(log_file, "model", params=params)

    assert result == 0
    assert client.calls[0]["params"] == params


def test_summarize_log_client_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test summarize_log when LLMClientError is raised."""
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1")

    client = FakeStreamClient(exc=LLMClientError("mock error"))

    with patch("mad_world.log_summarizer.OpenAIClient", return_value=client):
        result = summarize_log(log_file, "model")

    assert result == 1
    captured = capsys.readouterr()
    assert "Failed to communicate with the LLM: mock error" in captured.err


def test_summarize_log_client_error_includes_cause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "log.txt"
    log_file.write_text("Line 1")

    error = LLMClientError("stream failed")
    error.__cause__ = RuntimeError("connection refused")
    client = FakeStreamClient(exc=error)

    with patch("mad_world.log_summarizer.OpenAIClient", return_value=client):
        result = summarize_log(log_file, "model")

    assert result == 1
    captured = capsys.readouterr()
    assert (
        "Failed to communicate with the LLM: "
        "stream failed: connection refused" in captured.err
    )


def test_main_default_model_and_options(tmp_path: Path) -> None:
    """Test main command defaults."""
    log_file = tmp_path / "log.txt"
    log_file.write_text("Test line")

    runner = CliRunner()
    with patch(
        "mad_world.log_summarizer.summarize_log", return_value=0
    ) as mock_summarize:
        result = runner.invoke(main, [str(log_file)])

    assert result.exit_code == 0
    mock_summarize.assert_called_once_with(
        log_file,
        "gemma4:e4b",
        base_url=None,
        api_key=None,
        show_reasoning=False,
    )


def test_main_success(tmp_path: Path) -> None:
    """Test main command."""
    log_file = tmp_path / "log.txt"
    log_file.write_text("Test line")

    runner = CliRunner()
    with patch(
        "mad_world.log_summarizer.summarize_log", return_value=0
    ) as mock_summarize:
        result = runner.invoke(
            main,
            [
                str(log_file),
                "--model",
                "mymodel",
                "--base-url",
                "https://gw.test/v1",
                "--api-key",
                "secret",
                "--show-reasoning",
            ],
        )
        assert result.exit_code == 0
        mock_summarize.assert_called_once_with(
            log_file,
            "mymodel",
            base_url="https://gw.test/v1",
            api_key="secret",
            show_reasoning=True,
        )


def test_main_help_reflects_gateway_options() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "gemma4:e4b" in result.output
    assert "--base-url" in result.output
    assert "--api-key" in result.output
    assert "--show-reasoning" in result.output
    assert "--ollama-host" not in result.output
    assert "--context-size" not in result.output


def test_main_failure(tmp_path: Path) -> None:
    """Test main command when summarizer fails."""
    log_file = tmp_path / "log.txt"
    log_file.write_text("Test line")

    runner = CliRunner()
    with patch("mad_world.log_summarizer.summarize_log", return_value=42):
        result = runner.invoke(main, [str(log_file)])
        assert result.exit_code == 42


def test_main_keyboard_interrupt(tmp_path: Path) -> None:
    """Test main handling KeyboardInterrupt."""
    log_file = tmp_path / "log.txt"
    log_file.write_text("Test line")

    runner = CliRunner()
    with patch(
        "mad_world.log_summarizer.summarize_log", side_effect=KeyboardInterrupt
    ):
        result = runner.invoke(main, [str(log_file)])
        assert result.exit_code == 0


def test_main_eof_error(tmp_path: Path) -> None:
    """Test main handling EOFError."""
    log_file = tmp_path / "log.txt"
    log_file.write_text("Test line")

    runner = CliRunner()
    with patch("mad_world.log_summarizer.summarize_log", side_effect=EOFError):
        result = runner.invoke(main, [str(log_file)])
        assert result.exit_code == 0
