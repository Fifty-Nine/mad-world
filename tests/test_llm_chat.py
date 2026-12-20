"""Tests for the LLM chat script."""

from __future__ import annotations

import asyncio
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner
from prompt_toolkit import PromptSession

from mad_world import llm_chat
from mad_world.config import LLMParams
from mad_world.llm_chat import (
    QuitProgram,
    exit_loop,
    main,
    print_slash_help,
    process_slash_command,
    prompt_loop,
    run_chat,
    system_message,
)
from mad_world.llm_client import (
    Completion,
    LLMClientError,
    ReasoningDelta,
    TextDelta,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def run_prompt_loop_test(
    session: Any,
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    llm_params: LLMParams,
) -> None:
    """Drive one prompt_loop turn to completion in a fresh event loop."""
    asyncio.run(prompt_loop(session, client, model, messages, llm_params))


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


def test_exit_loop() -> None:
    """Test that exit_loop raises QuitProgram."""
    runner = CliRunner()
    with pytest.raises(QuitProgram) as excinfo:
        runner.invoke(exit_loop, catch_exceptions=False)
    assert excinfo.value.rc == 0


def test_print_slash_help_no_command() -> None:
    """Test print_slash_help with no command provided."""
    runner = CliRunner()
    result = runner.invoke(print_slash_help)
    assert result.exit_code == 0
    assert "quit: Exit the application." in result.output
    assert "help: Print the list of available commands" in result.output


def test_print_slash_help_valid_command() -> None:
    """Test print_slash_help with a valid command."""
    runner = CliRunner()
    result = runner.invoke(print_slash_help, ["quit"])
    assert result.exit_code == 0
    assert "Exit the application." in result.output


def test_print_slash_help_invalid_command() -> None:
    """Test print_slash_help with an invalid command."""
    runner = CliRunner()
    result = runner.invoke(print_slash_help, ["nonexistent_cmd"])
    assert result.exit_code == 0
    assert "Error: No such command: 'nonexistent_cmd'" in result.output


def test_system_message() -> None:
    """Test system_message command."""
    runner = CliRunner()

    old_pending = list(llm_chat.pending_system_messages)
    llm_chat.pending_system_messages.clear()
    try:
        result = runner.invoke(system_message, ["hello", "world"])
        assert result.exit_code == 0
        assert len(llm_chat.pending_system_messages) == 1
        assert llm_chat.pending_system_messages[0] == "hello world"
    finally:
        llm_chat.pending_system_messages = old_pending


def test_process_slash_command_not_slash() -> None:
    """Test process_slash_command with non-slash input."""
    assert process_slash_command("hello world") is False


def test_process_slash_command_valid() -> None:
    """Test process_slash_command with valid command."""
    # We can invoke a valid command, e.g. /help
    with patch("mad_world.llm_chat.slash_commands.main") as mock_main:
        assert process_slash_command("/help quit") is True
        mock_main.assert_called_once_with(
            args=["help", "quit"], standalone_mode=False
        )


def test_process_system_command() -> None:
    with patch("mad_world.llm_chat.slash_commands.main") as mock_main:
        assert process_slash_command("/system user provided    text") is True
        mock_main.assert_called_once_with(
            args=["system", "user", "provided", "text"], standalone_mode=False
        )


def test_process_slash_command_invalid(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test process_slash_command with invalid command."""
    # Calling invalid cmd triggers NoSuchCommand / ClickException
    assert process_slash_command("/invalid_command_xyz") is True
    captured = capsys.readouterr()
    assert "Error: No such command 'invalid_command_xyz'." in captured.out


def test_process_slash_command_click_exception(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test process_slash_command handling ClickException."""
    import click  # noqa: PLC0415

    with patch(
        "mad_world.llm_chat.slash_commands.main",
        side_effect=click.ClickException("mock error"),
    ):
        assert process_slash_command("/dummy") is True
        captured = capsys.readouterr()
        assert "Error: mock error" in captured.out


def test_process_slash_command_quit() -> None:
    """Test process_slash_command with quit command."""
    with pytest.raises(QuitProgram):
        process_slash_command("/quit")


def test_prompt_loop_empty_input() -> None:
    """Test prompt_loop with empty input."""
    session_mock = MagicMock(spec=PromptSession)
    session_mock.prompt_async = AsyncMock(return_value="  ")
    client = FakeStreamClient()
    messages: list[dict[str, str]] = []

    run_prompt_loop_test(session_mock, client, "model", messages, LLMParams())
    assert not messages
    assert client.calls == []


def test_prompt_loop_slash_command() -> None:
    """Test prompt_loop with slash command."""
    session_mock = MagicMock(spec=PromptSession)
    session_mock.prompt_async = AsyncMock(return_value="/help")
    client = FakeStreamClient()
    messages: list[dict[str, str]] = []

    with patch("mad_world.llm_chat.process_slash_command", return_value=True):
        run_prompt_loop_test(
            session_mock, client, "model", messages, LLMParams()
        )

    assert not messages
    assert client.calls == []


def test_prompt_loop_system_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test prompt_loop with a pending system message."""
    session_mock = MagicMock(spec=PromptSession)
    session_mock.prompt_async = AsyncMock(return_value="Hello")
    client = FakeStreamClient(deltas=[TextDelta(text="Hi there!")])
    messages: list[dict[str, Any]] = []

    old_pending = list(llm_chat.pending_system_messages)
    llm_chat.pending_system_messages.clear()
    llm_chat.pending_system_messages.append("You are a helpful assistant.")

    try:
        run_prompt_loop_test(
            session_mock, client, "model", messages, LLMParams()
        )
    finally:
        llm_chat.pending_system_messages = old_pending

    assert len(messages) == 3
    assert messages[0] == {
        "role": "system",
        "content": "You are a helpful assistant.",
    }
    assert messages[1] == {"role": "user", "content": "Hello"}
    assert messages[2] == {"role": "assistant", "content": "Hi there!"}
    assert len(llm_chat.pending_system_messages) == 0


def test_prompt_loop_valid_input(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test prompt_loop with valid input."""
    session_mock = MagicMock(spec=PromptSession)
    session_mock.prompt_async = AsyncMock(return_value="Hello")
    client = FakeStreamClient(
        deltas=[TextDelta(text="Hi "), TextDelta(text="there!")]
    )
    messages: list[dict[str, str]] = []

    run_prompt_loop_test(session_mock, client, "model", messages, LLMParams())

    assert len(messages) == 2
    assert messages[0] == {"role": "user", "content": "Hello"}
    assert messages[1] == {"role": "assistant", "content": "Hi there!"}

    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "model"
    assert client.calls[0]["messages"] is messages
    assert client.calls[0]["params"] == LLMParams()

    captured = capsys.readouterr()
    assert "Assistant > " in captured.out
    assert "Hi there!" in captured.out


def test_run_chat_with_gm_prompt(tmp_path: Path) -> None:
    """Test run_chat with gm_prompt."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    # We need to capture the messages passed to prompt_loop
    messages_captured: list[dict[str, Any]] = []

    async def mock_prompt_loop(
        session: PromptSession[str],
        client: FakeStreamClient,
        model: str,
        messages: list[dict[str, Any]],
        llm_params: LLMParams,
    ) -> None:
        messages_captured.extend(messages)
        raise QuitProgram(0)

    with (
        patch("mad_world.llm_chat.OpenAIClient"),
        patch("mad_world.llm_chat.PromptSession"),
        patch("mad_world.llm_chat.prompt_loop", side_effect=mock_prompt_loop),
    ):
        assert run_chat(log_file, gm_prompt="System prompt") == 0

    assert len(messages_captured) == 1
    assert messages_captured[0] == {
        "role": "system",
        "content": "System prompt",
    }


def test_main_with_gm_prompt(tmp_path: Path) -> None:
    """Test main with --gm-prompt."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    runner = CliRunner()
    with patch("mad_world.llm_chat.run_chat", return_value=0) as mock_run:
        result = runner.invoke(
            main, [str(log_file), "--gm-prompt", "custom prompt"]
        )
        assert result.exit_code == 0
        mock_run.assert_called_once()
        assert mock_run.call_args.kwargs["gm_prompt"] == "custom prompt"


def test_main_default_gm_prompt(tmp_path: Path) -> None:
    """Test main with default gm_prompt."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    runner = CliRunner()
    with patch("mad_world.llm_chat.run_chat", return_value=0) as mock_run:
        result = runner.invoke(main, [str(log_file)])
        assert result.exit_code == 0
        mock_run.assert_called_once()
        gm_prompt = mock_run.call_args.kwargs["gm_prompt"]
        assert gm_prompt is not None
        assert "game master (GM)" in gm_prompt


def test_run_chat_invalid_file() -> None:
    """Test run_chat with invalid file."""
    assert run_chat(Path("non_existent_file.gz"), "model") == 1


def test_run_chat_bad_json(tmp_path: Path) -> None:
    """Test run_chat with bad JSON."""
    log_file = tmp_path / "bad.json.gz"
    with gzip.open(log_file, "wt") as f:
        f.write("{bad json")
    assert run_chat(log_file, "model") == 1


def test_run_chat_not_a_list(tmp_path: Path) -> None:
    """Test run_chat when JSON is not a list."""
    log_file = tmp_path / "dict.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump({"role": "user"}, f)
    assert run_chat(log_file, "model") == 1


def test_run_chat_success(tmp_path: Path) -> None:
    """Test run_chat normal loop execution."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([{"role": "user", "content": "hi"}], f)

    # We patch prompt_loop to raise an exception to exit the infinite loop
    with (
        patch("mad_world.llm_chat.OpenAIClient"),
        patch("mad_world.llm_chat.PromptSession"),
        patch(
            "mad_world.llm_chat.prompt_loop",
            new_callable=AsyncMock,
            side_effect=QuitProgram(0),
        ),
    ):
        assert run_chat(log_file, "model") == 0


def test_main_success(tmp_path: Path) -> None:
    """Test main command."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    runner = CliRunner()
    with patch("mad_world.llm_chat.run_chat", return_value=0) as mock_run:
        result = runner.invoke(
            main, [str(log_file), "--model", "mymodel", "--no-gm-prompt"]
        )
        assert result.exit_code == 0
        mock_run.assert_called_once_with(
            log_file,
            "mymodel",
            base_url=None,
            api_key=None,
            settings=None,
            gm_prompt=None,
        )


def test_main_exit_code(tmp_path: Path) -> None:
    """Test main propagating run_chat's exit code."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    runner = CliRunner()
    with patch("mad_world.llm_chat.run_chat", return_value=42):
        result = runner.invoke(main, [str(log_file)])
        assert result.exit_code == 42


def test_main_keyboard_interrupt(tmp_path: Path) -> None:
    """Test main handling KeyboardInterrupt."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    runner = CliRunner()
    with patch("mad_world.llm_chat.run_chat", side_effect=KeyboardInterrupt):
        result = runner.invoke(main, [str(log_file)])
        assert result.exit_code == 0


def test_main_eof_error(tmp_path: Path) -> None:
    """Test main handling EOFError."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    runner = CliRunner()
    with patch("mad_world.llm_chat.run_chat", side_effect=EOFError):
        result = runner.invoke(main, [str(log_file)])
        assert result.exit_code == 0


def test_prompt_loop_client_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test prompt_loop when LLMClientError is raised."""
    session_mock = MagicMock(spec=PromptSession)
    session_mock.prompt_async = AsyncMock(return_value="Hello")

    # Case 1: Exception raised immediately
    client = FakeStreamClient(exc=LLMClientError("err1"))
    messages: list[dict[str, Any]] = []

    run_prompt_loop_test(session_mock, client, "model", messages, LLMParams())

    captured = capsys.readouterr()
    assert "Failed to communicate with the LLM: err1" in captured.err
    assert len(messages) == 1
    assert messages[0]["role"] == "user"

    # Case 2: Exception raised after partial success
    client = FakeStreamClient(
        deltas=[TextDelta(text="Partial ")],
        exc=LLMClientError("err2"),
    )
    messages.clear()

    run_prompt_loop_test(session_mock, client, "model", messages, LLMParams())

    captured = capsys.readouterr()
    assert "Partial " in captured.out
    assert "Failed to communicate with the LLM: err2" in captured.err
    assert len(messages) == 1
    assert messages[0]["role"] == "user"


def test_prompt_loop_reasoning_deltas(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test prompt_loop renders reasoning deltas distinctly."""
    session_mock = MagicMock(spec=PromptSession)
    session_mock.prompt_async = AsyncMock(return_value="Hello")
    client = FakeStreamClient(
        deltas=[
            ReasoningDelta(text="pondering"),
            TextDelta(text="answer"),
            ReasoningDelta(text="more"),
            TextDelta(text="!"),
        ]
    )
    messages: list[dict[str, str]] = []

    run_prompt_loop_test(session_mock, client, "model", messages, LLMParams())

    assert messages[1] == {"role": "assistant", "content": "answer!"}

    captured = capsys.readouterr()
    assert "pondering" in captured.out
    assert "more" in captured.out


def test_load_settings_not_found(tmp_path: Path) -> None:
    """Test load_settings when file is not found."""
    settings_file = tmp_path / "missing.json"
    params, model = llm_chat.load_settings(settings_file)
    assert model is None
    assert params.temperature == 0.8


def test_load_settings_bad_json(tmp_path: Path) -> None:
    """Test load_settings with invalid JSON."""
    settings_file = tmp_path / "bad.json"
    settings_file.write_text("{bad json")
    _params, model = llm_chat.load_settings(settings_file)
    assert _params == LLMParams()
    assert model is None


def test_load_settings_not_an_object(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test load_settings with a JSON value that is not an object."""
    settings_file = tmp_path / "list.json"
    settings_file.write_text("[]")
    _params, model = llm_chat.load_settings(settings_file)
    assert _params == LLMParams()
    assert model is None

    captured = capsys.readouterr()
    assert "must contain a JSON object" in captured.err


def test_load_settings_is_a_dir(tmp_path: Path) -> None:
    settings_file = tmp_path / "dir"
    settings_file.mkdir()
    _params, model = llm_chat.load_settings(settings_file)
    assert _params == LLMParams()
    assert model is None


def test_load_settings_perms(tmp_path: Path) -> None:
    settings_file = tmp_path / "dir"
    settings_file.write_text("{}")
    settings_file.chmod(0)
    _params, model = llm_chat.load_settings(settings_file)
    assert _params == LLMParams()
    assert model is None


def test_load_settings_success(tmp_path: Path) -> None:
    """Test load_settings with valid JSON."""
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        '{"model": "test-model", "params": {"temperature": 0.5}}'
    )
    params, model = llm_chat.load_settings(settings_file)
    assert model == "test-model"
    assert params.temperature == 0.5


def test_run_chat_derive_settings_path(tmp_path: Path) -> None:
    """Test run_chat derives settings path from .messages.gz."""
    log_file = tmp_path / "game.messages.gz"
    settings_file = tmp_path / "game.model-settings.json"
    settings_file.write_text('{"model": "derived-model", "params": {}}')

    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    with (
        patch("mad_world.llm_chat.OpenAIClient"),
        patch("mad_world.llm_chat.PromptSession"),
        patch(
            "mad_world.llm_chat.prompt_loop",
            new_callable=AsyncMock,
            side_effect=QuitProgram(0),
        ),
    ):
        assert run_chat(log_file) == 0


def test_run_chat_derive_settings_path_no_gz(tmp_path: Path) -> None:
    """Test run_chat derives settings path from other extension."""
    log_file = tmp_path / "game.log"
    settings_file = tmp_path / "game.model-settings.json"
    settings_file.write_text('{"model": "derived-model", "params": {}}')

    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    with (
        patch("mad_world.llm_chat.OpenAIClient"),
        patch("mad_world.llm_chat.PromptSession"),
        patch(
            "mad_world.llm_chat.prompt_loop",
            new_callable=AsyncMock,
            side_effect=QuitProgram(0),
        ),
    ):
        assert run_chat(log_file) == 0


def test_run_chat_reuses_event_loop_across_turns(
    tmp_path: Path,
) -> None:
    """Test run_chat drives all turns on one event loop."""
    log_file = tmp_path / "log.json.gz"
    with gzip.open(log_file, "wt") as f:
        json.dump([{"role": "user", "content": "hi"}], f)

    loops: list[asyncio.AbstractEventLoop] = []

    class LoopRecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def stream(
            self,
            model: str,
            messages: list[dict[str, Any]],
            *,
            params: LLMParams,
        ) -> AsyncIterator[TextDelta | ReasoningDelta]:
            loops.append(asyncio.get_running_loop())

            async def agen() -> AsyncIterator[TextDelta | ReasoningDelta]:
                yield TextDelta(text="OK")

            return agen()

    class FixedTurnSession:
        def __init__(self, **kwargs: Any) -> None:
            self.turns = iter(["turn one", "turn two"])

        async def prompt_async(self, *args: Any, **kwargs: Any) -> str:
            try:
                return next(self.turns)
            except StopIteration:
                raise EOFError from None

    with (
        patch("mad_world.llm_chat.OpenAIClient", LoopRecordingClient),
        patch("mad_world.llm_chat.PromptSession", FixedTurnSession),
        pytest.raises(EOFError),
    ):
        run_chat(log_file, api_key="test-key", base_url="http://y/v1")

    assert len(loops) == 2
    assert loops[0] is loops[1]


def test_run_chat_explicit_settings(tmp_path: Path) -> None:
    """Test run_chat with explicit settings path."""
    log_file = tmp_path / "game.log"
    settings_file = tmp_path / "explicit-settings.json"
    settings_file.write_text('{"model": "derived-model", "params": {}}')

    with gzip.open(log_file, "wt") as f:
        json.dump([], f)

    with (
        patch("mad_world.llm_chat.OpenAIClient"),
        patch("mad_world.llm_chat.PromptSession"),
        patch(
            "mad_world.llm_chat.prompt_loop",
            new_callable=AsyncMock,
            side_effect=QuitProgram(0),
        ),
    ):
        assert run_chat(log_file, settings=settings_file) == 0
