from __future__ import annotations

import logging
import re
from argparse import ArgumentError
from datetime import datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mad_world.__main__ import (
    _get_explicitly_set_params,
    amain,
    coerce_bool_response,
    create_log_session_dir,
    get_player,
    main,
    prompt_bool,
    prompt_bool_once,
    run_game,
    setup_logging,
    single_step_callback,
)
from mad_world.config import (
    HumanPlayerConfig,
    LLMParams,
    LLMPlayerConfig,
    TrivialPlayerConfig,
    _load_model_defaults,
)
from mad_world.enums import GameOverReason
from mad_world.hooks import GameLoopHook
from mad_world.human_player import HumanPlayer
from mad_world.llm_player import LLMPlayer
from mad_world.personas import random_persona
from mad_world.trivial_players import CrazyIvan

if TYPE_CHECKING:
    from pathlib import Path

    from mad_world.core import GameState
    from mad_world.hooks import GameLoopCallback


async def execute_callbacks(
    callbacks: list[GameLoopCallback], mock_state: GameState
) -> None:
    for cb_map in callbacks:
        if cb := cb_map.get(GameLoopHook.POST_PHASE):
            await cb(mock_state)


def test_random_persona() -> None:
    persona = random_persona()
    assert isinstance(persona, str)
    assert " " in persona
    assert re.match(r"^([A-Z][a-z]+) ([A-Z][a-z]+)$", persona) is not None


def test_create_log_session_dir(tmp_path: Path) -> None:
    timestamp = datetime(2026, 3, 25, 20, 50, 23)
    alpha_config = LLMPlayerConfig(
        name="Alpha",
        model="ModelA",
        persona="PersonaA",
    )
    omega_config = LLMPlayerConfig(
        name="Omega",
        model="ModelB",
        persona="PersonaB",
    )
    log_dir = create_log_session_dir(
        tmp_path,
        alpha_config,
        omega_config,
        timestamp=timestamp,
    )

    expected_name = (
        "Alpha-PersonaA-ModelA-vs-Omega-PersonaB-ModelB.2026-03-25T20-50-23"
    )
    assert log_dir.name == expected_name
    assert log_dir.exists()
    assert log_dir.is_dir()


def test_create_log_session_dir_long_personas(tmp_path: Path) -> None:
    timestamp = datetime(2026, 3, 25, 20, 50, 23)
    alpha_config = LLMPlayerConfig(
        name="Alpha",
        model="ModelA",
        persona="PersonaA\nExtra persona text",
    )
    omega_config = LLMPlayerConfig(
        name="Omega",
        model="ModelB",
        persona="PersonaB\n" + "\n".join(["  another line"] * 100),
    )
    log_dir = create_log_session_dir(
        tmp_path,
        alpha_config,
        omega_config,
        timestamp=timestamp,
    )

    expected_name = (
        "Alpha-PersonaA-ModelA-vs-Omega-PersonaB-ModelB.2026-03-25T20-50-23"
    )
    assert log_dir.name == expected_name
    assert log_dir.exists()
    assert log_dir.is_dir()


def test_setup_logging(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    logger = setup_logging("INFO", log_dir)

    # Check if handlers were added
    handler_types = [type(h) for h in logger.handlers]
    assert logging.FileHandler in handler_types
    assert logging.StreamHandler in handler_types

    debug_file = log_dir / "debug.txt"
    log_file = log_dir / "log.txt"
    assert debug_file.exists()
    assert log_file.exists()


def test_get_player(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    player_human = get_player(
        HumanPlayerConfig(name="Alpha"),
        "Omega",
        log_dir,
        logging.getLogger(__name__),
    )
    assert isinstance(player_human, HumanPlayer)

    # Test trivial players
    player_crazy = get_player(
        TrivialPlayerConfig(name="Alpha", bot_name="CrazyIvan"),
        "Omega",
        log_dir,
        logging.getLogger(__name__),
    )

    assert isinstance(player_crazy, CrazyIvan)
    assert player_crazy.name == "Alpha"

    # Test LLM player
    player_llm = get_player(
        LLMPlayerConfig(
            name="Alpha",
            model="gemma3:12b",
            persona="Persona",
        ),
        "Omega",
        log_dir,
        logging.getLogger(__name__),
    )
    assert isinstance(player_llm, LLMPlayer)
    assert player_llm.model == "gemma3:12b"

    # Test unknown bot
    with pytest.raises(ValueError, match="Unknown trivial player bot name"):
        get_player(
            TrivialPlayerConfig(name="Alpha", bot_name="Unknown"),
            "Omega",
            log_dir,
            logging.getLogger(__name__),
        )


@pytest.mark.parametrize(
    ("explicit_base", "explicit_key", "env", "expected"),
    [
        (None, None, {}, (None, None)),
        (
            None,
            None,
            {
                "MAD_WORLD_BASE_URL": "https://mw.test/v1",
                "MAD_WORLD_API_KEY": "mw-key",
            },
            ("https://mw.test/v1", "mw-key"),
        ),
        (
            None,
            None,
            {
                "OPENAI_BASE_URL": "https://openai.test/v1",
                "OPENAI_API_KEY": "openai-key",
            },
            ("https://openai.test/v1", "openai-key"),
        ),
        (
            None,
            None,
            {
                "MAD_WORLD_BASE_URL": "https://mw.test/v1",
                "MAD_WORLD_API_KEY": "mw-key",
                "OPENAI_BASE_URL": "https://openai.test/v1",
                "OPENAI_API_KEY": "openai-key",
            },
            ("https://mw.test/v1", "mw-key"),
        ),
        (
            "https://explicit.test/v1",
            "explicit-key",
            {
                "MAD_WORLD_BASE_URL": "https://mw.test/v1",
                "MAD_WORLD_API_KEY": "mw-key",
                "OPENAI_BASE_URL": "https://openai.test/v1",
                "OPENAI_API_KEY": "openai-key",
            },
            ("https://explicit.test/v1", "explicit-key"),
        ),
    ],
)
def test_get_player_connection_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    explicit_base: str | None,
    explicit_key: str | None,
    env: dict[str, str],
    expected: tuple[str | None, str | None],
) -> None:
    for var in (
        "MAD_WORLD_BASE_URL",
        "MAD_WORLD_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    with patch("mad_world.__main__.OpenAIClient") as mock_client:
        get_player(
            LLMPlayerConfig(
                name="Alpha",
                model="gemma3:12b",
                base_url=explicit_base,
                api_key=explicit_key,
            ),
            "Omega",
            log_dir,
            logging.getLogger(__name__),
        )
    mock_client.assert_called_once_with(
        base_url=expected[0], api_key=expected[1]
    )


@pytest.mark.asyncio
@patch("mad_world.__main__.game_loop", new_callable=AsyncMock)
async def test_amain_success(mock_game_loop: AsyncMock, tmp_path: Path) -> None:
    # Mock game_loop return value
    mock_state = MagicMock()
    mock_state.current_round = 10
    mock_state.players = {}
    mock_state.model_dump_json.return_value = "{}"

    async def mock_game_loop_effect(
        rules: Any, players: Any, callbacks: Any
    ) -> Any:
        await execute_callbacks(callbacks, mock_state)
        return "Alpha", GameOverReason.ECONOMIC_VICTORY, mock_state

    mock_game_loop.side_effect = mock_game_loop_effect

    alpha_config = HumanPlayerConfig(name="Alpha")
    omega_config = HumanPlayerConfig(name="Omega")

    await amain(
        alpha_config,
        omega_config,
        log_dir=tmp_path,
        logger=logging.getLogger(__name__),
    )

    assert mock_game_loop.called
    assert (tmp_path / "game_state.json").exists()


@pytest.mark.asyncio
@patch("mad_world.__main__.game_loop", new_callable=AsyncMock)
@patch("mad_world.__main__.PromptSession")
async def test_amain_single_step(
    mock_prompt_session: MagicMock, mock_game_loop: AsyncMock, tmp_path: Path
) -> None:
    mock_state = MagicMock()
    mock_state.current_round = 10
    mock_state.players = {}
    mock_state.model_dump_json.return_value = "{}"

    async def mock_game_loop_effect(
        rules: Any, players: Any, callbacks: Any
    ) -> Any:
        await execute_callbacks(callbacks, mock_state)
        return "Alpha", GameOverReason.ECONOMIC_VICTORY, mock_state

    mock_game_loop.side_effect = mock_game_loop_effect

    mock_session_instance = AsyncMock()
    mock_prompt_session.return_value = mock_session_instance

    alpha_config = HumanPlayerConfig(name="Alpha")
    omega_config = HumanPlayerConfig(name="Omega")

    await amain(
        alpha_config,
        omega_config,
        log_dir=tmp_path,
        logger=logging.getLogger(__name__),
        single_step=True,
    )

    assert mock_game_loop.called
    assert mock_session_instance.prompt_async.called


@pytest.mark.asyncio
@patch("mad_world.__main__.PromptSession")
@patch("mad_world.__main__.KeyBindings")
async def test_single_step_callback(
    mock_key_bindings: MagicMock, mock_prompt_session: MagicMock
) -> None:
    mock_bindings_instance = MagicMock()
    mock_key_bindings.return_value = mock_bindings_instance

    mock_session_instance = AsyncMock()
    mock_prompt_session.return_value = mock_session_instance

    mock_state = MagicMock()

    def mock_add(key: str) -> Any:
        def decorator(func: Any) -> Any:
            # simulate calling the bound function
            mock_event = MagicMock()
            func(mock_event)
            assert mock_event.app.exit.called
            return func

        return decorator

    mock_bindings_instance.add.side_effect = mock_add

    await single_step_callback(mock_state)

    assert mock_bindings_instance.add.called
    assert mock_session_instance.prompt_async.called


@pytest.mark.asyncio
@patch("mad_world.__main__.game_loop", new_callable=AsyncMock)
@patch("anyio.Path.write_text", new_callable=AsyncMock)
async def test_amain_autosave_exception(
    mock_write: AsyncMock, mock_game_loop: AsyncMock, tmp_path: Path
) -> None:
    mock_state = MagicMock()
    mock_state.current_round = 10
    mock_state.players = {}
    mock_state.model_dump_json.return_value = "{}"

    mock_write.side_effect = OSError("Disk full")

    async def mock_game_loop_effect(
        rules: Any, players: Any, callbacks: Any
    ) -> Any:
        await execute_callbacks(callbacks, mock_state)
        return "Alpha", GameOverReason.ECONOMIC_VICTORY, mock_state

    mock_game_loop.side_effect = mock_game_loop_effect

    alpha_config = HumanPlayerConfig(name="Alpha")
    omega_config = HumanPlayerConfig(name="Omega")

    with patch.object(
        logging.getLogger(__name__), "exception", new_callable=MagicMock
    ) as log_except:
        await amain(
            alpha_config,
            omega_config,
            log_dir=tmp_path,
            logger=logging.getLogger(__name__),
        )
        assert log_except.called


@patch("mad_world.__main__.amain", new_callable=AsyncMock)
@patch("mad_world.__main__.shutil.rmtree")
def test_run_game_keyboard_interrupt(
    mock_rmtree: MagicMock,
    mock_amain: AsyncMock,
    tmp_path: Path,
) -> None:
    mock_amain.side_effect = KeyboardInterrupt()

    alpha_config = HumanPlayerConfig(name="Alpha")
    omega_config = HumanPlayerConfig(name="Omega")

    run_game(
        alpha_config,
        omega_config,
        log_dir=tmp_path,
    )

    assert mock_rmtree.called


@patch("mad_world.__main__.amain", new_callable=AsyncMock)
def test_run_game_defaults(mock_amain: AsyncMock, tmp_path: Path) -> None:
    run_game(
        log_dir=tmp_path,
    )
    assert mock_amain.called

    kwargs = mock_amain.call_args.kwargs
    alpha = kwargs["alpha_config"]
    omega = kwargs["omega_config"]

    assert isinstance(alpha, LLMPlayerConfig)
    assert isinstance(omega, LLMPlayerConfig)
    assert alpha.model == "gemma4:e4b"
    assert omega.model == "gemma4:e4b"
    assert alpha.persona is not None
    assert omega.persona is not None


@patch("mad_world.__main__.amain", new_callable=AsyncMock)
def test_run_game_custom(mock_amain: AsyncMock, tmp_path: Path) -> None:
    alpha = HumanPlayerConfig(name="Alpha")
    omega = TrivialPlayerConfig(name="Omega", bot_name="CrazyIvan")
    run_game(alpha=alpha, omega=omega, log_dir=tmp_path, verbosity="INFO")
    assert mock_amain.called


def test_cli_parsing(tmp_path: Path) -> None:
    argv = [
        "mad_world",
        "--alpha",
        (
            '{"class_path": "mad_world.config.HumanPlayerConfig",'
            ' "init_args": {"name": "HumAlpha"},'
            ' "prior_init_args": "discard"}'
        ),
        "--omega",
        (
            '{"class_path": "mad_world.config.TrivialPlayerConfig",'
            ' "init_args": {"name": "TrivOmega", "bot_name": "Pacifist"},'
            ' "prior_init_args": "discard"}'
        ),
        "--log_dir",
        str(tmp_path),
    ]
    with (
        patch("mad_world.__main__.amain", new_callable=AsyncMock) as mock_amain,
        patch("sys.argv", argv),
    ):
        main()
        assert mock_amain.called
        kwargs = mock_amain.call_args.kwargs
        alpha = kwargs["alpha_config"]
        omega = kwargs["omega_config"]

        assert isinstance(alpha, HumanPlayerConfig)
        assert alpha.name == "HumAlpha"
        assert isinstance(omega, TrivialPlayerConfig)
        assert omega.name == "TrivOmega"
        assert omega.bot_name == "Pacifist"


def test_cli_parsing_llm_connection(tmp_path: Path) -> None:
    argv = [
        "mad_world",
        "--alpha.name",
        "HumAlpha",
        "--alpha.model",
        "ModelA",
        "--alpha.base_url",
        "https://gw.test/v1",
        "--alpha.api_key",
        "cli-secret",
        "--omega.name",
        "TrivOmega",
        "--omega.model",
        "ModelB",
        "--log_dir",
        str(tmp_path),
    ]
    with (
        patch("mad_world.__main__.amain", new_callable=AsyncMock) as mock_amain,
        patch("sys.argv", argv),
    ):
        main()
        assert mock_amain.called
        alpha = mock_amain.call_args.kwargs["alpha_config"]
        assert isinstance(alpha, LLMPlayerConfig)
        assert alpha.base_url == "https://gw.test/v1"
        assert alpha.api_key == "cli-secret"


@pytest.mark.xfail(
    reason=(
        "jsonargparse < 5.0 retains prior init_args when switching class_path"
        " via bare class name"
    )
)
@pytest.mark.filterwarnings("ignore:Changing class_path")
def test_cli_parsing_terse(tmp_path: Path) -> None:
    argv = [
        "mad_world",
        "--alpha",
        "HumanPlayerConfig",
        "--alpha.name",
        "HumAlpha",
        "--omega",
        "TrivialPlayerConfig",
        "--omega.name",
        "TrivOmega",
        "--omega.bot_name",
        "Pacifist",
        "--log_dir",
        str(tmp_path),
    ]
    with (
        patch("mad_world.__main__.amain", new_callable=AsyncMock) as mock_amain,
        patch("sys.argv", argv),
    ):
        main()
        assert mock_amain.called
        kwargs = mock_amain.call_args.kwargs
        alpha = kwargs["alpha_config"]
        omega = kwargs["omega_config"]

        assert isinstance(alpha, HumanPlayerConfig)
        assert alpha.name == "HumAlpha"
        assert isinstance(omega, TrivialPlayerConfig)
        assert omega.name == "TrivOmega"
        assert omega.bot_name == "Pacifist"


@patch("mad_world.config.files")
def test_cli_parsing_uses_model_defaults(
    mock_files: MagicMock, tmp_path: Path
) -> None:
    argv = [
        "mad_world",
        "--alpha.kind",
        "llm",
        "--alpha.model",
        "not_my_model",
        "--alpha.params.temperature",
        "2.0",
        "--alpha.params.max_tokens=1234",
        "--omega.kind",
        "llm",
        "--omega.name",
        "Omega",
        "--omega.model",
        "my_model",
        "--omega.params.temperature",
        str(LLMParams().temperature),
        "--log_dir",
        str(tmp_path),
    ]
    _load_model_defaults.cache_clear()
    mock_files.return_value.joinpath.return_value.read_text.return_value = (
        '{"my_model": {    "temperature": -1.0,'
        '                 "context_size": 12345,'
        '                  "max_tokens": 4321,'
        '                 "top_p": 0.9 }}'
    )
    with (
        patch("mad_world.__main__.amain", new_callable=AsyncMock) as mock_amain,
        patch("sys.argv", argv),
    ):
        main()
        assert mock_amain.called
        kwargs = mock_amain.call_args.kwargs
        alpha = kwargs["alpha_config"]
        omega = kwargs["omega_config"]

        assert isinstance(alpha, LLMPlayerConfig)
        assert alpha.params == LLMParams(temperature=2.0, max_tokens=1234)
        assert isinstance(omega, LLMPlayerConfig)
        assert omega.name == "Omega"
        assert omega.params == LLMParams(
            # The explicit parameter option should override the
            # custom default, even though the explicit option matches
            # the universal default.
            temperature=LLMParams().temperature,
            # The rest, however, are unspecified, so they should use the
            # model-specific defaults.
            context_size=12345,
            max_tokens=4321,
            top_p=0.9,
        )


@patch("mad_world.config.files")
def test_cli_parsing_no_user_options(
    mock_files: MagicMock, tmp_path: Path
) -> None:
    """Tests for a previous regression where specifying *no* model parameters
    was interpreted as the caller of `with_model_defaults` passing None.
    """
    argv = [
        "mad_world",
        "--omega.kind",
        "llm",
        "--omega.model",
        "my_model",
        "--log_dir",
        str(tmp_path),
    ]
    _load_model_defaults.cache_clear()
    mock_files.return_value.joinpath.return_value.read_text.return_value = (
        '{"my_model": {    "temperature": -1.0,'
        '                 "context_size": 12345,'
        '                  "max_tokens": 4321,'
        '                 "top_p": 0.9 }}'
    )
    with (
        patch("mad_world.__main__.amain", new_callable=AsyncMock) as mock_amain,
        patch("sys.argv", argv),
    ):
        main()
        assert mock_amain.called
        kwargs = mock_amain.call_args.kwargs
        omega = kwargs["omega_config"]

        assert isinstance(omega, LLMPlayerConfig)
        assert omega.params == LLMParams(
            temperature=-1.0,
            context_size=12345,
            max_tokens=4321,
            top_p=0.9,
        )


def test_cli_parsing_invalid() -> None:
    argv_1 = [
        "mad_world",
        "--alpha",
        (
            '{"class_path": "mad_world.config.HumanPlayerConfig",'
            ' "init_args": {"name": "HumAlpha", "model": "gemma3:12b"},'
            ' "prior_init_args": "discard"}'
        ),
    ]
    with (
        patch("sys.argv", argv_1),
        pytest.raises((SystemExit, ArgumentError)),
    ):
        main()


def test_coerce_bool_response() -> None:
    assert coerce_bool_response("", default_val=True) is True
    assert coerce_bool_response("  \n", default_val=False) is False
    assert coerce_bool_response("n", default_val=True) is False
    assert coerce_bool_response("NO", default_val=True) is False
    assert coerce_bool_response("y", default_val=False) is True
    assert coerce_bool_response("YES", default_val=False) is True
    assert coerce_bool_response("YE", default_val=False) is True
    assert coerce_bool_response("invalid", default_val=True) is None


def test_get_explicitly_set_params() -> None:
    # Basic usage with =
    args = [
        "mad_world",
        "--alpha.params.temperature=0.5",
        "--alpha.params.max_tokens=1234",
    ]
    assert _get_explicitly_set_params(args, "alpha") == {
        "temperature",
        "max_tokens",
    }
    assert _get_explicitly_set_params(args, "omega") == set()

    # Mix of players
    args = [
        "--alpha.params.temperature=0.5",
        "--omega.params.context_size=1024",
    ]
    assert _get_explicitly_set_params(args, "alpha") == {"temperature"}
    assert _get_explicitly_set_params(args, "omega") == {"context_size"}

    # No relevant args
    assert _get_explicitly_set_params(["--alpha.name", "Foo"], "alpha") == set()

    # Edge case: Space instead of =
    args = ["--alpha.params.temperature", "0.5"]
    assert _get_explicitly_set_params(args, "alpha") == {"temperature"}

    # Edge case: No value at all
    args = ["--alpha.params.some_flag"]
    assert _get_explicitly_set_params(args, "alpha") == {"some_flag"}


@pytest.mark.asyncio
async def test_prompt_bool_once_success() -> None:
    session = AsyncMock()
    session.prompt_async.return_value = "yes"
    result = await prompt_bool_once("prompt", session, default_val=False)
    assert result is True


@pytest.mark.asyncio
async def test_prompt_bool_once_unrecognized() -> None:
    session = AsyncMock()
    session.prompt_async.return_value = "foo"
    result = await prompt_bool_once("prompt", session, default_val=False)
    assert result == "foo"


@pytest.mark.asyncio
async def test_prompt_bool_retry() -> None:
    patch_target = "mad_world.__main__.prompt_bool_once"
    with patch(patch_target, new_callable=AsyncMock) as mock_pbo:
        mock_pbo.side_effect = ["invalid", True]
        result = await prompt_bool("prompt", default_val=False)
        assert result is True
        assert mock_pbo.call_count == 2
