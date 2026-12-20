from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from mad_world.actions import (
    BaseAction,
    BiddingAction,
    ChatAction,
    InitialMessageAction,
    InvalidActionError,
    MessagingAction,
    OperationsAction,
)
from mad_world.config import LLMParams, LLMPlayerConfig
from mad_world.core import GameState, PlayerState
from mad_world.crises import StandoffCrisis
from mad_world.enums import GameOverReason, GamePhase
from mad_world.events import (
    ActionEvent,
    ChannelOpenedEvent,
    LoggedEvent,
    MessageEvent,
    PlayerActor,
    SystemActor,
)
from mad_world.llm_client import (
    Completion,
    LLMClient,
    ReasoningDelta,
    TextDelta,
)
from mad_world.llm_player import (
    ActionResponse,
    GrandStrategy,
    LLMPlayer,
    PlayerArchetype,
    create_persona_schema,
)
from mad_world.mandates import PacifistUtopiaMandate
from tests.conftest import TrivialMandate

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mad_world.rules import GameRules


class FakeClient:
    """In-test ``LLMClient`` implementation returning ``Completion`` objects."""

    def __init__(self, responses: list[Completion] | None = None) -> None:
        self.responses: list[Completion] = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.default_response = Completion(
            content="",
            prompt_tokens=0,
            completion_tokens=0,
            finish_reason="stop",
        )

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def reset(self) -> None:
        self.calls.clear()
        self.responses.clear()

    def set_content(
        self,
        content: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        finish_reason: str | None = "stop",
    ) -> None:
        self.default_response = Completion(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
        )

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        schema: str | None = None,
        params: LLMParams,
    ) -> Completion:
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "schema": schema,
                "params": params,
            }
        )
        if self.responses:
            return self.responses.pop(0)
        return self.default_response

    def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        params: LLMParams,
    ) -> AsyncIterator[TextDelta | ReasoningDelta]:
        raise NotImplementedError


@pytest.fixture
def mock_logger() -> logging.Logger:
    return logging.getLogger("test_logger")


def test_format_mandates_empty() -> None:
    player = PlayerState(name="Alpha", gdp=42, influence=3, mandates=[])
    formatted = LLMPlayer.format_mandates(player)
    assert formatted == ""


def test_format_mandates_non_empty() -> None:
    player = PlayerState(
        name="Alpha", gdp=42, influence=3, mandates=[TrivialMandate()]
    )
    formatted = LLMPlayer.format_mandates(player)
    assert "Your Secret Mandates:\n" in formatted
    assert (
        "- Trivial Mandate Title: Trivial Mandate Description.\n" in formatted
    )


@pytest.fixture
def player_config() -> LLMPlayerConfig:
    params = LLMParams(
        max_tokens=100,
        context_size=200,
        temperature=0.7,
        top_p=0.9,
    )
    return LLMPlayerConfig(
        name="Alpha",
        persona="TestPersona",
        model="test-model",
        params=params,
        base_url="https://gw.test/v1",
        api_key="test-secret-key",
    )


def test_llm_player_init(
    player_config: LLMPlayerConfig, mock_logger: Any
) -> None:
    fake_client: LLMClient = FakeClient()
    player = LLMPlayer(
        config=player_config,
        opponent_name="Omega",
        client=fake_client,
        logger=mock_logger,
    )
    assert player.name == "Alpha"
    assert player.opponent_name == "Omega"
    assert player.persona == "TestPersona"
    assert player.model == "test-model"
    assert player.client is fake_client
    assert player.params == player_config.params
    assert player.logger == mock_logger


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def test_player(
    player_config: LLMPlayerConfig,
    fake_client: FakeClient,
    mock_logger: Any,
) -> LLMPlayer:
    return LLMPlayer(
        config=player_config,
        opponent_name="Opponent",
        client=fake_client,
        logger=mock_logger,
    )


@pytest.mark.asyncio
async def test_elaborate_persona(
    test_player: LLMPlayer, fake_client: FakeClient
) -> None:

    test_player.persona = "Earnest Pacifist"
    fake_client.set_content(
        json.dumps(
            {
                "00_persona_seed": "Earnest Pacifist",
                "01_character_description": "He is a detailed pacifist.",
                "02_character_instructions": "Do things pacifistly.",
                "03_archetype": PlayerArchetype.PRESERVATIONIST.value,
                "99_name": "General Pacifisto",
            }
        )
    )
    await test_player.elaborate_persona()
    assert fake_client.call_count == 1
    assert fake_client.calls[0]["messages"][0]["role"] == "user"
    assert "He is a detailed pacifist." in test_player.persona
    assert "General Pacifisto" in test_player.persona
    assert test_player.character_description == "He is a detailed pacifist."

    # Test JSON parse error recovery (should just ignore and not crash)
    test_player.persona = "Earnest Pacifist"
    fake_client.reset()
    fake_client.set_content("Invalid JSON")
    await test_player.elaborate_persona()
    assert fake_client.call_count == 3
    # Persona remains unelaborated
    assert test_player.persona == "Earnest Pacifist"

    # Test when already elaborated
    fake_client.reset()
    test_player.persona = "Already\n\nElaborated"
    await test_player.elaborate_persona()
    assert fake_client.call_count == 0

    # Test when None
    fake_client.reset()
    test_player.persona = None
    await test_player.elaborate_persona()
    assert fake_client.call_count == 0


def test_elaborated_persona_schema_type() -> None:
    schema_type = create_persona_schema("Big Dummy")
    schema = schema_type.model_json_schema()

    assert schema["properties"]["persona_seed"]["const"] == "Big Dummy"

    base_args: dict[str, Any] = {
        "character_description": "",
        "character_instructions": "",
        "archetype": PlayerArchetype.SORE_LOSER,
        "name": "General Truly N. Competent",
    }

    with pytest.raises(ValidationError, match="Expected persona_seed"):
        schema_type(persona_seed="not good!", **base_args)

    valid = schema_type(persona_seed="Big Dummy", **base_args)

    dict_val = valid.model_dump()
    dict_val["persona_seed"] = "invalid"
    with pytest.raises(ValidationError, match="Expected persona_seed"):
        schema_type.model_validate_json(json.dumps(dict_val))


@pytest.mark.asyncio
async def test_get_description(
    test_player: LLMPlayer, fake_client: FakeClient
) -> None:
    # Test when persona is trivial and not yet elaborated
    test_player.persona = "Earnest Pacifist"
    test_player.character_description = None
    fake_client.set_content(
        json.dumps(
            {
                "00_persona_seed": "Earnest Pacifist",
                "01_character_description": "A calm pacifist.",
                "02_character_instructions": "Be calm.",
                "03_archetype": PlayerArchetype.PRESERVATIONIST.value,
                "99_name": "General Peace",
            }
        )
    )
    desc = await test_player.get_description()
    assert "A calm pacifist." in desc
    assert test_player.character_description == "A calm pacifist."
    assert fake_client.call_count == 1

    # Test when persona is already elaborated (character_description is set)
    fake_client.reset()
    desc = await test_player.get_description()
    assert "A calm pacifist." in desc
    assert fake_client.call_count == 0

    # Test when persona is not trivial
    fake_client.reset()
    test_player.persona = "Already\nElaborated"
    test_player.character_description = None
    desc = await test_player.get_description()
    assert desc == "Already\nElaborated"
    assert fake_client.call_count == 0

    # Test when persona is None
    fake_client.reset()
    test_player.persona = None
    test_player.character_description = None
    desc = await test_player.get_description()
    assert "A secretive leader about which" in desc
    assert fake_client.call_count == 0


@pytest.mark.asyncio
async def test_start_game_elaborates_persona_if_needed(
    player_config: LLMPlayerConfig,
    mock_logger: Any,
    tmp_path: Any,
    stable_rules: GameRules,
) -> None:
    fake_client = FakeClient()
    fake_client.set_content(
        json.dumps(
            {
                "00_persona_seed": "Earnest Pacifist",
                "01_character_description": "A calm pacifist.",
                "02_character_instructions": "Be calm.",
                "03_archetype": PlayerArchetype.PRESERVATIONIST.value,
                "99_name": "General Peace",
            }
        )
    )
    player = LLMPlayer(
        config=player_config,
        opponent_name="Opponent",
        log_dir=None,
        client=fake_client,
        logger=mock_logger,
    )
    player.persona = "Earnest Pacifist"
    player.character_description = None
    mock_game = MagicMock(spec=GameState)
    opponent_mock = MagicMock()
    opponent_mock.description = None
    mock_game.players = {"Alpha": MagicMock(), "Opponent": opponent_mock}
    mock_game.rules = stable_rules

    await player.start_game(mock_game)
    assert fake_client.call_count == 1
    assert player.character_description is not None
    assert "A calm pacifist." in player.character_description


@pytest.mark.asyncio
async def test_start_game(
    player_config: LLMPlayerConfig,
    mock_logger: Any,
    tmp_path: Any,
    stable_rules: GameRules,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="test_logger")
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    player = LLMPlayer(
        config=player_config,
        opponent_name="Opponent",
        log_dir=log_dir,
        client=FakeClient(),
        logger=mock_logger,
    )

    stable_rules.max_clock_state = 24
    stable_rules.allowed_bids = [0, 1, 2]
    stable_rules.allowed_operations = {}

    mock_game = MagicMock(spec=GameState)
    opponent_mock = MagicMock()
    opponent_mock.description = "A strong opponent."
    mock_game.players = {"Alpha": MagicMock(), "Opponent": opponent_mock}
    mock_game.rules = stable_rules

    await player.start_game(mock_game)

    assert len(player.messages) == 1
    assert player.messages[0]["role"] == "system"
    assert "Superpower Alpha" in player.messages[0]["content"]
    assert "Opponent" in player.messages[0]["content"]
    assert "TestPersona" in player.messages[0]["content"]

    # Check log files
    settings_file = log_dir / "Alpha.model-settings.json"
    assert settings_file.exists()
    assert "test-secret-key" not in settings_file.read_text()
    assert "test-secret-key" not in caplog.text

    schemas_file = log_dir / "Alpha.schemas.json.gz"
    assert schemas_file.exists()

    # Test start_game without log_base
    player_no_log = LLMPlayer(
        config=player_config,
        opponent_name="Opponent",
        log_dir=None,
        client=FakeClient(),
        logger=mock_logger,
    )
    await player_no_log.start_game(mock_game)


@pytest.mark.asyncio
async def test_retry_action_success(
    test_player: LLMPlayer, fake_client: FakeClient, basic_game: GameState
) -> None:

    class DummyAction(BaseAction):
        def validate_semantics(self, game: GameState, player_name: str) -> None:
            pass

    class DummyResponse(ActionResponse[DummyAction]): ...

    fake_client.set_content(
        json.dumps({"chain_of_thought": ["thought"], "action": {}}),
        prompt_tokens=10,
        completion_tokens=10,
    )

    test_player.messages = []

    response = await test_player.retry_action(DummyResponse, basic_game)
    assert response is not None
    assert isinstance(response.action, DummyAction)


@pytest.mark.asyncio
async def test_retry_action_validation_error(
    test_player: LLMPlayer, fake_client: FakeClient, basic_game: GameState
) -> None:

    class DummyAction(BaseAction):
        def validate_semantics(self, game: GameState, player_name: str) -> None:
            pass

    class DummyResponse(ActionResponse[DummyAction]): ...

    # Missing required 'action' field triggers ValidationError
    fake_client.set_content(json.dumps({"chain_of_thought": ["thought"]}))

    test_player.messages = []

    response = await test_player.retry_action(
        DummyResponse, basic_game, retries=2
    )
    assert response is None
    assert fake_client.call_count == 2

    # System errors added to history
    assert len(test_player.messages) == 2
    assert test_player.messages[0]["role"] == "system"
    assert "SYSTEM ERROR" in test_player.messages[0]["content"]


@pytest.mark.asyncio
async def test_retry_action_semantic_error(
    test_player: LLMPlayer, fake_client: FakeClient, basic_game: GameState
) -> None:

    class DummyAction(BaseAction):
        def validate_semantics(self, game: GameState, player_name: str) -> None:
            raise InvalidActionError("Test semantics failed")  # noqa: TRY003

    class DummyResponse(ActionResponse[DummyAction]): ...

    fake_client.set_content(
        json.dumps({"chain_of_thought": ["thought"], "action": {}})
    )

    test_player.messages = []

    response = await test_player.retry_action(
        DummyResponse, basic_game, retries=2
    )
    assert response is None
    assert fake_client.call_count == 2

    assert len(test_player.messages) == 2
    assert test_player.messages[0]["role"] == "system"
    assert "SYSTEM ERROR" in test_player.messages[0]["content"]
    assert "Test semantics failed" in test_player.messages[0]["content"]


@pytest.mark.asyncio
async def test_check_and_compress(
    test_player: LLMPlayer, fake_client: FakeClient, basic_game: GameState
) -> None:
    # Force compression
    test_player.compression_threshold = 0.5
    test_player.params.context_size = 100

    completion = Completion(
        content="{}",
        prompt_tokens=60,
        completion_tokens=10,
        finish_reason="stop",
    )

    test_player.messages = [
        {"role": "system", "content": "original system"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]

    # Mock compression completion response
    fake_client.set_content("summarized history")

    await test_player._check_and_compress(completion, basic_game)

    assert fake_client.call_count == 1
    assert fake_client.calls[0]["schema"] is None

    assert len(test_player.messages) == 2
    assert test_player.messages[0]["content"] == "original system"
    assert "summarized history" in test_player.messages[1]["content"]

    # Test fallback when compression fails (returns empty string)
    test_player.messages = [
        {"role": "system", "content": "original system"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]
    fake_client.set_content("")
    await test_player._check_and_compress(completion, basic_game)
    assert "Oops!" in test_player.messages[1]["content"]
    assert fake_client.call_count == 2


@pytest.mark.asyncio
async def test_check_and_compress_no_compression(
    test_player: LLMPlayer, fake_client: FakeClient, basic_game: GameState
) -> None:
    test_player.compression_threshold = 0.9
    test_player.params.context_size = 100

    completion = Completion(
        content="{}",
        prompt_tokens=10,
        completion_tokens=10,
        finish_reason="stop",
    )

    await test_player._check_and_compress(completion, basic_game)

    assert fake_client.call_count == 0


def test_first_strike_warning(test_player: Any, basic_game: GameState) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"

    # Set to tied
    basic_game.players["Alpha"].gdp = 10
    basic_game.players["Omega"].gdp = 10
    assert not test_player.first_strike_warning(basic_game)

    # Set to ahead
    basic_game.players["Alpha"].gdp = 25
    assert bool(test_player.first_strike_warning(basic_game))

    # Set to behind
    basic_game.players["Alpha"].gdp = 10
    basic_game.players["Omega"].gdp = 25
    assert bool(test_player.first_strike_warning(basic_game))


def test_game_ending_warning(test_player: Any, basic_game: GameState) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"
    basic_game.rules.round_count = 10

    # test early game
    basic_game.current_round = 2
    assert not test_player.game_ending_warning(basic_game)

    # test late game, winning
    basic_game.current_round = 9
    basic_game.players["Alpha"].gdp = 100
    assert bool(test_player.game_ending_warning(basic_game))

    # test late game, losing
    basic_game.players["Alpha"].gdp = 10
    basic_game.players["Omega"].gdp = 100
    assert bool(test_player.game_ending_warning(basic_game))

    # late game, but tied
    basic_game.players["Alpha"].gdp = 10
    basic_game.players["Omega"].gdp = 10
    assert not test_player.game_ending_warning(basic_game)


def test_game_ending_warning_does_not_mutate_game(
    test_player: Any, basic_game: GameState
) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"
    basic_game.rules.round_count = 10
    basic_game.current_round = 9
    basic_game.players["Alpha"].gdp = 100

    mandate = PacifistUtopiaMandate()
    basic_game.players["Alpha"].mandates.append(mandate)

    assert len(basic_game.players["Alpha"].completed_mandates) == 0
    test_player.game_ending_warning(basic_game)
    assert len(basic_game.players["Alpha"].completed_mandates) == 0


def test_doomsday_warning(test_player: Any, basic_game: GameState) -> None:
    assert not test_player.doomsday_warning(basic_game)

    mock_rules = MagicMock()
    mock_rules.max_clock_state = 24
    mock_rules.get_doomsday_bids.return_value = ([(1, 2)], [(3,)])

    mock_game = MagicMock()
    mock_game.rules = mock_rules

    # Test boundary condition and multiple states
    for clock_val, expected in [
        (24, "WARNING: "),
        (22, "WARNING: "),
        (12, "NOTE: "),
    ]:
        mock_game.doomsday_clock = clock_val
        assert expected in test_player.doomsday_warning(mock_game)


def test_escalation_debt(test_player: Any, basic_game: GameState) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"

    # No debt
    assert not test_player.escalation_debt(basic_game)

    # High debt difference
    # The debt calculation divides by max_clock_state / 6.
    # With a max_clock_state of 24, diff must be >= 4.
    # Let's add multiple clock_delta events to build up debt

    for _ in range(10):
        basic_game.event_log.append(
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING,
                event=ActionEvent(
                    actor=PlayerActor(name="Alpha"),
                    description="Alpha bid high",
                    clock_delta=1,
                ),
            )
        )
        basic_game.escalation_track.append(PlayerActor(name="Alpha"))

    assert bool(test_player.escalation_debt(basic_game))


def test_format_game_state(test_player: Any, basic_game: GameState) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"

    state_str = test_player.format_game_state(basic_game)

    # We just want to ensure it formats effectively without crashing
    # and returns a valid non-empty string state
    assert isinstance(state_str, str)
    assert bool(state_str)


def test_format_ongoing_effects_empty(
    test_player: Any, basic_game: GameState
) -> None:
    basic_game.active_effects = []
    result = test_player.format_ongoing_effects(basic_game)
    assert result == ""


def test_format_ongoing_effects_with_effects(
    test_player: Any, basic_game: GameState
) -> None:
    mock_effect_1 = MagicMock()
    mock_effect_1.title = "Effect 1"
    mock_effect_1.mechanics = "Does a thing"
    mock_effect_1.end_round = 3

    mock_effect_2 = MagicMock()
    mock_effect_2.title = "Effect 2"
    mock_effect_2.mechanics = "Does another thing"
    mock_effect_2.end_round = 5

    basic_game.active_effects = [mock_effect_1, mock_effect_2]

    result = test_player.format_ongoing_effects(basic_game)

    expected = (
        "Ongoing Effects:\n"
        " - Effect 1:\n"
        "   Does a thing\n"
        "   Ongoing until the start of round 3\n"
        "\n"
        " - Effect 2:\n"
        "   Does another thing\n"
        "   Ongoing until the start of round 5\n"
        "\n"
    )
    assert result == expected


@pytest.mark.asyncio
async def test_chat_subsequent_message(
    test_player: Any, basic_game: GameState
) -> None:
    test_player.retry_action = AsyncMock()
    basic_game.rules.max_messages_per_channel = 6

    mock_response = MagicMock()
    mock_response.action = ChatAction(chat_message="test", end_channel=False)
    test_player.retry_action.return_value = mock_response

    # remaining_messages < msg_limit
    action = await test_player.chat(basic_game, remaining_messages=5)

    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    # Prompt shouldn't include the "Both you and your
    # opponent just sent..." message
    last_prompt = test_player.messages[-1]["content"]
    assert "Both you and your opponent just sent" not in last_prompt

    # Test fallback
    test_player.retry_action.return_value = None
    action = await test_player.chat(basic_game, remaining_messages=5)
    assert isinstance(action, ChatAction)
    assert action.end_channel is True


@pytest.mark.asyncio
async def test_chat_first_speaker_first_message(
    test_player: Any, basic_game: GameState
) -> None:
    test_player.retry_action = AsyncMock()
    basic_game.rules.max_messages_per_channel = 6

    mock_response = MagicMock()
    mock_response.action = ChatAction(chat_message="test", end_channel=False)
    test_player.retry_action.return_value = mock_response

    # Add a ChannelOpenedEvent and some broadcast messages
    basic_game.event_log.extend(
        [
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING_MESSAGING,
                event=MessageEvent(
                    actor=PlayerActor(name="Opponent"),
                    description="",
                    message="Hi",
                    channel_message=False,
                ),
            ),
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING_MESSAGING,
                event=MessageEvent(
                    actor=PlayerActor(name="Alpha"),
                    description="",
                    message="Hello",
                    channel_message=False,
                ),
            ),
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING_MESSAGING,
                event=ChannelOpenedEvent(
                    actor=SystemActor(), description="", initiator=None
                ),
            ),
        ]
    )

    # remaining_messages at limit
    action = await test_player.chat(basic_game, remaining_messages=6)

    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    last_prompt = test_player.messages[-1]["content"]
    assert "Both you and your opponent just sent" in last_prompt
    assert "Now that the direct channel is open" in last_prompt


@pytest.mark.asyncio
async def test_chat_second_speaker_first_message(
    test_player: Any, basic_game: GameState
) -> None:
    test_player.retry_action = AsyncMock()
    basic_game.rules.max_messages_per_channel = 6

    mock_response = MagicMock()
    mock_response.action = ChatAction(chat_message="test", end_channel=False)
    test_player.retry_action.return_value = mock_response

    # Add a ChannelOpenedEvent, broadcast messages, and one channel message
    basic_game.event_log.extend(
        [
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING_MESSAGING,
                event=MessageEvent(
                    actor=PlayerActor(name="Opponent"),
                    description="",
                    message="Hi",
                    channel_message=False,
                ),
            ),
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING_MESSAGING,
                event=MessageEvent(
                    actor=PlayerActor(name="Alpha"),
                    description="",
                    message="Hello",
                    channel_message=False,
                ),
            ),
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING_MESSAGING,
                event=ChannelOpenedEvent(
                    actor=SystemActor(), description="", initiator=None
                ),
            ),
            LoggedEvent(
                round=1,
                phase=GamePhase.BIDDING_MESSAGING,
                event=MessageEvent(
                    actor=PlayerActor(name="Opponent"),
                    description="",
                    message="First channel message",
                    channel_message=True,
                ),
            ),
        ]
    )

    # remaining_messages at limit
    action = await test_player.chat(basic_game, remaining_messages=6)

    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    last_prompt = test_player.messages[-1]["content"]
    assert "Both you and your opponent just sent" in last_prompt
    assert "Now that the direct channel is open" not in last_prompt


@pytest.mark.asyncio
async def test_initial_message(test_player: Any, basic_game: GameState) -> None:
    test_player.retry_action = AsyncMock()

    mock_response = MagicMock()
    mock_response.grand_strategy = MagicMock()
    mock_response.action = InitialMessageAction(opening_statement="")
    test_player.retry_action.return_value = mock_response

    action = await test_player.initial_message(basic_game)

    assert test_player.retry_action.call_count == 1
    assert test_player.grand_strategy == mock_response.grand_strategy
    assert action == mock_response.action

    test_player.retry_action.return_value = None
    action = await test_player.initial_message(basic_game)
    assert isinstance(action, InitialMessageAction)


@pytest.mark.asyncio
async def test_message(test_player: Any, basic_game: GameState) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"
    test_player.retry_action = AsyncMock()

    mock_response = MagicMock()
    mock_response.action = MessagingAction()
    test_player.retry_action.return_value = mock_response

    basic_game.current_phase = GamePhase.BIDDING_MESSAGING
    action = await test_player.message(basic_game)
    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    basic_game.current_phase = GamePhase.OPERATIONS_MESSAGING
    action = await test_player.message(basic_game)
    assert test_player.retry_action.call_count == 2
    assert action == mock_response.action

    test_player.retry_action.return_value = None
    action = await test_player.message(basic_game)
    assert isinstance(action, MessagingAction)


@pytest.mark.asyncio
async def test_crisis_message(test_player: Any, basic_game: GameState) -> None:
    test_player.retry_action = AsyncMock()

    mock_response = MagicMock()
    mock_response.action = MessagingAction()
    test_player.retry_action.return_value = mock_response

    crisis = StandoffCrisis()
    with patch.object(StandoffCrisis, "additional_prompt", "Custom Prompt!"):
        action = await test_player.crisis_message(basic_game, crisis)
    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    test_player.retry_action.return_value = None
    action = await test_player.crisis_message(basic_game, crisis)
    assert isinstance(action, MessagingAction)


@pytest.mark.asyncio
async def test_bid(test_player: Any, basic_game: GameState) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"
    test_player.retry_action = AsyncMock()

    mock_response = MagicMock()
    mock_response.action = BiddingAction(bid=2)
    test_player.retry_action.return_value = mock_response

    action = await test_player.bid(basic_game)
    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    test_player.retry_action.return_value = None
    action = await test_player.bid(basic_game)
    assert isinstance(action, BiddingAction)
    assert action.bid == 1


@pytest.mark.asyncio
async def test_operations(test_player: Any, basic_game: GameState) -> None:
    test_player.name = "Alpha"
    test_player.opponent_name = "Omega"
    test_player.retry_action = AsyncMock()

    mock_response = MagicMock()
    mock_response.action = OperationsAction(operations=["op1"])
    test_player.retry_action.return_value = mock_response

    action = await test_player.operations(basic_game)
    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    test_player.retry_action.return_value = None
    action = await test_player.operations(basic_game)
    assert isinstance(action, OperationsAction)
    assert action.operations == []


@pytest.mark.asyncio
async def test_crisis(test_player: Any, basic_game: GameState) -> None:
    test_player.retry_action = AsyncMock()

    mock_response = MagicMock()
    mock_response.action = BiddingAction(bid=2)
    test_player.retry_action.return_value = mock_response

    crisis = StandoffCrisis()
    with patch.object(StandoffCrisis, "additional_prompt", "Custom Prompt!"):
        action = await test_player.crisis(basic_game, crisis)
    assert test_player.retry_action.call_count == 1
    assert action == mock_response.action

    test_player.retry_action.return_value = None
    action = await test_player.crisis(basic_game, crisis)
    assert isinstance(action, BaseAction)


@pytest.mark.asyncio
async def test_game_over(
    test_player: LLMPlayer,
    fake_client: FakeClient,
    basic_game: GameState,
    tmp_path: Any,
) -> None:
    test_player.log_base = tmp_path / "test_player"
    fake_client.set_content("AAR Output")

    await test_player.game_over(
        basic_game, test_player.name, GameOverReason.ECONOMIC_VICTORY
    )
    assert fake_client.call_count == 1
    assert fake_client.calls[0]["schema"] is None
    assert "AAR Output" in test_player.messages[-1]["content"]

    fake_client.reset()
    await test_player.game_over(
        basic_game, "Opponent", GameOverReason.WORLD_DESTROYED
    )
    assert fake_client.call_count == 1

    assert test_player.log_base.with_suffix(".messages.gz").exists()

    test_player.log_base = None
    await test_player.game_over(
        basic_game, "Opponent", GameOverReason.WORLD_DESTROYED
    )


def test_my_strategy(test_player: Any) -> None:
    assert test_player.my_strategy() == ""

    test_player.grand_strategy = GrandStrategy(
        prohibited_actions=[],
        core_loop="loop",
        clock_management="clock",
        contingency_plan="plan",
    )

    strategy_text = test_player.my_strategy()
    assert "loop" in strategy_text
    assert "clock" in strategy_text

    strategy_text_compressed = test_player.my_strategy(for_compression=True)
    assert "original grand strategy" in strategy_text_compressed


@pytest.mark.asyncio
async def test_used_channels(test_player: Any, basic_game: GameState) -> None:
    basic_game.rules.max_channels_per_game = 0
    assert "You have used your quota" in test_player.format_channel_prompt(
        basic_game
    )
