"""Tests for the mad_world.config module."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from mad_world.config import (
    HumanPlayerConfig,
    LLMPlayerConfig,
    TrivialPlayerConfig,
    _load_model_defaults,
    resolve_connection,
)

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture
def llm_config() -> LLMPlayerConfig:
    return LLMPlayerConfig(name="name", persona="persona", model="model")


@pytest.fixture
def human_config() -> HumanPlayerConfig:
    return HumanPlayerConfig(name="da human guy")


@pytest.fixture
def trivial_config() -> TrivialPlayerConfig:
    return TrivialPlayerConfig(name="robot", bot_name="CrazyIvan")


def test_llm_player_config_summary(llm_config: LLMPlayerConfig) -> None:
    assert llm_config.summarize() == "name - persona (model)"
    assert llm_config.file_name() == "name-persona-model"


def test_llm_player_config_api_key_not_exposed() -> None:
    config = LLMPlayerConfig(
        name="name",
        persona="persona",
        model="model",
        api_key="super-secret-key",
    )
    assert "super-secret-key" not in config.summarize()
    assert "super-secret-key" not in config.file_name()
    assert "super-secret-key" not in repr(config)


@pytest.mark.parametrize(
    ("base_source", "key_source"),
    [
        (base_source, key_source)
        for base_source in ("explicit", "mad_world", "openai", "none")
        for key_source in ("explicit", "mad_world", "openai", "none")
    ],
)
def test_resolve_connection_precedence(
    monkeypatch: pytest.MonkeyPatch,
    base_source: str,
    key_source: str,
) -> None:
    def configure(
        source: str,
        *,
        mad_world_var: str,
        openai_var: str,
        prefix: str,
    ) -> str | None:
        if source in ("mad_world", "explicit"):
            monkeypatch.setenv(mad_world_var, f"mw-{prefix}")
        else:
            monkeypatch.delenv(mad_world_var, raising=False)
        if source in ("openai", "explicit"):
            monkeypatch.setenv(openai_var, f"oai-{prefix}")
        else:
            monkeypatch.delenv(openai_var, raising=False)
        return f"explicit-{prefix}" if source == "explicit" else None

    explicit_base = configure(
        base_source,
        mad_world_var="MAD_WORLD_BASE_URL",
        openai_var="OPENAI_BASE_URL",
        prefix="url",
    )
    explicit_key = configure(
        key_source,
        mad_world_var="MAD_WORLD_API_KEY",
        openai_var="OPENAI_API_KEY",
        prefix="key",
    )

    expected_base = {
        "explicit": "explicit-url",
        "mad_world": "mw-url",
        "openai": "oai-url",
        "none": None,
    }[base_source]
    expected_key = {
        "explicit": "explicit-key",
        "mad_world": "mw-key",
        "openai": "oai-key",
        "none": None,
    }[key_source]
    assert resolve_connection(explicit_base, explicit_key) == (
        expected_base,
        expected_key,
    )


@pytest.mark.parametrize(
    ("explicit", "env", "expected"),
    [
        (
            ("", ""),
            {
                "MAD_WORLD_BASE_URL": "https://mw.test/v1",
                "MAD_WORLD_API_KEY": "mw-key",
                "OPENAI_BASE_URL": "https://openai.test/v1",
                "OPENAI_API_KEY": "openai-key",
            },
            ("https://mw.test/v1", "mw-key"),
        ),
        (
            ("https://explicit.test/v1", "explicit-key"),
            {
                "MAD_WORLD_BASE_URL": "",
                "MAD_WORLD_API_KEY": "",
                "OPENAI_BASE_URL": "https://openai.test/v1",
                "OPENAI_API_KEY": "openai-key",
            },
            ("https://explicit.test/v1", "explicit-key"),
        ),
        (
            ("", ""),
            {
                "MAD_WORLD_BASE_URL": "",
                "MAD_WORLD_API_KEY": "",
                "OPENAI_BASE_URL": "https://openai.test/v1",
                "OPENAI_API_KEY": "openai-key",
            },
            ("https://openai.test/v1", "openai-key"),
        ),
    ],
)
def test_resolve_connection_treats_empty_values_as_unset(
    monkeypatch: pytest.MonkeyPatch,
    explicit: tuple[str, str],
    env: dict[str, str],
    expected: tuple[str, str],
) -> None:
    for var, value in env.items():
        monkeypatch.setenv(var, value)

    assert resolve_connection(*explicit) == expected


def test_human_player_config_summary(human_config: HumanPlayerConfig) -> None:
    assert human_config.summarize() == "da human guy (Human)"
    assert human_config.file_name() == "da human guy-Human"


def test_trivial_player_config_summary(
    trivial_config: TrivialPlayerConfig,
) -> None:
    assert trivial_config.summarize() == "robot (CrazyIvan bot)"
    assert trivial_config.file_name() == "robot-Bot-CrazyIvan"


@pytest.fixture(autouse=True)
def model_defaults_cache_cleanup() -> Generator[None, None, None]:
    """Fixture that ensures the model defaults cache is
    reloaded before each test in this file."""
    _load_model_defaults.cache_clear()
    yield
    _load_model_defaults.cache_clear()


def test_load_model_defaults_file_not_found() -> None:
    with patch("mad_world.config.files") as mock_files:
        mock_files.return_value.joinpath.return_value.read_text.side_effect = (
            FileNotFoundError
        )
        assert _load_model_defaults() == {}


@patch("mad_world.config.files")
def test_load_model_defaults_json_decode_error(mock_files: MagicMock) -> None:
    mock_files.return_value.joinpath.return_value.read_text.side_effect = (
        json.JSONDecodeError("msg", "doc", 0)
    )
    with pytest.raises(json.JSONDecodeError):
        _load_model_defaults()


@patch("mad_world.config.files")
def test_load_model_defaults_not_dict(mock_files: MagicMock) -> None:
    mock_files.return_value.joinpath.return_value.read_text.return_value = "[]"
    with pytest.raises(ValidationError):
        _load_model_defaults()


def test_llm_player_config_no_defaults() -> None:
    config = LLMPlayerConfig(
        name="name", model="unknown_model"
    ).with_model_defaults()
    assert config.params.temperature == 0.8
    assert config.params.top_p == 1.0
    assert config.params.max_tokens == 2**13
    assert config.params.context_size == 2**15


@patch("mad_world.config.files")
def test_llm_player_config_custom_defaults(mock_files: MagicMock) -> None:
    mock_files.return_value.joinpath.return_value.read_text.return_value = (
        '{"my_model": {"temperature":-1.0}}'
    )
    config = LLMPlayerConfig(
        name="name", model="my_model"
    ).with_model_defaults()
    assert config.params.temperature == -1.0
    assert config.params.top_p == 1.0
    assert config.params.max_tokens == 2**13
    assert config.params.context_size == 2**15


@patch("mad_world.config.files")
def test_load_model_defaults_invalid_schema(mock_files: MagicMock) -> None:
    mock_files.return_value.joinpath.return_value.read_text.return_value = (
        '{"gemma": {"temperature": "not a float"}}'
    )
    with pytest.raises(ValidationError):
        _load_model_defaults()


def test_config_gemma_defaults() -> None:
    config = LLMPlayerConfig(
        name="name", model="gemma4:e4b"
    ).with_model_defaults()
    assert config.params.temperature == 0.8
    assert config.params.top_p == 1.0
    assert config.params.max_tokens == 2**13
    assert config.params.context_size == 131072
