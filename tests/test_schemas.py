from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from schemas import ChatMessage, ModelConfig, Settings


def test_chat_message_valid() -> None:
    msg = ChatMessage(role="user", content="  ¿Qué es la entropía?  ")
    assert msg.role == "user"
    assert msg.content == "¿Qué es la entropía?"


def test_chat_message_rejects_empty_or_whitespace() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="   ")


def test_chat_message_rejects_invalid_role() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="admin", content="hola")  # type: ignore[arg-type]


def test_model_config_temperature_bounds() -> None:
    assert ModelConfig(temperature=0.0).temperature == 0.0
    assert ModelConfig(temperature=2.0).temperature == 2.0

    with pytest.raises(ValidationError):
        ModelConfig(temperature=-0.1)

    with pytest.raises(ValidationError):
        ModelConfig(temperature=2.1)


def test_model_config_max_tokens_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(max_tokens=0)

    with pytest.raises(ValidationError):
        ModelConfig(max_tokens=-50)


def test_settings_masks_secret_keys() -> None:
    settings = Settings(
        llm_provider="mock",
        openai_api_key=SecretStr("sk-secret-test-key"),
        anthropic_api_key=SecretStr("sk-ant-secret-test-key"),
    )
    assert "sk-secret-test-key" not in str(settings.openai_api_key)
    assert "sk-ant-secret-test-key" not in str(settings.anthropic_api_key)
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-secret-test-key"


def test_settings_normalizes_provider_case_and_whitespace() -> None:
    settings = Settings(llm_provider="  OpenAI  ")  # type: ignore[arg-type]
    assert settings.llm_provider == "openai"
