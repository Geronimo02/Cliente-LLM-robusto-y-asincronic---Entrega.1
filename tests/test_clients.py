from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import anthropic
try:
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx  # type: ignore[no-redef]
import openai
import pytest
from pydantic import SecretStr

from clients import AnthropicClient, MockLLMClient, OpenAIClient
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig, Settings


def _make_fake_response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", "https://api.example.com/v1/test")
    return httpx.Response(status_code=status_code, request=request)


async def test_manager_switches_providers_from_settings() -> None:
    settings = Settings(
        llm_provider="mock",
        openai_api_key=SecretStr("sk-test"),
        anthropic_api_key=SecretStr("sk-ant-test"),
    )

    mock_mgr = AsyncLLMManager(settings=settings)
    assert isinstance(mock_mgr.client, MockLLMClient)

    openai_mgr = AsyncLLMManager(provider="openai", settings=settings)
    assert isinstance(openai_mgr.client, OpenAIClient)
    await openai_mgr.aclose()

    anthropic_mgr = AsyncLLMManager(provider="anthropic", settings=settings)
    assert isinstance(anthropic_mgr.client, AnthropicClient)
    await anthropic_mgr.aclose()


async def test_mock_generate_and_stream() -> None:
    async with AsyncLLMManager(provider="mock") as manager:
        resp = await manager.generate("¿Qué es la entropía?")
        assert resp.ok is True
        assert resp.provider == "mock"
        assert "entropía" in resp.content.lower()
        assert resp.usage is not None and (resp.usage.output_tokens or 0) > 0

        chunks = [chunk async for chunk in manager.stream("¿Qué es la entropía?")]
        assert len(chunks) > 3
        assert "entropía" in "".join(chunks).lower()


async def test_generate_batch_concurrency() -> None:
    async with AsyncLLMManager(provider="mock") as manager:
        responses = await manager.generate_batch(
            ["¿Qué es la entropía?", "Hola", "Prueba 3"],
            max_concurrency=2,
        )
        assert len(responses) == 3
        assert all(r.ok for r in responses)


async def test_openai_retries_rate_limit_and_recovers() -> None:
    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())),
        close=AsyncMock(),
    )
    rate_limit_err = openai.RateLimitError(
        "Rate limit exceeded",
        response=_make_fake_response(429),
        body=None,
    )
    success_payload = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Entropía explicada."))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    fake_sdk.chat.completions.create.side_effect = [rate_limit_err, success_payload]

    client = OpenAIClient(
        api_key="sk-test",
        model="gpt-6-luna",
        default_config=ModelConfig(max_retries=2, retry_base_delay=0.01),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    resp = await client.generate([ChatMessage(role="user", content="¿Qué es la entropía?")])

    assert resp.ok is True
    assert resp.content == "Entropía explicada."
    assert fake_sdk.chat.completions.create.await_count == 2


async def test_openai_auth_error_returns_controlled_error_without_retry() -> None:
    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())),
        close=AsyncMock(),
    )
    auth_err = openai.AuthenticationError(
        "Invalid API key",
        response=_make_fake_response(401),
        body=None,
    )
    fake_sdk.chat.completions.create.side_effect = auth_err

    client = OpenAIClient(
        api_key="sk-invalid",
        model="gpt-6-luna",
        default_config=ModelConfig(max_retries=3, retry_base_delay=0.01),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    resp = await client.generate([ChatMessage(role="user", content="Hola")])

    assert resp.ok is False
    assert resp.error is not None
    assert resp.error.code == "authentication_error"
    assert resp.error.retryable is False
    assert resp.error.attempts == 1
    assert fake_sdk.chat.completions.create.await_count == 1


async def test_anthropic_separates_system_message() -> None:
    fake_sdk = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock()),
        close=AsyncMock(),
    )
    fake_sdk.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Respuesta de Claude.")],
        usage=SimpleNamespace(input_tokens=12, output_tokens=6),
    )

    client = AnthropicClient(
        api_key="sk-ant-test",
        model="claude-haiku-5-5",
        default_config=ModelConfig(temperature=1.8, max_tokens=200),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    messages = [
        ChatMessage(role="system", content="Respondé en español."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    resp = await client.generate(messages)

    assert resp.ok is True
    assert resp.content == "Respuesta de Claude."
    call_kwargs = fake_sdk.messages.create.call_args.kwargs
    assert call_kwargs["system"] == "Respondé en español."
    assert call_kwargs["messages"] == [{"role": "user", "content": "¿Qué es la entropía?"}]
    assert "temperature" not in call_kwargs


async def test_openai_falls_back_when_model_rejects_custom_temperature() -> None:
    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())),
        close=AsyncMock(),
    )
    temp_err = openai.BadRequestError(
        "Unsupported value: 'temperature' does not support 0.7 with this model.",
        response=_make_fake_response(400),
        body=None,
    )
    success_payload = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Ok sin temperature."))],
        usage=SimpleNamespace(prompt_tokens=8, completion_tokens=4, total_tokens=12),
    )
    fake_sdk.chat.completions.create.side_effect = [temp_err, success_payload]

    client = OpenAIClient(
        api_key="sk-test",
        model="gpt-6-luna",
        default_config=ModelConfig(temperature=0.7, max_retries=0),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    resp = await client.generate([ChatMessage(role="user", content="Hola")])

    assert resp.ok is True
    assert resp.content == "Ok sin temperature."
    assert fake_sdk.chat.completions.create.await_count == 2
    second_call_kwargs = fake_sdk.chat.completions.create.call_args_list[1].kwargs
    assert "temperature" not in second_call_kwargs


async def test_anthropic_rate_limit_exhausted_returns_controlled_error() -> None:
    fake_sdk = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock()),
        close=AsyncMock(),
    )
    fake_sdk.messages.create.side_effect = anthropic.RateLimitError(
        "Too many requests",
        response=_make_fake_response(429),
        body=None,
    )

    client = AnthropicClient(
        api_key="sk-ant-test",
        model="claude-haiku-5-5",
        default_config=ModelConfig(max_retries=1, retry_base_delay=0.01),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    resp = await client.generate([ChatMessage(role="user", content="Hola")])

    assert resp.ok is False
    assert resp.error is not None
    assert resp.error.code == "rate_limit_error"
    assert resp.error.retryable is True
    assert resp.error.attempts == 2


async def test_openai_stream_handles_error_gracefully() -> None:
    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())),
        close=AsyncMock(),
    )
    fake_sdk.chat.completions.create.side_effect = openai.APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    )

    client = OpenAIClient(
        api_key="sk-test",
        model="gpt-6-luna",
        default_config=ModelConfig(max_retries=1, retry_base_delay=0.01),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    chunks = [chunk async for chunk in client.stream([ChatMessage(role="user", content="Hola")])]

    assert len(chunks) == 1
    assert "connection_error" in chunks[0]
    assert client.last_error is not None
    assert client.last_error.code == "connection_error"


async def test_openai_stream_yields_chunks() -> None:
    async def _fake_stream():
        for piece in ("La ", "entropía ", "aumenta."):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))])

    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=_fake_stream()))),
        close=AsyncMock(),
    )
    client = OpenAIClient(
        api_key="sk-test",
        model="gpt-6-luna",
        client=fake_sdk,  # type: ignore[arg-type]
    )
    chunks = [c async for c in client.stream([ChatMessage(role="user", content="¿Qué es la entropía?")])]

    assert chunks == ["La ", "entropía ", "aumenta."]
    assert client.last_error is None


async def test_anthropic_stream_yields_chunks() -> None:
    class _FakeAnthropicStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        @property
        def text_stream(self):
            async def _gen():
                for piece in ("La ", "entropía ", "mide el desorden."):
                    yield piece

            return _gen()

    fake_sdk = SimpleNamespace(
        messages=SimpleNamespace(
            create=AsyncMock(),
            stream=lambda **kwargs: _FakeAnthropicStream(),
        ),
        close=AsyncMock(),
    )
    client = AnthropicClient(
        api_key="sk-ant-test",
        model="claude-haiku-5-5",
        client=fake_sdk,  # type: ignore[arg-type]
    )
    chunks = [c async for c in client.stream([ChatMessage(role="user", content="¿Qué es la entropía?")])]

    assert chunks == ["La ", "entropía ", "mide el desorden."]
    assert client.last_error is None


async def test_anthropic_stream_handles_rate_limit_gracefully() -> None:
    class _FailingAnthropicStream:
        async def __aenter__(self):
            raise anthropic.RateLimitError(
                "Too many requests",
                response=_make_fake_response(429),
                body=None,
            )

        async def __aexit__(self, exc_type, exc, tb):
            return None

    attempts = 0

    def _stream_factory(**kwargs):
        nonlocal attempts
        attempts += 1
        return _FailingAnthropicStream()

    fake_sdk = SimpleNamespace(
        messages=SimpleNamespace(
            create=AsyncMock(),
            stream=_stream_factory,
        ),
        close=AsyncMock(),
    )
    client = AnthropicClient(
        api_key="sk-ant-test",
        model="claude-haiku-5-5",
        default_config=ModelConfig(max_retries=1, retry_base_delay=0.01),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    chunks = [c async for c in client.stream([ChatMessage(role="user", content="Hola")])]

    assert attempts == 2
    assert len(chunks) == 1
    assert "rate_limit_error" in chunks[0]
    assert client.last_error is not None
    assert client.last_error.code == "rate_limit_error"


async def test_retry_recovers_from_builtin_connection_error() -> None:
    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())),
        close=AsyncMock(),
    )
    success_payload = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Recuperado de red."))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8),
    )
    fake_sdk.chat.completions.create.side_effect = [
        ConnectionError("Temporary network drop"),
        success_payload,
    ]

    client = OpenAIClient(
        api_key="sk-test",
        model="gpt-6-luna",
        default_config=ModelConfig(max_retries=2, retry_base_delay=0.01),
        client=fake_sdk,  # type: ignore[arg-type]
    )
    resp = await client.generate([ChatMessage(role="user", content="Hola")])

    assert resp.ok is True
    assert resp.content == "Recuperado de red."
    assert fake_sdk.chat.completions.create.await_count == 2
