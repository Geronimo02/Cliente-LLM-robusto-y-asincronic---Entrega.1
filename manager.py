from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from types import TracebackType
from typing import Any

from base import BaseLLMClient
from clients import AnthropicClient, MockLLMClient, OpenAIClient
from schemas import ChatMessage, ModelConfig, ModelResponse, ProviderName, Settings


class AsyncLLMManager:
    """
    Fachada y Factory unificada para operar múltiples proveedores LLM
    (OpenAI, Anthropic o Mock) de forma intercambiable y 100% asíncrona.
    """

    def __init__(
        self,
        provider: ProviderName | None = None,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        config: ModelConfig | None = None,
        client: BaseLLMClient | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.default_config = config or self.settings.build_default_config()

        if client is not None:
            self.provider: ProviderName = client.provider
            self._client = client
        else:
            raw_provider = provider if provider is not None else self.settings.llm_provider
            normalized = raw_provider.strip().lower()
            self.provider = normalized  # type: ignore[assignment]
            self._client = self._build_client(self.provider, model=model)

    @property
    def model(self) -> str:
        return self._client.model

    @property
    def client(self) -> BaseLLMClient:
        return self._client

    def _build_client(
        self,
        provider: ProviderName,
        *,
        model: str | None = None,
    ) -> BaseLLMClient:
        match provider:
            case "openai":
                api_key = (
                    self.settings.openai_api_key.get_secret_value()
                    if self.settings.openai_api_key is not None
                    else ""
                )
                return OpenAIClient(
                    api_key=api_key,
                    model=model or self.settings.openai_model,
                    default_config=self.default_config,
                )
            case "anthropic":
                api_key = (
                    self.settings.anthropic_api_key.get_secret_value()
                    if self.settings.anthropic_api_key is not None
                    else ""
                )
                return AnthropicClient(
                    api_key=api_key,
                    model=model or self.settings.anthropic_model,
                    default_config=self.default_config,
                )
            case "mock":
                return MockLLMClient(
                    model=model or "mock-llm-v1",
                    default_config=self.default_config,
                )
            case _:
                raise ValueError(
                    f"Proveedor no soportado: '{provider}'. Usá 'openai', 'anthropic' o 'mock'."
                )

    @staticmethod
    def _normalize_messages(
        messages: str | Sequence[ChatMessage | dict[str, Any]],
    ) -> list[ChatMessage]:
        """Acepta un string simple o una lista de ChatMessage/dicts y los valida con Pydantic."""
        if isinstance(messages, str):
            return [ChatMessage(role="user", content=messages)]
        normalized: list[ChatMessage] = []
        for item in messages:
            if isinstance(item, ChatMessage):
                normalized.append(item)
            else:
                normalized.append(ChatMessage.model_validate(item))
        if not normalized:
            raise ValueError("La lista de mensajes no puede estar vacía.")
        return normalized

    async def generate(
        self,
        messages: str | Sequence[ChatMessage | dict[str, Any]],
        config: ModelConfig | None = None,
    ) -> ModelResponse:
        """Ejecuta una generación completa sin bloquear el event loop."""
        validated_messages = self._normalize_messages(messages)
        return await self._client.generate(validated_messages, config=config)

    async def stream(
        self,
        messages: str | Sequence[ChatMessage | dict[str, Any]],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Retorna un generador asíncrono de fragmentos de texto (tokens)."""
        validated_messages = self._normalize_messages(messages)
        async for chunk in self._client.stream(validated_messages, config=config):
            yield chunk

    async def generate_batch(
        self,
        prompts: Sequence[str | Sequence[ChatMessage | dict[str, Any]]],
        *,
        config: ModelConfig | None = None,
        max_concurrency: int = 5,
    ) -> list[ModelResponse]:
        """Procesa múltiples consultas en paralelo controlando la concurrencia con Semaphore."""
        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _bounded_call(
            item: str | Sequence[ChatMessage | dict[str, Any]],
        ) -> ModelResponse:
            async with semaphore:
                return await self.generate(item, config=config)

        tasks = [_bounded_call(p) for p in prompts]
        return list(await asyncio.gather(*tasks))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> AsyncLLMManager:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()
