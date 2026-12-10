from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from types import TracebackType

from schemas import ChatMessage, ModelConfig, ModelResponse, ProviderName


class BaseLLMClient(ABC):
    """Interfaz base abstracta para clientes LLM asíncronos e intercambiables."""

    provider: ProviderName

    def __init__(self, model: str, default_config: ModelConfig | None = None) -> None:
        self.model = model
        self.default_config = default_config or ModelConfig()

    def _resolve_config(self, config: ModelConfig | None) -> ModelConfig:
        return config if config is not None else self.default_config

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> ModelResponse:
        """Genera una respuesta completa de forma no bloqueante."""

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Devuelve un generador asíncrono que emite fragmentos (tokens) a medida que llegan."""

    async def aclose(self) -> None:
        """Cierra recursos de red subyacentes si el cliente mantiene sesiones abiertas."""

    async def __aenter__(self) -> BaseLLMClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()
