from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from base import BaseLLMClient
from schemas import ChatMessage, ErrorInfo, ModelConfig, ModelResponse, ProviderName, UsageInfo


class MockLLMClient(BaseLLMClient):
    """Cliente simulado asíncrono para pruebas locales y CI sin gastar crédito."""

    provider: ProviderName = "mock"

    def __init__(
        self,
        model: str = "mock-llm-v1",
        default_config: ModelConfig | None = None,
        simulated_delay: float = 0.05,
    ) -> None:
        super().__init__(model=model, default_config=default_config)
        self.simulated_delay = simulated_delay
        self.last_error: ErrorInfo | None = None

    @staticmethod
    def _build_reply(messages: list[ChatMessage]) -> str:
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            messages[-1].content if messages else "",
        )
        if "entrop" in last_user.lower():
            return (
                "La entropía mide el grado de desorden o incertidumbre de un sistema. "
                "En termodinámica y teoría de la información, cuantifica cuántas configuraciones "
                "posibles puede adoptar un estado y tiende a aumentar en sistemas aislados."
            )
        return f"[Respuesta Mock] Recibí tu consulta: '{last_user}'."

    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> ModelResponse:
        _ = self._resolve_config(config)
        self.last_error = None
        started = time.perf_counter()

        await asyncio.sleep(self.simulated_delay)
        content = self._build_reply(messages)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        input_tokens = sum(len(m.content.split()) for m in messages)
        output_tokens = len(content.split())
        return ModelResponse(
            ok=True,
            provider=self.provider,
            model=self.model,
            content=content,
            latency_ms=latency_ms,
            usage=UsageInfo(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        _ = self._resolve_config(config)
        self.last_error = None
        reply = self._build_reply(messages)
        words = reply.split(" ")

        for idx, word in enumerate(words):
            await asyncio.sleep(self.simulated_delay / 2)
            suffix = " " if idx < len(words) - 1 else ""
            yield f"{word}{suffix}"
