from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from base import BaseLLMClient
from clients.retry import RETRYABLE_EXCEPTIONS, classify_error, run_with_retry
from schemas import ChatMessage, ErrorInfo, ModelConfig, ModelResponse, ProviderName, UsageInfo


class AnthropicClient(BaseLLMClient):
    """Cliente asíncrono para la API de Anthropic (Claude) usando AsyncAnthropic."""

    provider: ProviderName = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-5-5",
        default_config: ModelConfig | None = None,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        super().__init__(model=model, default_config=default_config)
        self._api_key = api_key.strip()
        # max_retries=0 porque los reintentos se controlan de forma unificada en clients/retry.py
        self._client = client or anthropic.AsyncAnthropic(api_key=self._api_key, max_retries=0)
        self.last_error: ErrorInfo | None = None

    @staticmethod
    def _split_system_and_messages(
        messages: list[ChatMessage],
    ) -> tuple[str | None, list[dict[str, str]]]:
        """Anthropic recibe los mensajes system en un parámetro separado."""
        system_parts: list[str] = []
        conversation: list[dict[str, str]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                conversation.append({"role": msg.role, "content": msg.content})

        system_prompt = "\n\n".join(system_parts) if system_parts else None
        return system_prompt, conversation

    def _supports_temperature_param(self) -> bool:
        """Anthropic SDK >= 2.x eliminó el parámetro `temperature` de messages.create/stream."""
        try:
            params = inspect.signature(self._client.messages.create).parameters
        except (TypeError, ValueError):
            return False
        return "temperature" in params

    def _build_request_kwargs(
        self,
        messages: list[ChatMessage],
        cfg: ModelConfig,
    ) -> dict[str, Any]:
        system_prompt, conversation = self._split_system_and_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": cfg.max_tokens,
            "messages": conversation,
        }
        if self._supports_temperature_param():
            kwargs["temperature"] = min(cfg.temperature, 1.0)
        if system_prompt:
            kwargs["system"] = system_prompt
        return kwargs

    def _missing_key_error(self) -> ErrorInfo:
        return ErrorInfo(
            code="missing_api_key",
            message="ANTHROPIC_API_KEY no está configurada. Definila en tu .env o variables de entorno.",
            retryable=False,
            attempts=0,
        )

    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> ModelResponse:
        cfg = self._resolve_config(config)
        self.last_error = None

        if not self._api_key:
            err = self._missing_key_error()
            self.last_error = err
            return ModelResponse(ok=False, provider=self.provider, model=self.model, error=err)

        kwargs = self._build_request_kwargs(messages, cfg)
        started = time.perf_counter()

        async def _call():
            return await self._client.messages.create(**kwargs)

        raw_resp, err = await run_with_retry(
            _call,
            timeout=cfg.timeout,
            max_retries=cfg.max_retries,
            base_delay=cfg.retry_base_delay,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        if err is not None or raw_resp is None:
            self.last_error = err
            return ModelResponse(
                ok=False,
                provider=self.provider,
                model=self.model,
                latency_ms=latency_ms,
                error=err,
            )

        text_parts = [
            block.text for block in raw_resp.content if getattr(block, "type", "") == "text"
        ]
        content = "".join(text_parts).strip()

        usage = None
        if raw_resp.usage is not None:
            input_tokens = getattr(raw_resp.usage, "input_tokens", None)
            output_tokens = getattr(raw_resp.usage, "output_tokens", None)
            total_tokens = (
                (input_tokens or 0) + (output_tokens or 0)
                if input_tokens is not None or output_tokens is not None
                else None
            )
            usage = UsageInfo(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            )

        return ModelResponse(
            ok=True,
            provider=self.provider,
            model=self.model,
            content=content,
            latency_ms=latency_ms,
            usage=usage,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        cfg = self._resolve_config(config)
        self.last_error = None

        if not self._api_key:
            err = self._missing_key_error()
            self.last_error = err
            yield f"[Error controlado - {err.code}]: {err.message}"
            return

        kwargs = self._build_request_kwargs(messages, cfg)
        total_attempts = cfg.max_retries + 1

        for attempt in range(1, total_attempts + 1):
            emitted_any = False
            try:
                async with asyncio.timeout(cfg.timeout):
                    async with self._client.messages.stream(**kwargs) as response_stream:
                        async for text_chunk in response_stream.text_stream:
                            if text_chunk:
                                emitted_any = True
                                yield text_chunk
                return
            except RETRYABLE_EXCEPTIONS as exc:
                if emitted_any or attempt >= total_attempts:
                    err = classify_error(exc, attempts=attempt)
                    self.last_error = err
                    yield f"\n[Error controlado - {err.code}]: {err.message}"
                    return
                delay = cfg.retry_base_delay * (2 ** (attempt - 1))
                await asyncio.sleep(delay)
            except Exception as exc:
                err = classify_error(exc, attempts=attempt)
                self.last_error = err
                yield f"\n[Error controlado - {err.code}]: {err.message}"
                return

    async def aclose(self) -> None:
        await self._client.close()
