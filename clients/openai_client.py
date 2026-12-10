from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import openai

from base import BaseLLMClient
from clients.retry import RETRYABLE_EXCEPTIONS, classify_error, run_with_retry
from schemas import ChatMessage, ErrorInfo, ModelConfig, ModelResponse, ProviderName, UsageInfo


class OpenAIClient(BaseLLMClient):
    """Cliente asíncrono para la API de OpenAI usando AsyncOpenAI."""

    provider: ProviderName = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-6-luna",
        default_config: ModelConfig | None = None,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        super().__init__(model=model, default_config=default_config)
        self._api_key = api_key.strip()
        # max_retries=0 porque los reintentos se controlan de forma unificada en clients/retry.py
        self._client = client or openai.AsyncOpenAI(api_key=self._api_key, max_retries=0)
        self._omit_temperature = False
        self.last_error: ErrorInfo | None = None

    @staticmethod
    def _serialize_messages(messages: list[ChatMessage]) -> list[dict[str, str]]:
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    @staticmethod
    def _is_unsupported_temperature_error(exc: Exception) -> bool:
        return isinstance(exc, openai.BadRequestError) and "temperature" in str(exc).lower()

    def _build_request_kwargs(
        self,
        payload: list[dict[str, str]],
        cfg: ModelConfig,
        *,
        stream: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": payload,
            "max_completion_tokens": cfg.max_tokens,
        }
        if not self._omit_temperature:
            kwargs["temperature"] = cfg.temperature
        if stream:
            kwargs["stream"] = True
        return kwargs

    def _missing_key_error(self) -> ErrorInfo:
        return ErrorInfo(
            code="missing_api_key",
            message="OPENAI_API_KEY no está configurada. Definila en tu .env o variables de entorno.",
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

        payload = self._serialize_messages(messages)
        started = time.perf_counter()

        async def _call():
            try:
                return await self._client.chat.completions.create(
                    **self._build_request_kwargs(payload, cfg, stream=False)
                )
            except openai.BadRequestError as exc:
                if not self._omit_temperature and self._is_unsupported_temperature_error(exc):
                    self._omit_temperature = True
                    return await self._client.chat.completions.create(
                        **self._build_request_kwargs(payload, cfg, stream=False)
                    )
                raise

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

        content = (raw_resp.choices[0].message.content or "").strip() if raw_resp.choices else ""
        usage = None
        if raw_resp.usage is not None:
            usage = UsageInfo(
                input_tokens=raw_resp.usage.prompt_tokens,
                output_tokens=raw_resp.usage.completion_tokens,
                total_tokens=raw_resp.usage.total_tokens,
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

        payload = self._serialize_messages(messages)
        total_attempts = cfg.max_retries + 1

        for attempt in range(1, total_attempts + 1):
            emitted_any = False
            try:
                async with asyncio.timeout(cfg.timeout):
                    try:
                        response_stream = await self._client.chat.completions.create(
                            **self._build_request_kwargs(payload, cfg, stream=True)
                        )
                    except openai.BadRequestError as exc:
                        if not self._omit_temperature and self._is_unsupported_temperature_error(exc):
                            self._omit_temperature = True
                            response_stream = await self._client.chat.completions.create(
                                **self._build_request_kwargs(payload, cfg, stream=True)
                            )
                        else:
                            raise
                    async for chunk in response_stream:
                        if not chunk.choices:
                            continue
                        delta_text = chunk.choices[0].delta.content
                        if delta_text:
                            emitted_any = True
                            yield delta_text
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
