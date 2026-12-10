from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import anthropic
import openai

from schemas import ErrorInfo

T = TypeVar("T")

RETRYABLE_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
    anthropic.RateLimitError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
    TimeoutError,
    ConnectionError,
)


def classify_error(exc: Exception, attempts: int) -> ErrorInfo:
    """Traduce excepciones de red o de los SDKs a un ErrorInfo estructurado."""
    if isinstance(exc, (openai.AuthenticationError, anthropic.AuthenticationError)):
        return ErrorInfo(
            code="authentication_error",
            message="API key inválida, mal copiada o vencida. Revisá tu archivo .env.",
            retryable=False,
            attempts=attempts,
        )
    if isinstance(exc, (openai.RateLimitError, anthropic.RateLimitError)):
        return ErrorInfo(
            code="rate_limit_error",
            message="Límite de tasa (429) o saldo agotado tras agotar reintentos.",
            retryable=True,
            attempts=attempts,
        )
    if isinstance(exc, (openai.APITimeoutError, anthropic.APITimeoutError, TimeoutError)):
        return ErrorInfo(
            code="timeout_error",
            message="Tiempo de espera agotado al consultar la API del proveedor.",
            retryable=True,
            attempts=attempts,
        )
    if isinstance(exc, (openai.APIConnectionError, anthropic.APIConnectionError, ConnectionError)):
        return ErrorInfo(
            code="connection_error",
            message="Error de conexión de red con la API del proveedor.",
            retryable=True,
            attempts=attempts,
        )
    if isinstance(exc, (openai.NotFoundError, anthropic.NotFoundError)):
        return ErrorInfo(
            code="not_found_error",
            message=f"Modelo o recurso no encontrado: {exc}",
            retryable=False,
            attempts=attempts,
        )
    if isinstance(exc, (openai.BadRequestError, anthropic.BadRequestError)):
        return ErrorInfo(
            code="bad_request_error",
            message=f"Solicitud rechazada por el proveedor (400): {exc}",
            retryable=False,
            attempts=attempts,
        )
    if isinstance(exc, (openai.InternalServerError, anthropic.InternalServerError)):
        return ErrorInfo(
            code="internal_server_error",
            message="Error interno temporal del proveedor (5xx).",
            retryable=True,
            attempts=attempts,
        )
    return ErrorInfo(
        code="unexpected_error",
        message=f"{type(exc).__name__}: {exc}",
        retryable=False,
        attempts=attempts,
    )


async def run_with_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    timeout: float,
    max_retries: int,
    base_delay: float,
) -> tuple[T | None, ErrorInfo | None]:
    """Ejecuta una corrutina con timeout y backoff exponencial no bloqueante."""
    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):
        try:
            async with asyncio.timeout(timeout):
                result = await operation()
            return result, None
        except RETRYABLE_EXCEPTIONS as exc:
            if attempt >= total_attempts:
                return None, classify_error(exc, attempts=attempt)
            delay = base_delay * (2 ** (attempt - 1))
            await asyncio.sleep(delay)
        except Exception as exc:
            return None, classify_error(exc, attempts=attempt)

    return None, ErrorInfo(
        code="unexpected_error",
        message="No se pudo completar la operación.",
        retryable=False,
        attempts=total_attempts,
    )
