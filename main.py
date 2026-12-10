from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import cast

from dotenv import find_dotenv, load_dotenv

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig, ProviderName, Settings


def load_env_files() -> None:
    """Carga .env local si existe; si no, busca hacia arriba (ej. carpeta raíz del curso)."""
    local_env = Path(__file__).resolve().parent / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=False)
        return

    found = find_dotenv(usecwd=True)
    if found:
        load_dotenv(found, override=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prueba de Unified Async LLM Client (modo normal + streaming)."
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic", "mock"],
        default=None,
        help="Sobrescribe LLM_PROVIDER para esta ejecución.",
    )
    parser.add_argument(
        "--prompt",
        default="¿Qué es la entropía? Respondé en 2 o 3 oraciones claras.",
        help="Pregunta de prueba para enviar al modelo.",
    )
    return parser.parse_args()


async def main() -> None:
    load_env_files()
    args = parse_args()
    settings = Settings()

    provider: ProviderName = cast(ProviderName, args.provider or settings.llm_provider)
    config = ModelConfig(
        temperature=settings.default_temperature,
        max_tokens=settings.default_max_tokens,
        timeout=settings.default_timeout,
        max_retries=settings.default_max_retries,
    )

    messages = [
        ChatMessage(
            role="system",
            content="Sos un asistente de física e ingeniería claro, preciso y conciso.",
        ),
        ChatMessage(role="user", content=args.prompt),
    ]

    async with AsyncLLMManager(provider=provider, settings=settings, config=config) as manager:
        print("=" * 60)
        print(f"Proveedor activo : {manager.provider}")
        print(f"Modelo           : {manager.model}")
        print(f"Configuración    : temp={config.temperature}, max_tokens={config.max_tokens}")
        print("=" * 60)

        # 1) Modo normal (respuesta completa asíncrona)
        print("\n[1] Modo normal (generate):\n")
        response = await manager.generate(messages)
        if response.ok:
            print(response.content)
            usage_str = (
                f"tokens in={response.usage.input_tokens} / out={response.usage.output_tokens}"
                if response.usage
                else "usage n/d"
            )
            print(f"\n-> OK | Latencia: {response.latency_ms:.0f} ms | {usage_str}")
        else:
            err = response.error
            code = err.code if err else "unknown"
            msg = err.message if err else "Error desconocido"
            attempts = err.attempts if err else 1
            print(f"[ERROR CONTROLADO] ({code}, intentos={attempts}): {msg}")

        # 2) Modo streaming (generador asíncrono con yield)
        print("\n" + "-" * 60)
        print("[2] Modo streaming (stream):\n")
        started = time.perf_counter()
        async for chunk in manager.stream(messages):
            print(chunk, end="", flush=True)
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"\n\n-> Stream finalizado en {elapsed_ms:.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
