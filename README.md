# Unified Async LLM Client — Pre-entrega 1

Cliente unificado, robusto y 100% asíncrono en **Python 3.12** para interactuar con **OpenAI** y **Anthropic (Claude)** bajo una misma interfaz intercambiable, con validación estricta mediante **Pydantic v2**, soporte de **streaming** por tokens y manejo controlado de errores y reintentos sin bloquear el event loop.

---

## Características principales

- **Intercambiabilidad de proveedores (`BaseLLMClient` + `AsyncLLMManager`)**: cambiás entre `openai`, `anthropic` o `mock` (para pruebas sin gastar crédito) modificando `LLM_PROVIDER` o pasando `--provider`.
- **100% asíncrono (`async` / `await`)**: utiliza `AsyncOpenAI` y `AsyncAnthropic` junto con `asyncio.timeout`, `asyncio.sleep` y `asyncio.Semaphore` (`generate_batch`) para concurrencia sin bloqueos.
- **Streaming real de tokens**: método `stream()` implementado como generador asíncrono (`async def` + `yield` sobre `async for`).
- **Validación con Pydantic v2 (`schemas.py`)**:
  - `ChatMessage` valida `role` (`system` | `user` | `assistant`) y contenido no vacío.
  - `ModelConfig` valida `temperature` en `[0.0, 2.0]`, `max_tokens > 0`, `timeout > 0` y política de reintentos.
  - `Settings(BaseSettings)` carga variables de entorno y protege API keys con `SecretStr`.
- **Robustez y manejo controlado de errores (`clients/retry.py`)**:
  - Reintentos automáticos con **backoff exponencial** ante `RateLimitError` (429), `APITimeoutError` / `TimeoutError`, `APIConnectionError` y errores `5xx`.
  - Sin reintentos inútiles en errores fatales (`AuthenticationError`, `NotFoundError`, `BadRequestError`).
  - Nunca crashea el loop principal: devuelve `ModelResponse(ok=False, error=ErrorInfo(...))` en `generate()` y emite un mensaje controlado + guarda `last_error` en `stream()`.

---

## Estructura del proyecto

```text
.
├── base.py                 # Clase abstracta BaseLLMClient (ABC)
├── schemas.py              # Modelos Pydantic: ChatMessage, ModelConfig, ModelResponse, Settings
├── manager.py              # AsyncLLMManager (Factory + fachada unificada + batch concurrente)
├── main.py                 # Script de validación: prueba modo normal y streaming
├── clients/
│   ├── __init__.py
│   ├── retry.py            # Backoff exponencial async y clasificación estructurada de errores
│   ├── openai_client.py    # OpenAIClient (AsyncOpenAI)
│   ├── anthropic_client.py # AnthropicClient (AsyncAnthropic)
│   └── mock_client.py      # MockLLMClient para desarrollo/pruebas sin API keys
├── tests/
│   ├── test_schemas.py     # Tests de validación Pydantic y SecretStr
│   └── test_clients.py     # Tests async de factory, streaming, retries y errores controlados
├── .env.example            # Plantilla de variables de entorno
├── .gitignore
├── pytest.ini
└── requirements.txt
```

---

## Requisitos e instalación (Windows / PowerShell)

Requiere **Python 3.12+**.

```powershell
# 1. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# (Si PowerShell bloquea la activación del venv, ejecutar una sola vez:)
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar variables de entorno
copy .env.example .env
```

> **Linux / macOS:** activar el entorno con `source .venv/bin/activate` y copiar con `cp .env.example .env`.

---

## Variables de entorno

Completá tu archivo `.env` (ignorado por Git en `.gitignore`) o definilas como variables de entorno del sistema:

| Variable | Descripción | Valor por defecto |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | Proveedor activo: `openai`, `anthropic` o `mock` | `mock` |
| `OPENAI_API_KEY` | API key de OpenAI (`sk-...`) | *(vacío)* |
| `OPENAI_MODEL` | Modelo de OpenAI a utilizar | `gpt-6-luna` |
| `ANTHROPIC_API_KEY` | API key de Anthropic (`sk-ant-...`) | *(vacío)* |
| `ANTHROPIC_MODEL` | Modelo de Anthropic a utilizar | `claude-haiku-5-5` |
| `DEFAULT_TEMPERATURE` | Temperatura por defecto (`0.0` a `2.0`; si el modelo/SDK no admite temperatura personalizada, se omite automáticamente) | `0.7` |
| `DEFAULT_MAX_TOKENS` | Límite de tokens de salida (`> 0`) | `300` |
| `DEFAULT_TIMEOUT` | Timeout por intento en segundos | `30.0` |
| `DEFAULT_MAX_RETRIES` | Reintentos máximos ante errores transitorios | `2` |

---

## Cómo ejecutar el script de validación (`main.py`)

El script `main.py` envía la consulta *"¿Qué es la entropía?"* tanto en **modo normal (`generate`)** como en **modo streaming (`stream`)**.

```powershell
# Usando el proveedor configurado en .env (por defecto: mock, gratis y sin clave)
python main.py

# Probando Anthropic (por argumento CLI o variable de entorno puntual)
python main.py --provider anthropic
# o:
$env:LLM_PROVIDER="anthropic"; python main.py

# Probando OpenAI
python main.py --provider openai
# o:
$env:LLM_PROVIDER="openai"; python main.py

# Personalizando el prompt
python main.py --provider anthropic --prompt "Explicá async/await en Python en 2 líneas."
```

---

## Uso como librería en tu código

```python
import asyncio
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


async def demo() -> None:
    config = ModelConfig(temperature=0.5, max_tokens=200, timeout=20.0, max_retries=2)
    messages = [
        ChatMessage(role="system", content="Respondé de forma breve y técnica."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]

    async with AsyncLLMManager(provider="anthropic", config=config) as llm:
        # 1. Respuesta completa estructurada
        response = await llm.generate(messages)
        if response.ok:
            print(response.content)
        else:
            print(f"Error controlado ({response.error.code}): {response.error.message}")

        # 2. Streaming token a token
        async for chunk in llm.stream(messages):
            print(chunk, end="", flush=True)


asyncio.run(demo())
```

---

## Tests automatizados

La suite de tests valida esquemas Pydantic, cambio dinámico de proveedores, streaming, concurrencia y manejo de `RateLimitError` / `AuthenticationError` / `APIConnectionError` usando mocks (sin gastar créditos):

```powershell
pytest -v
```
