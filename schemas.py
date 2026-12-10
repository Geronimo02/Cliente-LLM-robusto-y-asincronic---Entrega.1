from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Role = Literal["system", "user", "assistant"]
ProviderName = Literal["openai", "anthropic", "mock"]


class ChatMessage(BaseModel):
    """Mensaje individual en una conversación con el LLM."""

    role: Role
    content: str = Field(..., min_length=1, description="Contenido textual no vacío del mensaje.")

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El contenido del mensaje no puede estar vacío o ser solo espacios.")
        return cleaned


class ModelConfig(BaseModel):
    """Parámetros validados de generación y resiliencia para cualquier proveedor."""

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Creatividad del muestreo entre 0.0 y 2.0.",
    )
    max_tokens: int = Field(
        default=300,
        gt=0,
        le=16384,
        description="Cantidad máxima de tokens de salida (> 0).",
    )
    timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="Timeout máximo por intento en segundos.",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Cantidad de reintentos ante errores transitorios (rate limit, timeout, red).",
    )
    retry_base_delay: float = Field(
        default=0.5,
        gt=0.0,
        description="Espera base en segundos para el backoff exponencial entre reintentos.",
    )


class UsageInfo(BaseModel):
    """Conteo de tokens reportado por el proveedor."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ErrorInfo(BaseModel):
    """Error controlado y estructurado para evitar caídas del event loop."""

    code: str
    message: str
    retryable: bool = False
    attempts: int = 1


class ModelResponse(BaseModel):
    """Respuesta unificada de cualquier cliente LLM (exitosa o con error controlado)."""

    ok: bool = True
    provider: ProviderName
    model: str
    content: str = ""
    latency_ms: float = 0.0
    usage: UsageInfo | None = None
    error: ErrorInfo | None = None


class Settings(BaseSettings):
    """Configuración cargada desde variables de entorno y/o archivo .env."""

    llm_provider: ProviderName = "mock"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"

    default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    default_max_tokens: int = Field(default=300, gt=0, le=16384)
    default_timeout: float = Field(default=30.0, gt=0.0)
    default_max_retries: int = Field(default=2, ge=0, le=5)

    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    def build_default_config(self) -> ModelConfig:
        return ModelConfig(
            temperature=self.default_temperature,
            max_tokens=self.default_max_tokens,
            timeout=self.default_timeout,
            max_retries=self.default_max_retries,
        )
