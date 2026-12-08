"""Unified configuration layer with one-click OpenAI / local vLLM provider switching."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelProvider = Literal["openai", "vllm"]


class ModelEndpointConfig(BaseModel):
    """Resolved connection parameters for a single model capability (chat/embedding/rerank)."""

    provider: ModelProvider
    model: str
    base_url: str
    api_key: str
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        protected_namespaces=("settings_",),
    )

    # --- Service settings (fixed ports by project contract) ---
    app_name: str = Field(default="hybrid-rag-deep-research")
    app_version: str = Field(default="0.1.0")
    app_env: str = Field(default="dev")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8001, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    # --- Unified model provider switch ---
    model_provider: ModelProvider = Field(default="openai")

    # --- OpenAI / OpenAI-compatible API settings ---
    openai_api_key: SecretStr = Field(default=SecretStr("sk-replace-me"))
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    openai_chat_model: str = Field(default="gpt-4o-mini")
    openai_embedding_model: str = Field(default="text-embedding-3-small")
    openai_rerank_model: str = Field(default="BAAI/bge-reranker-v2-m3")
    openai_rerank_base_url: str = Field(default="")

    # --- Local vLLM settings ---
    vllm_api_key: SecretStr = Field(default=SecretStr("EMPTY"))
    vllm_base_url: str = Field(default="http://localhost:8000/v1")
    vllm_chat_model: str = Field(default="Qwen/Qwen2.5-7B-Instruct")
    vllm_embedding_base_url: str = Field(default="http://localhost:8002/v1")
    vllm_embedding_model: str = Field(default="BAAI/bge-m3")
    vllm_rerank_base_url: str = Field(default="http://localhost:8003/v1")
    vllm_rerank_model: str = Field(default="BAAI/bge-reranker-v2-m3")

    # --- Request resilience ---
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    # --- Infrastructure (Qdrant 6333, Redis db0) ---
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: SecretStr = Field(default=SecretStr(""))
    qdrant_collection: str = Field(default="deep_research_chunks")
    redis_url: str = Field(default="redis://localhost:6379/0")

    # --- Observability (Langfuse) ---
    langfuse_enabled: bool = Field(default=False)
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: SecretStr = Field(default=SecretStr(""))
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"redis", "rediss"}:
            raise ValueError("redis_url must use redis:// or rediss:// scheme")
        return value

    def resolve_chat_config(self) -> ModelEndpointConfig:
        """Return active chat LLM endpoint configuration based on `model_provider`."""
        if self.model_provider == "vllm":
            return ModelEndpointConfig(
                provider="vllm",
                model=self.vllm_chat_model,
                base_url=self.vllm_base_url.rstrip("/"),
                api_key=self.vllm_api_key.get_secret_value(),
                timeout_seconds=self.llm_timeout_seconds,
                max_retries=self.llm_max_retries,
            )
        return ModelEndpointConfig(
            provider="openai",
            model=self.openai_chat_model,
            base_url=self.openai_base_url.rstrip("/"),
            api_key=self.openai_api_key.get_secret_value(),
            timeout_seconds=self.llm_timeout_seconds,
            max_retries=self.llm_max_retries,
        )

    def resolve_embedding_config(self) -> ModelEndpointConfig:
        """Return active embedding endpoint configuration based on `model_provider`."""
        if self.model_provider == "vllm":
            return ModelEndpointConfig(
                provider="vllm",
                model=self.vllm_embedding_model,
                base_url=self.vllm_embedding_base_url.rstrip("/"),
                api_key=self.vllm_api_key.get_secret_value(),
                timeout_seconds=self.llm_timeout_seconds,
                max_retries=self.llm_max_retries,
            )
        return ModelEndpointConfig(
            provider="openai",
            model=self.openai_embedding_model,
            base_url=self.openai_base_url.rstrip("/"),
            api_key=self.openai_api_key.get_secret_value(),
            timeout_seconds=self.llm_timeout_seconds,
            max_retries=self.llm_max_retries,
        )

    def resolve_rerank_config(self) -> ModelEndpointConfig:
        """Return active reranker endpoint configuration based on `model_provider`."""
        if self.model_provider == "vllm":
            return ModelEndpointConfig(
                provider="vllm",
                model=self.vllm_rerank_model,
                base_url=self.vllm_rerank_base_url.rstrip("/"),
                api_key=self.vllm_api_key.get_secret_value(),
                timeout_seconds=self.llm_timeout_seconds,
                max_retries=self.llm_max_retries,
            )
        base_url = (self.openai_rerank_base_url or self.openai_base_url).rstrip("/")
        return ModelEndpointConfig(
            provider="openai",
            model=self.openai_rerank_model,
            base_url=base_url,
            api_key=self.openai_api_key.get_secret_value(),
            timeout_seconds=self.llm_timeout_seconds,
            max_retries=self.llm_max_retries,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached Settings instance (useful for tests and hot-reload)."""
    get_settings.cache_clear()
