"""Unified async model client factory supporting OpenAI-compatible APIs and local vLLM."""

from __future__ import annotations

from dataclasses import dataclass

from openai import AsyncOpenAI

from core.config import ModelEndpointConfig, Settings, get_settings


@dataclass(frozen=True)
class ActiveModelSummary:
    """Safe, non-secret summary of active model configuration for telemetry and `/health`."""

    provider: str
    chat_model: str
    chat_base_url: str
    embedding_model: str
    embedding_base_url: str
    rerank_model: str
    rerank_base_url: str


class ModelClientFactory:
    """Builds unified AsyncOpenAI clients from active Settings (OpenAI or vLLM)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @property
    def settings(self) -> Settings:
        return self._settings

    def chat_config(self) -> ModelEndpointConfig:
        return self._settings.resolve_chat_config()

    def embedding_config(self) -> ModelEndpointConfig:
        return self._settings.resolve_embedding_config()

    def rerank_config(self) -> ModelEndpointConfig:
        return self._settings.resolve_rerank_config()

    def create_chat_client(self) -> AsyncOpenAI:
        """Create an AsyncOpenAI client bound to the active chat model provider."""
        cfg = self.chat_config()
        return AsyncOpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
        )

    def create_embedding_client(self) -> AsyncOpenAI:
        """Create an AsyncOpenAI client bound to the active embedding provider."""
        cfg = self.embedding_config()
        return AsyncOpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
        )

    def summary(self) -> ActiveModelSummary:
        """Return a redacted summary safe for API responses and logs."""
        chat = self.chat_config()
        emb = self.embedding_config()
        rerank = self.rerank_config()
        return ActiveModelSummary(
            provider=self._settings.model_provider,
            chat_model=chat.model,
            chat_base_url=chat.base_url,
            embedding_model=emb.model,
            embedding_base_url=emb.base_url,
            rerank_model=rerank.model,
            rerank_base_url=rerank.base_url,
        )
