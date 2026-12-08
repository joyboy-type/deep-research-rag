"""Pydantic V2 response and request schemas for the API layer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DependencyStatus(BaseModel):
    """Health status of a downstream dependency (e.g., Qdrant or Redis)."""

    status: Literal["ok", "unreachable", "skipped"]
    target: str
    detail: str | None = None


class ModelRuntimeInfo(BaseModel):
    """Redacted runtime information about the active model provider."""

    provider: Literal["openai", "vllm"]
    chat_model: str
    chat_base_url: str
    embedding_model: str
    embedding_base_url: str
    rerank_model: str
    rerank_base_url: str


class HealthResponse(BaseModel):
    """Structured `/health` endpoint response."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    env: str
    port: int
    models: ModelRuntimeInfo
    dependencies: dict[str, DependencyStatus] = Field(default_factory=dict)
