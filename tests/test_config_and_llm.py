"""Unit tests for unified model configuration and OpenAI / vLLM provider switching."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.config import Settings, clear_settings_cache, get_settings
from core.llm import ModelClientFactory


def test_default_ports_and_infra_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure fixed ports (FastAPI 8001, Qdrant 6333, Redis db0) hold by default."""
    for key in (
        "APP_PORT",
        "QDRANT_URL",
        "REDIS_URL",
        "MODEL_PROVIDER",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.app_port == 8001
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.model_provider == "openai"


def test_one_click_switch_to_openai_compatible() -> None:
    """Switching provider to `openai` resolves OpenAI-compatible endpoints and models."""
    settings = Settings(
        _env_file=None,
        model_provider="openai",
        openai_api_key="sk-test-key",
        openai_base_url="https://api.deepseek.com/v1/",
        openai_chat_model="deepseek-chat",
        openai_embedding_model="BAAI/bge-m3",
        openai_rerank_model="BAAI/bge-reranker-v2-m3",
    )
    factory = ModelClientFactory(settings)

    chat_cfg = factory.chat_config()
    assert chat_cfg.provider == "openai"
    assert chat_cfg.base_url == "https://api.deepseek.com/v1"
    assert chat_cfg.model == "deepseek-chat"
    assert chat_cfg.api_key == "sk-test-key"

    client = factory.create_chat_client()
    assert str(client.base_url).rstrip("/") == "https://api.deepseek.com/v1"
    assert client.api_key == "sk-test-key"


def test_one_click_switch_to_local_vllm() -> None:
    """Switching provider to `vllm` routes chat, embedding, and rerank to local vLLM."""
    settings = Settings(
        _env_file=None,
        model_provider="vllm",
        vllm_base_url="http://127.0.0.1:8000/v1/",
        vllm_chat_model="Qwen/Qwen2.5-14B-Instruct",
        vllm_embedding_base_url="http://127.0.0.1:8002/v1/",
        vllm_embedding_model="BAAI/bge-m3",
        vllm_rerank_base_url="http://127.0.0.1:8003/v1/",
        vllm_rerank_model="BAAI/bge-reranker-v2-m3",
    )
    factory = ModelClientFactory(settings)

    summary = factory.summary()
    assert summary.provider == "vllm"
    assert summary.chat_model == "Qwen/Qwen2.5-14B-Instruct"
    assert summary.chat_base_url == "http://127.0.0.1:8000/v1"
    assert summary.embedding_model == "BAAI/bge-m3"
    assert summary.embedding_base_url == "http://127.0.0.1:8002/v1"
    assert summary.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert summary.rerank_base_url == "http://127.0.0.1:8003/v1"

    emb_client = factory.create_embedding_client()
    assert str(emb_client.base_url).rstrip("/") == "http://127.0.0.1:8002/v1"
    assert emb_client.api_key == "EMPTY"


def test_invalid_redis_url_rejected() -> None:
    """Non-redis URLs must fail fast at settings validation time."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, redis_url="http://localhost:6379/0")


def test_get_settings_cache_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """`clear_settings_cache` allows runtime/test env overrides to take effect."""
    clear_settings_cache()
    monkeypatch.setenv("MODEL_PROVIDER", "vllm")
    assert get_settings().model_provider == "vllm"

    clear_settings_cache()
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    assert get_settings().model_provider == "openai"
    clear_settings_cache()
