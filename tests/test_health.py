"""API tests for the FastAPI `/health` endpoint and provider reflection."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import health as health_module
from api.schemas import DependencyStatus
from app.main import create_app
from core.config import Settings, get_settings


def test_health_endpoint_default_liveness() -> None:
    """`GET /health` returns 200 with fixed port 8001 and redacted model summary."""
    test_settings = Settings(_env_file=None, model_provider="openai")
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["port"] == 8001
    assert body["models"]["provider"] == "openai"
    assert body["models"]["chat_model"] == "gpt-4o-mini"
    assert body["dependencies"]["qdrant"]["status"] == "skipped"
    assert body["dependencies"]["qdrant"]["target"] == "http://localhost:6333"
    assert body["dependencies"]["redis"]["status"] == "skipped"
    assert body["dependencies"]["redis"]["target"] == "redis://localhost:6379/0"


def test_health_endpoint_vllm_provider() -> None:
    """`GET /health` accurately reflects local vLLM switching without leaking API keys."""
    test_settings = Settings(
        _env_file=None,
        model_provider="vllm",
        vllm_chat_model="Qwen/Qwen2.5-7B-Instruct",
        vllm_embedding_model="BAAI/bge-m3",
        vllm_rerank_model="BAAI/bge-reranker-v2-m3",
    )
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["models"]["provider"] == "vllm"
    assert body["models"]["chat_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert body["models"]["embedding_model"] == "BAAI/bge-m3"
    assert body["models"]["rerank_model"] == "BAAI/bge-reranker-v2-m3"
    assert "api_key" not in body["models"]


def test_health_endpoint_check_deps_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    """When `check_deps=true` and a dependency is unreachable, status becomes `degraded`."""
    test_settings = Settings(_env_file=None)
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    async def fake_qdrant(url: str, timeout: float = 1.5) -> DependencyStatus:
        return DependencyStatus(status="ok", target=url)

    async def fake_redis(url: str, timeout: float = 1.5) -> DependencyStatus:
        return DependencyStatus(status="unreachable", target=url, detail="ConnectionRefusedError")

    monkeypatch.setattr(health_module, "_probe_qdrant", fake_qdrant)
    monkeypatch.setattr(health_module, "_probe_redis", fake_redis)

    with TestClient(app) as client:
        resp = client.get("/health?check_deps=true")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["dependencies"]["qdrant"]["status"] == "ok"
    assert body["dependencies"]["redis"]["status"] == "unreachable"
