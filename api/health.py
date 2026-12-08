"""Health check router with fast liveness and optional async dependency probes."""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, Query

from api.schemas import DependencyStatus, HealthResponse, ModelRuntimeInfo
from core.config import Settings, get_settings
from core.llm import ModelClientFactory

router = APIRouter(tags=["health"])


async def _probe_qdrant(qdrant_url: str, timeout: float = 1.5) -> DependencyStatus:
    """Perform a lightweight HTTP liveness probe against Qdrant `/healthz`."""
    target = f"{qdrant_url.rstrip('/')}/healthz"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(target)
        if resp.status_code == 200:
            return DependencyStatus(status="ok", target=qdrant_url)
        return DependencyStatus(
            status="unreachable",
            target=qdrant_url,
            detail=f"HTTP {resp.status_code}",
        )
    except Exception as exc:  # noqa: BLE001
        return DependencyStatus(
            status="unreachable",
            target=qdrant_url,
            detail=type(exc).__name__,
        )


async def _probe_redis(redis_url: str, timeout: float = 1.5) -> DependencyStatus:
    """Perform a zero-dependency async TCP + RESP PING probe against Redis."""
    parsed = urlparse(redis_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 6379
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port),
            timeout=timeout,
        )
        try:
            writer.write(b"*1\r\n$4\r\nPING\r\n")
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if line.startswith(b"+PONG"):
                return DependencyStatus(status="ok", target=redis_url)
            return DependencyStatus(
                status="unreachable",
                target=redis_url,
                detail=f"Unexpected reply: {line!r}",
            )
        finally:
            writer.close()
            await writer.wait_closed()
    except Exception as exc:  # noqa: BLE001
        return DependencyStatus(
            status="unreachable",
            target=redis_url,
            detail=type(exc).__name__,
        )


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(
    check_deps: bool = Query(
        default=False,
        description="When true, concurrently probes Qdrant and Redis connectivity.",
    ),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return service liveness, active model provider config, and optional dependency health."""
    factory = ModelClientFactory(settings)
    summary = factory.summary()

    dependencies: dict[str, DependencyStatus] = {}
    overall_status: str = "ok"

    if check_deps:
        qdrant_res, redis_res = await asyncio.gather(
            _probe_qdrant(settings.qdrant_url),
            _probe_redis(settings.redis_url),
        )
        dependencies["qdrant"] = qdrant_res
        dependencies["redis"] = redis_res
        if any(dep.status != "ok" for dep in dependencies.values()):
            overall_status = "degraded"
    else:
        dependencies["qdrant"] = DependencyStatus(
            status="skipped",
            target=settings.qdrant_url,
        )
        dependencies["redis"] = DependencyStatus(
            status="skipped",
            target=settings.redis_url,
        )

    return HealthResponse(
        status="ok" if overall_status == "ok" else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        env=settings.app_env,
        port=settings.app_port,
        models=ModelRuntimeInfo(
            provider=settings.model_provider,
            chat_model=summary.chat_model,
            chat_base_url=summary.chat_base_url,
            embedding_model=summary.embedding_model,
            embedding_base_url=summary.embedding_base_url,
            rerank_model=summary.rerank_model,
            rerank_base_url=summary.rerank_base_url,
        ),
        dependencies=dependencies,
    )
