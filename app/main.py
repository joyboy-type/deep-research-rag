"""FastAPI application factory and entrypoint (default port: 8001)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from redis.asyncio import Redis

from agents.checkpointer import RedisCheckpointSaver
from agents.graph import DeepResearchAgent, OpenAICompatibleAgentLLM
from api.chat import router as chat_router
from api.health import router as health_router
from api.retrieval import router as retrieval_router
from core.config import Settings, get_settings
from core.llm import ModelClientFactory
from core.rag.parent_store import RedisParentStore
from core.rag.reranker import BGERerankerClient
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import OpenAICompatibleEmbedder, QdrantVectorStore
from mcp_servers.kb_server import MCPToolRegistry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared runtime objects on startup and release on shutdown."""
    settings = get_settings()
    factory = ModelClientFactory(settings)
    redis_client = Redis.from_url(settings.redis_url, decode_responses=False)
    vector_store = QdrantVectorStore(
        embedder=OpenAICompatibleEmbedder(factory),
        settings=settings,
    )
    retriever = HybridRetriever(
        vector_store=vector_store,
        parent_store=RedisParentStore(redis_client),
        reranker=BGERerankerClient(factory),
    )
    tools = MCPToolRegistry(retriever)
    checkpointer = RedisCheckpointSaver(redis_client)
    agent = DeepResearchAgent(
        tools=tools,
        llm=OpenAICompatibleAgentLLM(factory),
        checkpointer=checkpointer,
    )

    app.state.settings = settings
    app.state.model_factory = factory
    app.state.redis_client = redis_client
    app.state.retriever = retriever
    app.state.agent = agent
    try:
        yield
    finally:
        await vector_store.close()
        await redis_client.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved = settings or get_settings()
    application = FastAPI(
        title="Enterprise Hybrid RAG & DeepResearch Agent Engine",
        version=resolved.app_version,
        description=(
            "Production-grade Hybrid RAG (Parent-Child + Qdrant BGE-M3 + BM25 + RRF + "
            "BGE-Reranker) and LangGraph + MCP DeepResearch backend."
        ),
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(health_router)
    application.include_router(retrieval_router)
    application.include_router(chat_router)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run("app.main:app", host=cfg.app_host, port=cfg.app_port, reload=True)
