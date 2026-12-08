"""Unit tests for MCP knowledge base server and timeout-isolated MCPToolRegistry."""

from __future__ import annotations

import asyncio
import math

import pytest

from core.rag.bm25 import tokenize_bilingual
from core.rag.reranker import LexicalOverlapReranker
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import QdrantVectorStore
from mcp_servers.kb_server import MCPToolRegistry, create_knowledge_base_mcp_server


class _HashEmbedder:
    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for tok in tokenize_bilingual(text):
                vec[sum(ord(ch) for ch in tok) % self._dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


@pytest.mark.asyncio
async def test_mcp_tool_registry_kb_and_web_parallel() -> None:
    store = QdrantVectorStore(embedder=_HashEmbedder(), collection_name="test_mcp", in_memory=True)
    retriever = HybridRetriever(vector_store=store, reranker=LexicalOverlapReranker())
    await retriever.ingest_markdown("# 2025 财报\n\n云算力营收 142.8 亿元。", source="fin.md")

    async def fake_web(query: str, top_k: int = 3) -> list[dict[str, str]]:
        return [
            {
                "title": "行业增速对比",
                "url": "https://example.com/cloud-2025",
                "snippet": "2025 年行业平均云算力营收增速为 19.5%。",
            }
        ]

    registry = MCPToolRegistry(retriever, web_search_fn=fake_web, tool_timeout_seconds=5.0)
    kb_hits, web_hits = await asyncio.gather(
        registry.call_kb_search("云算力营收", top_k=2),
        registry.call_web_search("行业平均增速", top_k=2),
    )

    assert len(kb_hits) == 1
    assert "142.8" in kb_hits[0].parent_content
    assert len(web_hits) == 1
    assert web_hits[0].channels == ["mcp_web"]
    assert web_hits[0].source == "https://example.com/cloud-2025"

    # Standard FastMCP server builds cleanly with registered tools
    server = create_knowledge_base_mcp_server(retriever)
    assert server.name == "hybrid-rag-kb-server"
    await store.close()


@pytest.mark.asyncio
async def test_mcp_tool_timeout_guard() -> None:
    store = QdrantVectorStore(embedder=_HashEmbedder(), collection_name="test_mcp_to", in_memory=True)
    retriever = HybridRetriever(vector_store=store)

    async def slow_web(query: str, top_k: int = 3) -> list[dict[str, str]]:
        await asyncio.sleep(0.5)
        return []

    registry = MCPToolRegistry(retriever, web_search_fn=slow_web, tool_timeout_seconds=0.05)
    with pytest.raises(asyncio.TimeoutError):
        await registry.call_web_search("timeout test")
    await store.close()
