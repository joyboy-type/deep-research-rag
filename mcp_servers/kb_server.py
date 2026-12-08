"""MCP Server decoupling local Hybrid RAG knowledge base & web/doc tools via standard MCP SDK."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from core.rag.models import RetrievedChunk
from core.rag.retriever import HybridRetriever


def create_knowledge_base_mcp_server(retriever: HybridRetriever) -> Any:
    """Build a standard Model Context Protocol (MCP) FastMCP server exposing KB tools.

    Can be run over stdio or Streamable HTTP to decouple retrieval tools from the Agent layer.
    """
    try:
        # mcp >= 2.0
        from mcp.server.mcpserver import MCPServer as _MCPServer
    except ImportError:
        # mcp 1.x compatibility
        from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

    mcp = _MCPServer("hybrid-rag-kb-server")

    @mcp.tool()
    async def search_knowledge_base(
        query: str,
        top_k: int = 5,
        doc_id: str | None = None,
    ) -> str:
        """Search the enterprise hybrid knowledge base (Qdrant BGE-M3 + BM25 + Rerank)."""
        chunks = await retriever.retrieve(query, top_k=top_k, doc_id=doc_id)
        return json.dumps([c.model_dump() for c in chunks], ensure_ascii=False)

    @mcp.tool()
    async def get_kb_stats() -> str:
        """Return current indexed Parent/Child chunk counts in the knowledge base."""
        return json.dumps(
            {
                "parent_count": retriever.parent_count,
                "child_count": retriever.child_count,
            },
            ensure_ascii=False,
        )

    return mcp


WebSearchFn = Callable[[str, int], Awaitable[list[dict[str, str]]]]


async def _default_mock_web_search(query: str, top_k: int = 3) -> list[dict[str, str]]:
    """Safe offline fallback when no external web search provider is configured."""
    return []


class MCPToolRegistry:
    """Unified async tool dispatcher following MCP tool semantics with timeout isolation.

    In production, each tool can point to an external MCP server over stdio/SSE; in
    single-process or test deployments, it invokes the same typed tool handlers in-process
    with identical JSON schemas and per-tool timeout guards.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        web_search_fn: WebSearchFn | None = None,
        tool_timeout_seconds: float = 15.0,
    ) -> None:
        self._retriever = retriever
        self._web_search_fn = web_search_fn or _default_mock_web_search
        self._timeout = tool_timeout_seconds

    async def call_kb_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Invoke the `search_knowledge_base` MCP tool with timeout protection."""
        import asyncio

        return await asyncio.wait_for(
            self._retriever.retrieve(query, top_k=top_k, doc_id=doc_id),
            timeout=self._timeout,
        )

    async def call_web_search(self, query: str, *, top_k: int = 3) -> list[RetrievedChunk]:
        """Invoke the `web_search` MCP tool and normalize results into RetrievedChunk format."""
        import asyncio

        raw_items = await asyncio.wait_for(
            self._web_search_fn(query, top_k),
            timeout=self._timeout,
        )
        normalized: list[RetrievedChunk] = []
        for idx, item in enumerate(raw_items[:top_k]):
            url = item.get("url", f"web://{idx}")
            title = item.get("title", "Web Result")
            snippet = item.get("snippet", item.get("content", ""))
            if not snippet:
                continue
            normalized.append(
                RetrievedChunk(
                    child_id=f"web::{idx}::{hash(url) & 0xFFFF:x}",
                    parent_id=f"web::{url}",
                    doc_id=f"web::{url}",
                    source=url,
                    heading_path=[title],
                    child_content=snippet,
                    parent_content=snippet,
                    score=float(item.get("score", 0.5)),
                    channels=["mcp_web"],
                    metadata={"title": title, "url": url},
                )
            )
        return normalized
