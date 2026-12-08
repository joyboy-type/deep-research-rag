"""Hardening integration tests: real PDF table parsing, real MCP stdio client-server, SSE disconnect."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

from agents.graph import DeepResearchAgent
from api.chat import ResearchRequest, stream_research
from core.config import Settings
from core.rag.chunker import ParentChildChunker
from core.rag.parser import DocumentParser
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import QdrantVectorStore
from eval.run_benchmark import OfflineSemanticHashEmbedder
from mcp_servers.kb_server import MCPToolRegistry


def _create_real_financial_pdf(pdf_path: Path) -> None:
    """Create a genuine binary PDF containing body text and a structured financial table."""
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
    styles = getSampleStyleSheet()
    elements = [
        Paragraph("2025 Q4 Cloud Infrastructure Financial Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph(
            "CLUSTER-A9000 drove 28.4% YoY revenue growth in Q4 2025 with 41.2% gross margin.",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Table(
            [
                ["Quarter", "Revenue_B_RMB", "YoY_Growth", "Gross_Margin", "P95_TTFT"],
                ["2025 Q1", "112.0", "18.2%", "36.5%", "520ms"],
                ["2025 Q2", "121.5", "21.0%", "38.1%", "460ms"],
                ["2025 Q3", "133.2", "24.6%", "39.8%", "410ms"],
                ["2025 Q4", "142.8", "28.4%", "41.2%", "340ms"],
            ],
            style=TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ]
            ),
        ),
    ]
    doc.build(elements)


def test_real_binary_pdf_table_parsing_and_parent_child_chunking(tmp_path: Path) -> None:
    """Verify real PDF table extraction preserves headers & rows into Parent-Child chunks."""
    pdf_path = tmp_path / "q4_financials.pdf"
    _create_real_financial_pdf(pdf_path)
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000

    parser = DocumentParser()
    parsed = parser.parse_file(pdf_path)
    assert parsed.metadata.get("parser") in {"docling", "pdfplumber"}

    table_blocks = [b for b in parsed.blocks if b.block_type == "table"]
    assert len(table_blocks) == 1
    assert table_blocks[0].table_headers == [
        "Quarter",
        "Revenue_B_RMB",
        "YoY_Growth",
        "Gross_Margin",
        "P95_TTFT",
    ]
    assert "142.8" in table_blocks[0].content
    assert "340ms" in table_blocks[0].content

    chunker = ParentChildChunker(parent_max_tokens=512, child_max_tokens=64, child_overlap_tokens=8)
    parents, children = chunker.chunk(parsed)
    assert any(p.has_table for p in parents)
    table_children = [c for c in children if c.is_table]
    assert len(table_children) >= 1
    for tc in table_children:
        assert "Quarter" in tc.content and "Revenue_B_RMB" in tc.content


@pytest.mark.asyncio
async def test_real_mcp_stdio_client_server_roundtrip() -> None:
    """Spawn the real MCP stdio server subprocess and call tools via official `mcp.ClientSession`."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_servers.stdio_server", "--demo-corpus"],
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            tool_names = {t.name for t in tools_resp.tools}
            assert "search_knowledge_base" in tool_names
            assert "get_kb_stats" in tool_names

            call_resp = await session.call_tool(
                "search_knowledge_base",
                arguments={"query": "ERR_VLLM_OOM", "top_k": 2},
            )
            assert call_resp.content
            raw_json = getattr(call_resp.content[0], "text", "")
            hits = json.loads(raw_json)
            assert len(hits) >= 1
            assert "ERR_VLLM_OOM" in hits[0]["parent_content"]


@pytest.mark.asyncio
async def test_sse_client_disconnect_cancels_upstream_llm_stream() -> None:
    """When the SSE client disconnects mid-stream, upstream token generation MUST stop immediately."""

    class _CountingLLM:
        def __init__(self) -> None:
            self.tokens_yielded = 0
            self.closed = False

        async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
            return '{"sufficient": true, "reason": "ok"}', 10, 5

        async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
            try:
                for i in range(50):
                    self.tokens_yielded += 1
                    yield f"tok_{i} "
            finally:
                self.closed = True

    class _DisconnectAfterNRequest:
        def __init__(self, disconnect_after: int) -> None:
            self._checks = 0
            self._limit = disconnect_after

        async def is_disconnected(self) -> bool:
            self._checks += 1
            return self._checks > self._limit

    store = QdrantVectorStore(
        embedder=OfflineSemanticHashEmbedder(dim=32),
        collection_name="test_disc",
        in_memory=True,
    )
    retriever = HybridRetriever(vector_store=store)
    llm = _CountingLLM()
    agent = DeepResearchAgent(MCPToolRegistry(retriever), llm)

    # Allow 3 frames (status + citations + 1 token), then simulate client closing the browser tab
    fake_request: Any = _DisconnectAfterNRequest(disconnect_after=3)
    response = await stream_research(
        request=fake_request,
        payload=ResearchRequest(question="你好", thread_id="disc-test"),
        agent=agent,
        settings=Settings(_env_file=None),
    )

    chunks: list[str] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk if isinstance(chunk, str) else chunk.decode("utf-8"))

    # Upstream stream must have been aborted early (< 50 tokens) and properly closed
    assert llm.tokens_yielded < 10
    assert llm.closed is True
    await store.close()
