"""API tests for `/api/v1/research` (JSON) and `/api/v1/research/stream` (SSE)."""

from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from agents.graph import DeepResearchAgent
from api.chat import get_agent
from app.main import create_app
from core.config import Settings
from core.rag.bm25 import tokenize_bilingual
from core.rag.reranker import LexicalOverlapReranker
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import QdrantVectorStore
from mcp_servers.kb_server import MCPToolRegistry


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


class _StubStreamLLM:
    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if "检索充分性评估器" in system_prompt:
            return '{"sufficient": true, "reason": "ok"}', 30, 10
        return "2025 Q4 云算力营收 142.8 亿元 [1]。", 80, 20

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        for piece in ["2025 Q4 ", "云算力营收 ", "142.8 亿元 ", "[1]。"]:
            yield piece


def _build_test_client() -> TestClient:
    import asyncio

    store = QdrantVectorStore(embedder=_HashEmbedder(), collection_name="test_sse", in_memory=True)
    retriever = HybridRetriever(vector_store=store, reranker=LexicalOverlapReranker())
    asyncio.run(
        retriever.ingest_markdown("# 财报\n\n2025 Q4 云算力营收 142.8 亿元。", source="q4.md")
    )
    agent = DeepResearchAgent(MCPToolRegistry(retriever), _StubStreamLLM())

    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_agent] = lambda: agent
    return TestClient(app)


def test_research_json_and_sse_stream_endpoints() -> None:
    with _build_test_client() as client:
        # 1. JSON endpoint
        resp = client.post(
            "/api/v1/research",
            json={"question": "2025 Q4 云算力营收是多少？", "thread_id": "sess-json"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "[1]" in body["answer"]
        assert body["iterations"] == 1
        assert len(body["citations"]) >= 1
        assert body["trace"]["thread_id"] == "sess-json"

        # 2. SSE streaming endpoint
        sse_resp = client.post(
            "/api/v1/research/stream",
            json={"question": "2025 Q4 云算力营收是多少？", "thread_id": "sess-sse"},
        )
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]

        events: list[tuple[str, dict]] = []
        raw_blocks = [b.strip() for b in sse_resp.text.split("\n\n") if b.strip()]
        for block in raw_blocks:
            ev_name = ""
            ev_data = {}
            for line in block.split("\n"):
                if line.startswith("event: "):
                    ev_name = line[len("event: ") :].strip()
                elif line.startswith("data: "):
                    ev_data = json.loads(line[len("data: ") :])
            events.append((ev_name, ev_data))

        event_names = [name for name, _ in events]
        assert "status" in event_names
        assert "citations" in event_names
        assert "token" in event_names
        assert event_names[-1] == "done"

        streamed_text = "".join(data["content"] for name, data in events if name == "token")
        assert "142.8 亿元 [1]" in streamed_text
