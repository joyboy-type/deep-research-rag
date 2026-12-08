"""Unit tests for LangGraph DeepResearch StateGraph: routing, rewrite loop, 3-round circuit breaker."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator

import pytest

from agents.graph import DeepResearchAgent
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


class _ScriptedLLM:
    """Deterministic scripted LLM for testing sufficiency retry & 3-round circuit breaker."""

    def __init__(self, *, pass_on_check_call: int = 1) -> None:
        self.pass_on_check_call = pass_on_check_call
        self.check_calls = 0
        self.rewrite_calls = 0

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if "检索充分性评估器" in system_prompt:
            self.check_calls += 1
            if self.check_calls >= self.pass_on_check_call:
                return '{"sufficient": true, "reason": "证据充分"}', 50, 20
            return '{"sufficient": false, "reason": "缺少行业对比数据"}', 50, 20

        if "检索查询改写专家" in system_prompt:
            self.rewrite_calls += 1
            return f"2025 Q4 云算力 营收 毛利率 补搜第{self.rewrite_calls}轮", 40, 15

        return "2025 Q4 云算力营收为 142.8 亿元 [1]，毛利率 41.2% [1]。", 100, 40

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        for tok in ["2025 Q4 ", "营收 142.8 亿元 ", "[1]。"]:
            yield tok


@pytest.mark.asyncio
async def test_graph_direct_chat_bypasses_retrieval() -> None:
    store = QdrantVectorStore(embedder=_HashEmbedder(), collection_name="test_g1", in_memory=True)
    retriever = HybridRetriever(vector_store=store)
    agent = DeepResearchAgent(MCPToolRegistry(retriever), _ScriptedLLM())

    result = await agent.run("你好！", thread_id="t-direct")
    assert result["route"] == "direct_chat"
    assert result["iteration"] == 0
    assert result["citations"] == []
    await store.close()


@pytest.mark.asyncio
async def test_graph_rewrite_loop_and_citations() -> None:
    store = QdrantVectorStore(embedder=_HashEmbedder(), collection_name="test_g2", in_memory=True)
    retriever = HybridRetriever(vector_store=store, reranker=LexicalOverlapReranker())
    await retriever.ingest_markdown(
        "# 2025 财报\n\n云算力 Q4 营收 142.8 亿元，毛利率 41.2%。", source="q4.md"
    )

    llm = _ScriptedLLM(pass_on_check_call=2)
    agent = DeepResearchAgent(MCPToolRegistry(retriever), llm, max_iterations=3)

    result = await agent.run("2025 Q4 云算力营收和毛利率是多少？", thread_id="t-retry")
    assert result["iteration"] == 2
    assert len(result["rewrite_history"]) == 1
    assert "[1]" in result["answer"]
    assert len(result["citations"]) >= 1
    assert result["citations"][0]["source"] == "q4.md"
    await store.close()


@pytest.mark.asyncio
async def test_graph_three_round_circuit_breaker() -> None:
    """Even if sufficiency never passes, the graph MUST stop at max_iterations=3."""
    store = QdrantVectorStore(embedder=_HashEmbedder(), collection_name="test_g3", in_memory=True)
    retriever = HybridRetriever(vector_store=store)
    await retriever.ingest_markdown("# 摘要\n\n部分数据记录。", source="partial.md")

    # Never pass sufficiency check -> circuit breaker must terminate at round 3
    llm = _ScriptedLLM(pass_on_check_call=99)
    agent = DeepResearchAgent(MCPToolRegistry(retriever), llm, max_iterations=3)

    result = await agent.run("对比全行业2025年最新云算力增速", thread_id="t-breaker")
    assert result["route"] == "hybrid_research"
    assert result["iteration"] == 3
    assert len(result["rewrite_history"]) == 2
    assert any("circuit_breaker_at_round_3" in s for s in result["status_log"])
    await store.close()
