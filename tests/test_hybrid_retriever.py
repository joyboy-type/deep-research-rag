"""Integration tests for HybridRetriever: concurrent recall, RRF, rerank, parent backtrack, dedup."""

from __future__ import annotations

import math

import pytest

from core.rag.bm25 import tokenize_bilingual
from core.rag.chunker import ParentChildChunker
from core.rag.reranker import LexicalOverlapReranker, fold_redundant_chunks
from core.rag.models import RetrievedChunk
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import QdrantVectorStore


class _DeterministicHashEmbedder:
    def __init__(self, dim: int = 48) -> None:
        self._dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for tok in tokenize_bilingual(text):
                idx = sum(ord(ch) for ch in tok) % self._dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class _FailingReranker:
    async def rerank(
        self, query: str, documents: list[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]]:
        raise TimeoutError("vLLM reranker timed out")


DOC_REPORT = """# 2025 云算力业务年报

## 核心指标

2025 年 Q4 营收达到 142.8 亿元，毛利率 41.2%。
集群代号 CLUSTER-A9000 采用双卡 4090 推理加速，支持 BGE-M3 与 BGE-Reranker-v2-m3。

| 指标 | 2025 Q3 | 2025 Q4 |
| --- | --- | --- |
| 营收(亿元) | 133.2 | 142.8 |
| 毛利率 | 39.8% | 41.2% |

## 故障预案

当出现错误码 ERR_VLLM_OOM 时，系统自动触发 KV Cache 压缩并限制最大并发请求数。
"""


@pytest.mark.asyncio
async def test_hybrid_retriever_end_to_end_and_parent_backtracking() -> None:
    store = QdrantVectorStore(
        embedder=_DeterministicHashEmbedder(),
        collection_name="test_hybrid",
        in_memory=True,
    )
    retriever = HybridRetriever(
        vector_store=store,
        reranker=LexicalOverlapReranker(),
        chunker=ParentChildChunker(parent_max_tokens=512, child_max_tokens=64, child_overlap_tokens=8),
    )

    doc_id, p_cnt, c_cnt = await retriever.ingest_markdown(DOC_REPORT, source="annual_2025.md")
    assert doc_id.startswith("doc_")
    assert p_cnt >= 1
    assert c_cnt >= 2

    hits = await retriever.retrieve("CLUSTER-A9000 2025 Q4 营收是多少", top_k=3)
    assert len(hits) >= 1
    top = hits[0]
    assert top.doc_id == doc_id
    # Parent content must contain the broader context including the table
    assert "142.8" in top.parent_content
    assert top.rerank_score is not None
    assert "dense" in top.channels or "bm25" in top.channels

    await store.close()


@pytest.mark.asyncio
async def test_hybrid_retriever_graceful_reranker_fallback() -> None:
    store = QdrantVectorStore(
        embedder=_DeterministicHashEmbedder(),
        collection_name="test_fallback",
        in_memory=True,
    )
    retriever = HybridRetriever(vector_store=store, reranker=_FailingReranker())
    await retriever.ingest_markdown(DOC_REPORT, source="annual_2025.md")

    # Even if reranker times out, retrieval must degrade gracefully to RRF results
    hits = await retriever.retrieve("ERR_VLLM_OOM 怎么处理", top_k=2)
    assert len(hits) >= 1
    assert hits[0].rerank_score is None
    assert "ERR_VLLM_OOM" in hits[0].parent_content
    await store.close()


def test_fold_redundant_chunks_collapses_same_parent_and_near_duplicates() -> None:
    c1 = RetrievedChunk(
        child_id="d1::p0::c0",
        parent_id="d1::p0",
        doc_id="d1",
        source="a.md",
        child_content="child 0",
        parent_content="2025 Q4 营收 142.8 亿元，毛利率 41.2%",
        score=0.95,
        channels=["dense"],
    )
    # Same parent as c1 -> should fold into c1 and merge channel "bm25"
    c2 = RetrievedChunk(
        child_id="d1::p0::c1",
        parent_id="d1::p0",
        doc_id="d1",
        source="a.md",
        child_content="child 1",
        parent_content="2025 Q4 营收 142.8 亿元，毛利率 41.2%",
        score=0.90,
        channels=["bm25"],
    )
    # Different parent in same doc, nearly identical text -> should fold into c1
    c3 = RetrievedChunk(
        child_id="d1::p1::c0",
        parent_id="d1::p1",
        doc_id="d1",
        source="a.md",
        child_content="child dup",
        parent_content="2025 Q4 营收 142.8 亿元，毛利率 41.2% 摘要",
        score=0.85,
        channels=["dense"],
    )
    # Distinct evidence -> must be preserved
    c4 = RetrievedChunk(
        child_id="d2::p0::c0",
        parent_id="d2::p0",
        doc_id="d2",
        source="b.md",
        child_content="distinct",
        parent_content="故障预案：ERR_VLLM_OOM 触发 KV Cache 压缩",
        score=0.80,
        channels=["bm25"],
    )

    folded = fold_redundant_chunks([c1, c2, c3, c4], top_k=5, similarity_threshold=0.7)
    assert len(folded) == 2
    assert folded[0].parent_id == "d1::p0"
    assert folded[0].folded_count == 3
    assert set(folded[0].channels) == {"dense", "bm25"}
    assert folded[1].parent_id == "d2::p0"
    assert folded[1].folded_count == 1
