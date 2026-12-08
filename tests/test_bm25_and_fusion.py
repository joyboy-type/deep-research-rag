"""Unit & integration tests for BM25, Qdrant in-memory dense store, and RRF fusion."""

from __future__ import annotations

import math

import pytest

from core.rag.bm25 import BM25Index, tokenize_bilingual
from core.rag.fusion import reciprocal_rank_fusion
from core.rag.models import ChildChunk
from core.rag.vector_store import QdrantVectorStore


class _DeterministicHashEmbedder:
    """Zero-network deterministic bag-of-tokens embedder for fast Qdrant integration tests."""

    def __init__(self, dim: int = 32) -> None:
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


def _make_sample_chunks() -> list[ChildChunk]:
    return [
        ChildChunk(
            child_id="doc1::p0::c0",
            parent_id="doc1::p0",
            doc_id="doc1",
            source="report.md",
            heading_path=["财报"],
            content="2025 Q4 云基础设施营收 142.8 亿元，采用 vLLM-0.6.4 推理加速集群。",
            token_count=20,
            chunk_index=0,
        ),
        ChildChunk(
            child_id="doc1::p1::c0",
            parent_id="doc1::p1",
            doc_id="doc1",
            source="report.md",
            heading_path=["故障排查"],
            content="错误码 ERR_QDRANT_503 表示向量库节点连接池耗尽，需调高连接超时。",
            token_count=22,
            chunk_index=0,
        ),
        ChildChunk(
            child_id="doc2::p0::c0",
            parent_id="doc2::p0",
            doc_id="doc2",
            source="arch.md",
            heading_path=["检索架构"],
            content="混合检索结合 BGE-M3 稠密向量与 BM25 稀疏检索，再用 RRF 融合排序。",
            token_count=20,
            chunk_index=0,
        ),
    ]


def test_bm25_exact_code_and_chinese_search() -> None:
    index = BM25Index()
    index.upsert_chunks(_make_sample_chunks())
    assert index.size == 3

    # Exact error-code query must rank the matching chunk first
    hits = index.search("ERR_QDRANT_503 怎么解决", top_k=2)
    assert len(hits) >= 1
    assert hits[0][0].child_id == "doc1::p1::c0"

    # doc_id filter isolates results cleanly
    filtered = index.search("BGE-M3", top_k=5, doc_id="doc1")
    assert all(c.doc_id == "doc1" for c, _ in filtered)


@pytest.mark.asyncio
async def test_qdrant_in_memory_upsert_and_search() -> None:
    store = QdrantVectorStore(
        embedder=_DeterministicHashEmbedder(dim=32),
        collection_name="test_chunks",
        in_memory=True,
    )
    chunks = _make_sample_chunks()
    count = await store.upsert_chunks(chunks)
    assert count == 3

    hits = await store.search("BGE-M3 稠密向量 BM25 RRF", top_k=2)
    assert len(hits) >= 1
    assert hits[0][0].child_id == "doc2::p0::c0"

    filtered = await store.search("营收", top_k=5, doc_id="doc2")
    assert all(c.doc_id == "doc2" for c, _ in filtered)
    await store.close()


def test_rrf_boosts_multi_channel_consensus() -> None:
    chunks = _make_sample_chunks()
    dense_hits = [(chunks[0], 0.91), (chunks[2], 0.85)]
    bm25_hits = [(chunks[2], 8.4), (chunks[1], 6.2)]

    fused = reciprocal_rank_fusion(
        {"dense": dense_hits, "bm25": bm25_hits},
        k=60,
    )
    # chunks[2] appears in BOTH dense (#2) and bm25 (#1), so it must win RRF consensus
    assert fused[0].chunk.child_id == "doc2::p0::c0"
    assert set(fused[0].channels) == {"dense", "bm25"}
    assert fused[0].channel_ranks == {"dense": 2, "bm25": 1}
