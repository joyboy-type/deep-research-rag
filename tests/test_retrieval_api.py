"""API tests for `/api/v1/ingest` and `/api/v1/retrieve` endpoints."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from api.retrieval import get_retriever
from app.main import create_app
from core.config import Settings
from core.rag.bm25 import tokenize_bilingual
from core.rag.reranker import LexicalOverlapReranker
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import QdrantVectorStore


class _DeterministicHashEmbedder:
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


def test_ingest_and_retrieve_api_roundtrip() -> None:
    store = QdrantVectorStore(
        embedder=_DeterministicHashEmbedder(),
        collection_name="test_api_chunks",
        in_memory=True,
    )
    test_retriever = HybridRetriever(vector_store=store, reranker=LexicalOverlapReranker())

    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_retriever] = lambda: test_retriever

    with TestClient(app) as client:
        ingest_resp = client.post(
            "/api/v1/ingest",
            json={
                "source": "q4_summary.md",
                "content": (
                    "# 2025 Q4 摘要\n\n"
                    "| 业务线 | 营收(亿元) |\n"
                    "| --- | --- |\n"
                    "| AI推理云 | 142.8 |\n"
                ),
            },
        )
        assert ingest_resp.status_code == 200
        ingest_body = ingest_resp.json()
        assert ingest_body["parent_count"] == 1
        assert ingest_body["child_count"] >= 1

        search_resp = client.post(
            "/api/v1/retrieve",
            json={
                "query": "AI推理云 营收",
                "top_k": 3,
                "use_hybrid": True,
                "use_rerank": True,
                "use_dedup": True,
            },
        )
        assert search_resp.status_code == 200
        search_body = search_resp.json()
        assert search_body["total"] >= 1
        assert "142.8" in search_body["results"][0]["parent_content"]
