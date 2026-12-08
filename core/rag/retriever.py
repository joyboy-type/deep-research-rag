"""Asyncio Hybrid RAG Retriever: Parent-Child + Qdrant Dense + BM25 + RRF + Rerank + Folding."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from core.rag.bm25 import BM25Index
from core.rag.chunker import ParentChildChunker
from core.rag.fusion import FusedCandidate, reciprocal_rank_fusion
from core.rag.models import ChildChunk, ParentChunk, ParsedDocument, RetrievedChunk
from core.rag.parent_store import InMemoryParentStore, ParentStore
from core.rag.parser import DocumentParser
from core.rag.reranker import RerankerProvider, fold_redundant_chunks
from core.rag.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class HybridRetriever:
    """End-to-end async Hybrid RAG ingestion and retrieval pipeline.

    Supports ablation flags (`use_hybrid`, `use_rerank`, `use_dedup`) so evaluation
    scripts can run controlled Baseline vs Hybrid+Rerank+Folding benchmarks on the exact
    same indexed corpus.
    """

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        *,
        bm25_index: BM25Index | None = None,
        parent_store: ParentStore | None = None,
        reranker: RerankerProvider | None = None,
        parser: DocumentParser | None = None,
        chunker: ParentChildChunker | None = None,
        rrf_k: int = 60,
        dedup_threshold: float = 0.75,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index or BM25Index()
        self.parent_store: ParentStore = parent_store or InMemoryParentStore()
        self.reranker = reranker
        self.parser = parser or DocumentParser()
        self.chunker = chunker or ParentChildChunker()
        self.rrf_k = rrf_k
        self.dedup_threshold = dedup_threshold
        self._parent_count_cache: int = 0

    @property
    def parent_count(self) -> int:
        return self._parent_count_cache

    @property
    def child_count(self) -> int:
        return self.bm25_index.size

    async def ingest_document(self, doc: ParsedDocument) -> tuple[int, int]:
        """Chunk a ParsedDocument and persist parents + index children into Qdrant & BM25."""
        parents, children = self.chunker.chunk(doc)

        # Persist parents (Redis db0 in prod) and index children concurrently
        await asyncio.gather(
            self.parent_store.put_many(parents),
            self.vector_store.upsert_chunks(children),
            asyncio.to_thread(self.bm25_index.upsert_chunks, children),
        )
        self._parent_count_cache = await self.parent_store.count()
        return len(parents), len(children)

    async def ingest_markdown(
        self,
        text: str,
        *,
        source: str = "inline.md",
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, int, int]:
        """Parse and ingest a Markdown document; returns `(doc_id, parent_count, child_count)`."""
        doc = self.parser.parse_markdown(text, source=source, doc_id=doc_id, metadata=metadata)
        p_cnt, c_cnt = await self.ingest_document(doc)
        return doc.doc_id, p_cnt, c_cnt

    async def ingest_file(
        self,
        file_path: str | Path,
        *,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, int, int]:
        """Parse and ingest a local file (Markdown/PDF/DOCX); returns `(doc_id, parents, children)`."""
        doc = await asyncio.to_thread(
            self.parser.parse_file, file_path, doc_id=doc_id, metadata=metadata
        )
        p_cnt, c_cnt = await self.ingest_document(doc)
        return doc.doc_id, p_cnt, c_cnt

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        recall_k: int = 20,
        doc_id: str | None = None,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        use_dedup: bool = True,
    ) -> list[RetrievedChunk]:
        """Execute concurrent dual-channel recall, RRF fusion, reranking, and parent back-tracking."""
        if not query.strip():
            return []

        if use_hybrid:
            dense_hits, bm25_hits = await asyncio.gather(
                self.vector_store.search(query, top_k=recall_k, doc_id=doc_id),
                asyncio.to_thread(self.bm25_index.search, query, top_k=recall_k, doc_id=doc_id),
            )
            fused = reciprocal_rank_fusion(
                {"dense": dense_hits, "bm25": bm25_hits},
                k=self.rrf_k,
            )
        else:
            dense_hits = await self.vector_store.search(query, top_k=recall_k, doc_id=doc_id)
            fused = [
                FusedCandidate(
                    chunk=chunk,
                    rrf_score=score,
                    channels=["dense"],
                    channel_ranks={"dense": rank},
                )
                for rank, (chunk, score) in enumerate(dense_hits, start=1)
            ]

        if not fused:
            return []

        # Optional cross-encoder reranking with graceful degradation on network/timeout failure
        rerank_scores: dict[int, float] = {}
        ordered_indices = list(range(len(fused)))
        if use_rerank and self.reranker is not None:
            try:
                docs_for_rerank = [cand.chunk.content for cand in fused]
                ranked_pairs = await self.reranker.rerank(query, docs_for_rerank)
                if ranked_pairs:
                    ordered_indices = [idx for idx, _ in ranked_pairs]
                    rerank_scores = dict(ranked_pairs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reranker failed (%s); degrading gracefully to RRF order", exc)

        # Back-track each hit child chunk to its full ParentChunk context via ParentStore
        parent_ids = [fused[idx].chunk.parent_id for idx in ordered_indices]
        parents_map = await self.parent_store.get_many(parent_ids)

        assembled: list[RetrievedChunk] = []
        for idx in ordered_indices:
            cand = fused[idx]
            child: ChildChunk = cand.chunk
            parent = parents_map.get(child.parent_id)
            parent_content = parent.content if parent is not None else child.content
            r_score = rerank_scores.get(idx)
            assembled.append(
                RetrievedChunk(
                    child_id=child.child_id,
                    parent_id=child.parent_id,
                    doc_id=child.doc_id,
                    source=child.source,
                    heading_path=child.heading_path,
                    child_content=child.content,
                    parent_content=parent_content,
                    score=r_score if r_score is not None else cand.rrf_score,
                    channels=list(cand.channels),
                    rerank_score=r_score,
                    folded_count=1,
                    metadata=child.metadata,
                )
            )

        if use_dedup:
            return fold_redundant_chunks(
                assembled,
                top_k=top_k,
                similarity_threshold=self.dedup_threshold,
            )
        return assembled[:top_k]
