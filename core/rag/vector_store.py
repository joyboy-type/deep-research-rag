"""Async Qdrant HNSW vector store + OpenAI/vLLM BGE-M3 embedding adapter."""

from __future__ import annotations

import uuid
from typing import Protocol, runtime_checkable

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from core.config import Settings, get_settings
from core.llm import ModelClientFactory
from core.rag.models import ChildChunk

_CHILD_UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _child_point_id(child_id: str) -> str:
    """Map arbitrary string `child_id` to a deterministic UUID5 for idempotent Qdrant upserts."""
    return str(uuid.uuid5(_CHILD_UUID_NAMESPACE, child_id))


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for async dense text embedding (BGE-M3 via vLLM or OpenAI-compatible API)."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class OpenAICompatibleEmbedder:
    """Calls OpenAI-compatible `/embeddings` endpoint (works with both OpenAI and local vLLM BGE-M3)."""

    def __init__(self, factory: ModelClientFactory | None = None, batch_size: int = 32) -> None:
        self._factory = factory or ModelClientFactory()
        self._batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        cfg = self._factory.embedding_config()
        client = self._factory.create_embedding_client()
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                resp = await client.embeddings.create(model=cfg.model, input=batch)
                ordered = sorted(resp.data, key=lambda item: item.index)
                vectors.extend(item.embedding for item in ordered)
        finally:
            await client.close()
        return vectors


class QdrantVectorStore:
    """Async Qdrant HNSW vector store for ChildChunks.

    Supports both production Qdrant server (`http://localhost:6333`) and in-memory
    Qdrant (`location=":memory:"`) for zero-dependency integration testing.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        *,
        settings: Settings | None = None,
        collection_name: str | None = None,
        in_memory: bool = False,
    ) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder
        self._collection = collection_name or self._settings.qdrant_collection
        self._in_memory = in_memory
        if in_memory:
            self._client = AsyncQdrantClient(location=":memory:")
        else:
            api_key = self._settings.qdrant_api_key.get_secret_value() or None
            self._client = AsyncQdrantClient(
                url=self._settings.qdrant_url,
                api_key=api_key,
                check_compatibility=False,
            )
        self._initialized_dim: int | None = None

    async def ensure_collection(self, vector_dim: int) -> None:
        """Create the HNSW cosine collection if it does not yet exist."""
        if self._initialized_dim == vector_dim:
            return
        exists = await self._client.collection_exists(self._collection)
        if not exists:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=qmodels.VectorParams(
                    size=vector_dim,
                    distance=qmodels.Distance.COSINE,
                ),
                hnsw_config=qmodels.HnswConfigDiff(m=16, ef_construct=128),
            )
        self._initialized_dim = vector_dim

    async def upsert_chunks(self, chunks: list[ChildChunk]) -> int:
        """Embed and upsert ChildChunks idempotently into Qdrant."""
        if not chunks:
            return 0

        vectors = await self._embedder.embed([c.content for c in chunks])
        if not vectors:
            return 0

        await self.ensure_collection(len(vectors[0]))
        points = [
            qmodels.PointStruct(
                id=_child_point_id(chunk.child_id),
                vector=vec,
                payload=chunk.model_dump(),
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        await self._client.upsert(collection_name=self._collection, points=points, wait=True)
        return len(points)

    async def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        doc_id: str | None = None,
    ) -> list[tuple[ChildChunk, float]]:
        """Run async dense HNSW vector search and return `(ChildChunk, cosine_score)` pairs."""
        if not query.strip():
            return []
        exists = await self._client.collection_exists(self._collection)
        if not exists:
            return []

        vectors = await self._embedder.embed([query])
        if not vectors:
            return []

        query_filter = None
        if doc_id is not None:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="doc_id",
                        match=qmodels.MatchValue(value=doc_id),
                    )
                ]
            )

        response = await self._client.query_points(
            collection_name=self._collection,
            query=vectors[0],
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[tuple[ChildChunk, float]] = []
        for point in response.points:
            if point.payload:
                chunk = ChildChunk.model_validate(point.payload)
                results.append((chunk, float(point.score)))
        return results

    async def close(self) -> None:
        await self._client.close()
