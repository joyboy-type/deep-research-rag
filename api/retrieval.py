"""FastAPI router for document ingestion and Hybrid RAG retrieval."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from core.rag.models import RetrievedChunk
from core.rag.retriever import HybridRetriever

router = APIRouter(prefix="/api/v1", tags=["retrieval"])


class IngestMarkdownRequest(BaseModel):
    content: str = Field(..., min_length=1, description="Markdown document text")
    source: str = Field(default="inline.md", min_length=1)
    doc_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    doc_id: str
    parent_count: int
    child_count: int


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    recall_k: int = Field(default=20, ge=1, le=100)
    doc_id: str | None = None
    use_hybrid: bool = True
    use_rerank: bool = True
    use_dedup: bool = True


class RetrieveResponse(BaseModel):
    query: str
    total: int
    results: list[RetrievedChunk]


def get_retriever(request: Request) -> HybridRetriever:
    """Resolve the shared HybridRetriever instance from FastAPI app state."""
    retriever: HybridRetriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="HybridRetriever is not initialized")
    return retriever


@router.post("/ingest", response_model=IngestResponse, summary="Ingest Markdown into Hybrid RAG")
async def ingest_markdown(
    payload: IngestMarkdownRequest,
    retriever: HybridRetriever = Depends(get_retriever),
) -> IngestResponse:
    doc_id, parent_count, child_count = await retriever.ingest_markdown(
        payload.content,
        source=payload.source,
        doc_id=payload.doc_id,
        metadata=payload.metadata,
    )
    return IngestResponse(
        doc_id=doc_id,
        parent_count=parent_count,
        child_count=child_count,
    )


@router.post("/retrieve", response_model=RetrieveResponse, summary="Run Hybrid RAG retrieval")
async def retrieve_chunks(
    payload: RetrieveRequest,
    retriever: HybridRetriever = Depends(get_retriever),
) -> RetrieveResponse:
    results = await retriever.retrieve(
        payload.query,
        top_k=payload.top_k,
        recall_k=payload.recall_k,
        doc_id=payload.doc_id,
        use_hybrid=payload.use_hybrid,
        use_rerank=payload.use_rerank,
        use_dedup=payload.use_dedup,
    )
    return RetrieveResponse(
        query=payload.query,
        total=len(results),
        results=results,
    )
