"""Data models for structured document parsing, Parent-Child chunking, and retrieval."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ParsedBlock(BaseModel):
    """A single structural block extracted from a document."""

    block_type: Literal["heading", "paragraph", "table", "code"]
    content: str
    heading_path: list[str] = Field(default_factory=list)
    table_headers: list[str] | None = None
    page_number: int | None = None


class ParsedDocument(BaseModel):
    """Structured representation of an ingested document."""

    doc_id: str
    source: str
    title: str
    blocks: list[ParsedBlock] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParentChunk(BaseModel):
    """Coarse-grained context chunk (~1024 tokens) fed to the LLM after child hit."""

    parent_id: str
    doc_id: str
    source: str
    heading_path: list[str] = Field(default_factory=list)
    content: str
    token_count: int = Field(ge=0)
    has_table: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChildChunk(BaseModel):
    """Fine-grained retrieval chunk (~256 tokens) indexed in Qdrant and BM25."""

    child_id: str
    parent_id: str
    doc_id: str
    source: str
    heading_path: list[str] = Field(default_factory=list)
    content: str
    token_count: int = Field(ge=0)
    chunk_index: int = Field(ge=0)
    is_table: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Final retrieval result mapping a matched child chunk back to its parent context."""

    child_id: str
    parent_id: str
    doc_id: str
    source: str
    heading_path: list[str] = Field(default_factory=list)
    child_content: str
    parent_content: str
    score: float
    channels: list[str] = Field(default_factory=list)
    rerank_score: float | None = None
    folded_count: int = Field(default=1, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
