"""LangGraph state definition for the DeepResearch multi-hop RAG agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

RouteType = Literal["direct_chat", "kb_only", "hybrid_research"]


class DeepResearchState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes and persisted by Redis Checkpointer."""

    question: str
    current_query: str
    doc_id: str | None
    route: RouteType
    iteration: int
    max_iterations: int
    evidence: list[dict[str, Any]]
    sufficiency_passed: bool
    sufficiency_reason: str
    rewrite_history: list[str]
    answer: str
    citations: list[dict[str, Any]]
    status_log: list[str]
