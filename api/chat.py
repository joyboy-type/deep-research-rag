"""FastAPI endpoints for DeepResearch (JSON & low-TTFT Server-Sent Events streaming)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agents.graph import DeepResearchAgent
from core.config import Settings, get_settings
from core.observability import AgentTracer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["research"])


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User research question")
    thread_id: str = Field(default="default", min_length=1, description="Session ID for checkpointing")
    doc_id: str | None = Field(default=None, description="Optional document scope filter")


class ResearchResponse(BaseModel):
    thread_id: str
    route: str
    iterations: int
    rewrite_history: list[str]
    answer: str
    citations: list[dict[str, Any]]
    trace: dict[str, Any]


def get_agent(request: Request) -> DeepResearchAgent:
    """Resolve the shared DeepResearchAgent from FastAPI application state."""
    agent: DeepResearchAgent | None = getattr(request.app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="DeepResearchAgent is not initialized")
    return agent


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a standard Server-Sent Events frame (`event: ...\\ndata: ...\\n\\n`)."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/research", response_model=ResearchResponse, summary="Run DeepResearch (JSON)")
async def run_research(
    payload: ResearchRequest,
    agent: DeepResearchAgent = Depends(get_agent),
    settings: Settings = Depends(get_settings),
) -> ResearchResponse:
    tracer = AgentTracer("deep_research", thread_id=payload.thread_id, settings=settings)
    result = await agent.run(
        payload.question,
        thread_id=payload.thread_id,
        doc_id=payload.doc_id,
        tracer=tracer,
    )
    return ResearchResponse(
        thread_id=payload.thread_id,
        route=str(result.get("route", "kb_only")),
        iterations=int(result.get("iteration", 0)),
        rewrite_history=list(result.get("rewrite_history", [])),
        answer=str(result.get("answer", "")),
        citations=list(result.get("citations", [])),
        trace=tracer.summary(),
    )


@router.post("/research/stream", summary="Run DeepResearch with SSE streaming & [ref] citations")
async def stream_research(
    request: Request,
    payload: ResearchRequest,
    agent: DeepResearchAgent = Depends(get_agent),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    tracer = AgentTracer("deep_research_sse", thread_id=payload.thread_id, settings=settings)

    async def event_generator() -> AsyncIterator[str]:
        stream_iter = agent.stream_research(
            payload.question,
            thread_id=payload.thread_id,
            doc_id=payload.doc_id,
            tracer=tracer,
        )
        try:
            async for item in stream_iter:
                # Immediately abort upstream LLM generation if the client closed the connection
                if await request.is_disconnected():
                    logger.info("SSE client disconnected for thread_id=%s; cancelling stream.", payload.thread_id)
                    break
                yield _format_sse(item["event"], item["data"])
        except asyncio.CancelledError:
            logger.info("SSE stream cancelled for thread_id=%s.", payload.thread_id)
            raise
        except Exception as exc:  # noqa: BLE001
            yield _format_sse("error", {"detail": str(exc), "type": type(exc).__name__})
        finally:
            await stream_iter.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
