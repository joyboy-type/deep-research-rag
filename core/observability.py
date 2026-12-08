"""Lightweight Langfuse-compatible tracing and latency/token accounting for DeepResearch."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from core.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class SpanRecord:
    """Single node/tool execution telemetry record."""

    name: str
    duration_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentTracer:
    """Tracks per-node latency & token usage; optionally forwards traces to Langfuse."""

    def __init__(
        self,
        trace_name: str,
        *,
        thread_id: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.trace_name = trace_name
        self.thread_id = thread_id
        self.spans: list[SpanRecord] = []
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self._start_ts = time.perf_counter()
        self._lf_trace: Any = None
        self._init_langfuse(settings or get_settings())

    def _init_langfuse(self, settings: Settings) -> None:
        if not settings.langfuse_enabled:
            return
        secret = settings.langfuse_secret_key.get_secret_value()
        if not (settings.langfuse_public_key and secret):
            logger.warning("LANGFUSE_ENABLED=true but keys are missing; using local tracer only.")
            return
        try:
            from langfuse import Langfuse  # type: ignore[import-not-found]

            client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=secret,
                host=settings.langfuse_host,
            )
            self._lf_trace = client.trace(name=self.trace_name, session_id=self.thread_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse init skipped (%s); using local tracer only.", exc)

    @contextmanager
    def span(self, name: str, **metadata: Any) -> Iterator[None]:
        """Measure wall-clock latency for a LangGraph node or MCP tool call."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.spans.append(SpanRecord(name=name, duration_ms=elapsed_ms, metadata=metadata))
            if self._lf_trace is not None:
                try:
                    self._lf_trace.span(
                        name=name,
                        metadata={"duration_ms": elapsed_ms, **metadata},
                    )
                except Exception:  # noqa: BLE001
                    pass

    def record_usage(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        """Accumulate LLM prompt/completion token counts."""
        self.prompt_tokens += max(0, prompt_tokens)
        self.completion_tokens += max(0, completion_tokens)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable trace summary for API responses and logs."""
        total_ms = round((time.perf_counter() - self._start_ts) * 1000.0, 2)
        return {
            "trace_name": self.trace_name,
            "thread_id": self.thread_id,
            "total_duration_ms": total_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "spans": [
                {"name": s.name, "duration_ms": s.duration_ms, **s.metadata}
                for s in self.spans
            ],
        }
