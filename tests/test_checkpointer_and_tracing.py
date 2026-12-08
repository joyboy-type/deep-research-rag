"""Unit tests for RedisCheckpointSaver and AgentTracer observability."""

from __future__ import annotations

import pytest

from agents.checkpointer import RedisCheckpointSaver
from core.config import Settings
from core.observability import AgentTracer


class _FakeAsyncRedis:
    """Minimal in-memory async Redis stub implementing set/get/rpush/lrange/expire."""

    def __init__(self) -> None:
        self._kv: dict[str, bytes] = {}
        self._lists: dict[str, list[bytes]] = {}

    async def set(self, key: str, value: str | bytes, ex: int | None = None) -> bool:
        self._kv[key] = value.encode("utf-8") if isinstance(value, str) else value
        return True

    async def get(self, key: str) -> bytes | None:
        return self._kv.get(key)

    async def rpush(self, key: str, *values: str | bytes) -> int:
        bucket = self._lists.setdefault(key, [])
        for v in values:
            bucket.append(v.encode("utf-8") if isinstance(v, str) else v)
        return len(bucket)

    async def lrange(self, key: str, start: int, end: int) -> list[bytes]:
        bucket = self._lists.get(key, [])
        return bucket[start:] if end == -1 else bucket[start : end + 1]

    async def expire(self, key: str, ttl: int) -> bool:
        return True


@pytest.mark.asyncio
async def test_redis_checkpointer_roundtrip() -> None:
    fake_redis = _FakeAsyncRedis()
    saver = RedisCheckpointSaver(fake_redis, ttl_seconds=600)  # type: ignore[arg-type]

    cfg = {"configurable": {"thread_id": "sess-001", "checkpoint_ns": ""}}
    checkpoint = {
        "v": 1,
        "id": "cp-001",
        "ts": "2026-12-07T12:00:00Z",
        "channel_values": {"query": "2025 Q4 营收", "iteration": 1},
        "channel_versions": {"query": 1},
        "versions_seen": {},
        "pending_sends": [],
    }
    metadata = {"source": "loop", "step": 1}

    saved_cfg = await saver.aput(cfg, checkpoint, metadata, {})  # type: ignore[arg-type]
    await saver.aput_writes(saved_cfg, [("evidence", ["doc1"])], task_id="task-1")

    restored = await saver.aget_tuple(cfg)
    assert restored is not None
    assert restored.checkpoint["id"] == "cp-001"
    assert restored.checkpoint["channel_values"]["query"] == "2025 Q4 营收"
    assert restored.metadata["step"] == 1
    assert restored.pending_writes == [("task-1", "evidence", ["doc1"])]


def test_agent_tracer_records_spans_and_tokens() -> None:
    tracer = AgentTracer("deep_research", thread_id="sess-002", settings=Settings(_env_file=None))
    with tracer.span("route_intent", route="hybrid_research"):
        pass
    tracer.record_usage(prompt_tokens=320, completion_tokens=180)

    summary = tracer.summary()
    assert summary["thread_id"] == "sess-002"
    assert summary["total_tokens"] == 500
    assert len(summary["spans"]) == 1
    assert summary["spans"][0]["name"] == "route_intent"
    assert summary["spans"][0]["route"] == "hybrid_research"
