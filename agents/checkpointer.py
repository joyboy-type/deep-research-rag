"""Redis-backed LangGraph Checkpointer (db0) for multi-turn state persistence & resume."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from langgraph.checkpoint.memory import MemorySaver
from redis.asyncio import Redis


class RedisCheckpointSaver(BaseCheckpointSaver[str]):
    """Async LangGraph Checkpointer persisting session state snapshots in Redis db0.

    Uses JSON + base64 serde envelopes with configurable TTL so long-running deployments
    automatically expire stale conversation snapshots without unbounded memory growth.
    """

    def __init__(
        self,
        redis_client: Redis,
        *,
        key_prefix: str = "deep_research:cp",
        ttl_seconds: int = 86400,
    ) -> None:
        super().__init__()
        self._redis = redis_client
        self._prefix = key_prefix
        self._ttl = ttl_seconds

    def _cp_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return f"{self._prefix}:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

    def _latest_key(self, thread_id: str, checkpoint_ns: str) -> str:
        return f"{self._prefix}:latest:{thread_id}:{checkpoint_ns}"

    def _writes_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return f"{self._prefix}:writes:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

    def _encode(self, obj: Any) -> dict[str, str]:
        type_tag, raw_bytes = self.serde.dumps_typed(obj)
        return {"t": type_tag, "d": base64.b64encode(raw_bytes).decode("ascii")}

    def _decode(self, payload: dict[str, str]) -> Any:
        raw_bytes = base64.b64decode(payload["d"].encode("ascii"))
        return self.serde.loads_typed((payload["t"], raw_bytes))

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")

        envelope = {
            "checkpoint": self._encode(checkpoint),
            "metadata": self._encode(metadata),
            "parent_checkpoint_id": parent_checkpoint_id,
        }
        cp_key = self._cp_key(thread_id, checkpoint_ns, checkpoint_id)
        latest_key = self._latest_key(thread_id, checkpoint_ns)

        await self._redis.set(cp_key, json.dumps(envelope), ex=self._ttl)
        await self._redis.set(latest_key, checkpoint_id, ex=self._ttl)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])
        writes_key = self._writes_key(thread_id, checkpoint_ns, checkpoint_id)

        records = [
            json.dumps({"task_id": task_id, "channel": ch, "value": self._encode(val)})
            for ch, val in writes
        ]
        if records:
            await self._redis.rpush(writes_key, *records)
            await self._redis.expire(writes_key, self._ttl)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        if not checkpoint_id:
            raw_latest = await self._redis.get(self._latest_key(thread_id, checkpoint_ns))
            if raw_latest is None:
                return None
            checkpoint_id = raw_latest.decode("utf-8") if isinstance(raw_latest, bytes) else str(raw_latest)

        raw = await self._redis.get(self._cp_key(thread_id, checkpoint_ns, checkpoint_id))
        if raw is None:
            return None

        envelope = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        checkpoint: Checkpoint = self._decode(envelope["checkpoint"])
        metadata: CheckpointMetadata = self._decode(envelope["metadata"])
        parent_id = envelope.get("parent_checkpoint_id")

        raw_writes = await self._redis.lrange(
            self._writes_key(thread_id, checkpoint_ns, checkpoint_id), 0, -1
        )
        pending_writes: list[tuple[str, str, Any]] = []
        for item in raw_writes:
            rec = json.loads(item.decode("utf-8") if isinstance(item, bytes) else item)
            pending_writes.append((rec["task_id"], rec["channel"], self._decode(rec["value"])))

        parent_config: RunnableConfig | None = None
        if parent_id:
            parent_config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            return
        latest = await self.aget_tuple(config)
        if latest is not None:
            yield latest

    # Sync methods intentionally raise clear guidance since FastAPI runs fully async
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        raise NotImplementedError("Use async `aget_tuple` with RedisCheckpointSaver")

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        raise NotImplementedError("Use async `alist` with RedisCheckpointSaver")

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        raise NotImplementedError("Use async `aput` with RedisCheckpointSaver")

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        raise NotImplementedError("Use async `aput_writes` with RedisCheckpointSaver")


def create_checkpointer(redis_url: str | None = None) -> BaseCheckpointSaver[Any]:
    """Create a RedisCheckpointSaver (db0) when `redis_url` is provided, else MemorySaver."""
    if not redis_url:
        return MemorySaver()
    client = Redis.from_url(redis_url, decode_responses=False)
    return RedisCheckpointSaver(client)
