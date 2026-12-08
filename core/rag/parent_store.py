"""Persistent ParentChunk store abstraction (Redis db0 in production, in-memory for tests)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from redis.asyncio import Redis

from core.rag.models import ParentChunk


@runtime_checkable
class ParentStore(Protocol):
    """Async store mapping `parent_id` -> `ParentChunk`."""

    async def put_many(self, parents: list[ParentChunk]) -> None:
        ...

    async def get_many(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        ...

    async def count(self) -> int:
        ...


class InMemoryParentStore:
    """In-memory ParentChunk store for lightweight unit tests."""

    def __init__(self) -> None:
        self._data: dict[str, ParentChunk] = {}

    async def put_many(self, parents: list[ParentChunk]) -> None:
        for p in parents:
            self._data[p.parent_id] = p

    async def get_many(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        return {pid: self._data[pid] for pid in parent_ids if pid in self._data}

    async def count(self) -> int:
        return len(self._data)


class RedisParentStore:
    """Redis db0 backed ParentChunk store so Parent context survives FastAPI restarts."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        hash_key: str = "deep_research:parents",
    ) -> None:
        self._redis = redis_client
        self._hash_key = hash_key

    async def put_many(self, parents: list[ParentChunk]) -> None:
        if not parents:
            return
        mapping = {p.parent_id: p.model_dump_json() for p in parents}
        await self._redis.hset(self._hash_key, mapping=mapping)  # type: ignore[misc]

    async def get_many(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        unique_ids = list(dict.fromkeys(parent_ids))
        raw_values = await self._redis.hmget(self._hash_key, unique_ids)  # type: ignore[misc]
        found: dict[str, ParentChunk] = {}
        for pid, raw in zip(unique_ids, raw_values, strict=True):
            if raw is None:
                continue
            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            found[pid] = ParentChunk.model_validate_json(text)
        return found

    async def count(self) -> int:
        return int(await self._redis.hlen(self._hash_key))  # type: ignore[misc]
