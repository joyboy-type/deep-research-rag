"""Reciprocal Rank Fusion (RRF) for merging multi-channel retrieval rankings."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.rag.models import ChildChunk


@dataclass
class FusedCandidate:
    """A ChildChunk fused across one or more retrieval channels via RRF."""

    chunk: ChildChunk
    rrf_score: float
    channels: list[str] = field(default_factory=list)
    channel_ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[ChildChunk, float]]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[FusedCandidate]:
    """Merge ranked lists from multiple channels (e.g. `dense`, `bm25`) using weighted RRF.

    Formula:
        RRF(d) = sum_{c in channels} weight_c / (k + rank_c(d))   (1-indexed rank)
    """
    if k <= 0:
        raise ValueError("RRF constant k must be > 0")

    channel_weights = weights or {}
    acc: dict[str, FusedCandidate] = {}

    for channel, items in ranked_lists.items():
        weight = channel_weights.get(channel, 1.0)
        for rank, (chunk, _raw_score) in enumerate(items, start=1):
            contribution = weight / (k + rank)
            existing = acc.get(chunk.child_id)
            if existing is None:
                acc[chunk.child_id] = FusedCandidate(
                    chunk=chunk,
                    rrf_score=contribution,
                    channels=[channel],
                    channel_ranks={channel: rank},
                )
            else:
                existing.rrf_score += contribution
                if channel not in existing.channels:
                    existing.channels.append(channel)
                existing.channel_ranks[channel] = rank

    fused = list(acc.values())
    fused.sort(key=lambda item: item.rrf_score, reverse=True)
    return fused
