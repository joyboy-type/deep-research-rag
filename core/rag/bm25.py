"""Bilingual BM25 sparse index preserving exact technical terms, codes, and Chinese words."""

from __future__ import annotations

import logging
import re

import jieba
from rank_bm25 import BM25Okapi

from core.rag.models import ChildChunk

# Silence noisy jieba initialization logs in test/production stdout
jieba.setLogLevel(logging.WARNING)

_EXACT_CODE_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text while keeping identifiers (e.g. SKU-001, BGE-M3) intact."""
    tokens: list[str] = []
    # Extract alphanumeric identifiers & error codes intact (lowercased)
    for match in _EXACT_CODE_RE.finditer(text):
        tok = match.group(0).lower()
        tokens.append(tok)
        # Also index sub-parts separated by -/_/. so partial queries still hit
        if any(sep in tok for sep in ("-", "_", ".", "/")):
            parts = [p for p in re.split(r"[-_./]+", tok) if p]
            tokens.extend(parts)

    # Segment Chinese spans with jieba search mode
    for match in _CJK_RUN_RE.finditer(text):
        for seg in jieba.cut_for_search(match.group(0)):
            cleaned = seg.strip()
            if cleaned:
                tokens.append(cleaned)

    return tokens


class BM25Index:
    """In-memory BM25Okapi sparse index over ChildChunks (idempotent by `child_id`)."""

    def __init__(self) -> None:
        self._chunks_by_id: dict[str, ChildChunk] = {}
        self._ordered_ids: list[str] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self._ordered_ids)

    def clear(self) -> None:
        self._chunks_by_id.clear()
        self._ordered_ids.clear()
        self._corpus_tokens.clear()
        self._bm25 = None

    def upsert_chunks(self, chunks: list[ChildChunk]) -> None:
        """Add or update child chunks and rebuild the lightweight BM25 matrix."""
        if not chunks:
            return
        for chunk in chunks:
            self._chunks_by_id[chunk.child_id] = chunk

        self._ordered_ids = list(self._chunks_by_id.keys())
        self._corpus_tokens = [
            tokenize_bilingual(self._chunks_by_id[cid].content) for cid in self._ordered_ids
        ]
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        doc_id: str | None = None,
    ) -> list[tuple[ChildChunk, float]]:
        """Return top-k `(ChildChunk, bm25_score)` pairs sorted descending."""
        if not self._bm25 or not query.strip():
            return []

        q_tokens = tokenize_bilingual(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        scored: list[tuple[ChildChunk, float]] = []
        for idx, raw_score in enumerate(scores):
            score = float(raw_score)
            if score <= 0.0:
                continue
            chunk = self._chunks_by_id[self._ordered_ids[idx]]
            if doc_id is not None and chunk.doc_id != doc_id:
                continue
            scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
