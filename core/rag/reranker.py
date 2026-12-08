"""BGE-Reranker HTTP client (vLLM/OpenAI-compatible) and same-source redundancy folding."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx

from core.llm import ModelClientFactory
from core.rag.bm25 import tokenize_bilingual
from core.rag.models import RetrievedChunk


@runtime_checkable
class RerankerProvider(Protocol):
    """Protocol for cross-encoder reranking (`query` vs candidate `documents`)."""

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        """Return `(original_index, relevance_score)` sorted descending."""
        ...


class BGERerankerClient:
    """Async client for vLLM / Jina / SiliconFlow compatible `/rerank` endpoints."""

    def __init__(self, factory: ModelClientFactory | None = None) -> None:
        self._factory = factory or ModelClientFactory()

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []

        cfg = self._factory.rerank_config()
        url = f"{cfg.base_url.rstrip('/')}/rerank"
        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        payload: dict[str, object] = {
            "model": cfg.model,
            "query": query,
            "documents": documents,
        }
        if top_n is not None:
            payload["top_n"] = min(top_n, len(documents))

        async with httpx.AsyncClient(timeout=cfg.timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        raw_results = data.get("results", [])
        ranked: list[tuple[int, float]] = [
            (int(item["index"]), float(item["relevance_score"]))
            for item in raw_results
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked[:top_n] if top_n is not None else ranked


class LexicalOverlapReranker:
    """Deterministic zero-network fallback reranker using bilingual query-token coverage."""

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []

        q_set = set(tokenize_bilingual(query))
        if not q_set:
            pairs = [(idx, 0.0) for idx in range(len(documents))]
            return pairs[:top_n] if top_n is not None else pairs

        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            d_set = set(tokenize_bilingual(doc))
            if not d_set:
                scored.append((idx, 0.0))
                continue
            inter = len(q_set & d_set)
            coverage = inter / len(q_set)
            jaccard = inter / len(q_set | d_set)
            score = 0.7 * coverage + 0.3 * jaccard
            scored.append((idx, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n] if top_n is not None else scored


def _jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = len(tokens_a | tokens_b)
    return len(tokens_a & tokens_b) / union if union else 0.0


def fold_redundant_chunks(
    candidates: list[RetrievedChunk],
    *,
    top_k: int = 5,
    similarity_threshold: float = 0.75,
) -> list[RetrievedChunk]:
    """Fold redundant hits to maximize evidence diversity within Top-K.

    Two-level folding:
    1. Exact Parent Folding: multiple child hits pointing to the same `parent_id` collapse
       into the top-ranked representative (merging `channels` and incrementing `folded_count`).
    2. Same-Source Near-Duplicate Folding: chunks from the same `doc_id` whose parent text
       has token Jaccard similarity >= `similarity_threshold` with a higher-ranked chunk are
       folded into that representative instead of consuming another Top-K slot.
    """
    selected: list[RetrievedChunk] = []
    selected_by_parent: dict[str, RetrievedChunk] = {}
    selected_tokens: list[tuple[RetrievedChunk, set[str]]] = []

    for cand in candidates:
        # Level 1: exact parent_id dedup
        existing_parent = selected_by_parent.get(cand.parent_id)
        if existing_parent is not None:
            existing_parent.folded_count += cand.folded_count
            for ch in cand.channels:
                if ch not in existing_parent.channels:
                    existing_parent.channels.append(ch)
            continue

        # Level 2: same-source near-duplicate folding
        cand_tokens = set(tokenize_bilingual(cand.parent_content))
        merged = False
        for rep, rep_tokens in selected_tokens:
            if rep.doc_id != cand.doc_id:
                continue
            if _jaccard_similarity(rep_tokens, cand_tokens) >= similarity_threshold:
                rep.folded_count += cand.folded_count
                for ch in cand.channels:
                    if ch not in rep.channels:
                        rep.channels.append(ch)
                merged = True
                break

        if merged:
            continue

        copy = cand.model_copy(deep=True)
        selected.append(copy)
        selected_by_parent[copy.parent_id] = copy
        selected_tokens.append((copy, cand_tokens))

        if len(selected) >= top_k:
            break

    return selected
