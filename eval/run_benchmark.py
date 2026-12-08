"""Reproducible ablation benchmark: Baseline (Dense) vs Hybrid+RRF vs Hybrid+Rerank+Dedup.

Usage:
    python3 -m eval.run_benchmark --mode offline --top-k 5
    python3 -m eval.run_benchmark --mode live --top-k 5 --with-ragas
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.config import get_settings
from core.llm import ModelClientFactory
from core.rag.bm25 import tokenize_bilingual
from core.rag.chunker import ParentChildChunker
from core.rag.models import RetrievedChunk
from core.rag.reranker import BGERerankerClient, LexicalOverlapReranker
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import OpenAICompatibleEmbedder, QdrantVectorStore
from eval.dataset import EVAL_CORPUS, MULTIHOP_EVAL_SET, MultiHopSample


class OfflineSemanticHashEmbedder:
    """Deterministic low-dim character-ngram embedder simulating dense vector drift on exact codes."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            cleaned = text.lower()
            # Character 2-grams capture topical similarity while being less sharp on exact codes
            for i in range(max(0, len(cleaned) - 1)):
                gram = cleaned[i : i + 2]
                if gram.strip():
                    idx = (ord(gram[0]) * 31 + ord(gram[1])) % self._dim
                    vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@dataclass
class ConfigMetrics:
    config_name: str
    top_k: int
    sample_count: int
    doc_recall_at_k: float
    fact_recall_at_k: float
    context_precision_at_k: float
    mrr_at_k: float
    parent_redundancy_rate: float
    avg_latency_ms: float


def _evaluate_sample(sample: MultiHopSample, hits: list[RetrievedChunk]) -> dict[str, float]:
    """Compute per-sample IR & factual grounding metrics on retrieved Top-K parent contexts."""
    if not hits:
        return {
            "doc_recall": 0.0,
            "fact_recall": 0.0,
            "precision": 0.0,
            "mrr": 0.0,
            "redundancy": 0.0,
        }

    hit_docs = {h.doc_id for h in hits}
    req_docs = set(sample.required_doc_ids)
    doc_recall = len(hit_docs & req_docs) / len(req_docs) if req_docs else 1.0

    combined_context = "\n".join(h.parent_content for h in hits).lower()
    facts_hit = sum(1 for fact in sample.expected_facts if fact.lower() in combined_context)
    fact_recall = facts_hit / len(sample.expected_facts) if sample.expected_facts else 1.0

    relevant_hits = sum(1 for h in hits if h.doc_id in req_docs)
    precision = relevant_hits / len(hits)

    mrr = 0.0
    for rank, h in enumerate(hits, start=1):
        if h.doc_id in req_docs:
            mrr = 1.0 / rank
            break

    unique_parents = len({h.parent_id for h in hits})
    redundancy = (len(hits) - unique_parents) / len(hits)

    return {
        "doc_recall": doc_recall,
        "fact_recall": fact_recall,
        "precision": precision,
        "mrr": mrr,
        "redundancy": redundancy,
    }


async def run_ablation_benchmark(
    *,
    mode: str = "offline",
    top_k: int = 5,
    recall_k: int = 20,
) -> dict[str, Any]:
    """Index the curated multi-hop corpus and benchmark 3 ablation variants."""
    if mode == "live":
        settings = get_settings()
        factory = ModelClientFactory(settings)
        store = QdrantVectorStore(
            embedder=OpenAICompatibleEmbedder(factory),
            settings=settings,
            collection_name="eval_multihop_benchmark",
        )
        reranker = BGERerankerClient(factory)
    else:
        store = QdrantVectorStore(
            embedder=OfflineSemanticHashEmbedder(dim=64),
            collection_name="eval_multihop_offline",
            in_memory=True,
        )
        reranker = LexicalOverlapReranker()

    retriever = HybridRetriever(
        vector_store=store,
        reranker=reranker,
        chunker=ParentChildChunker(
            parent_max_tokens=512,
            child_max_tokens=96,
            child_overlap_tokens=16,
        ),
    )

    total_parents = 0
    total_children = 0
    for doc in EVAL_CORPUS:
        _, p_cnt, c_cnt = await retriever.ingest_markdown(
            doc.content,
            source=doc.source,
            doc_id=doc.doc_id,
        )
        total_parents += p_cnt
        total_children += c_cnt

    variants = [
        ("Baseline (Dense Only)", False, False, False),
        ("Hybrid (Dense + BM25 + RRF)", True, False, False),
        ("Hybrid + Rerank + Dedup", True, True, True),
    ]

    summaries: list[ConfigMetrics] = []
    for name, use_hybrid, use_rerank, use_dedup in variants:
        metrics_list: list[dict[str, float]] = []
        latencies_ms: list[float] = []

        for sample in MULTIHOP_EVAL_SET:
            t0 = time.perf_counter()
            hits = await retriever.retrieve(
                sample.question,
                top_k=top_k,
                recall_k=recall_k,
                use_hybrid=use_hybrid,
                use_rerank=use_rerank,
                use_dedup=use_dedup,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            metrics_list.append(_evaluate_sample(sample, hits))

        n = len(metrics_list)
        summaries.append(
            ConfigMetrics(
                config_name=name,
                top_k=top_k,
                sample_count=n,
                doc_recall_at_k=round(sum(m["doc_recall"] for m in metrics_list) / n, 4),
                fact_recall_at_k=round(sum(m["fact_recall"] for m in metrics_list) / n, 4),
                context_precision_at_k=round(sum(m["precision"] for m in metrics_list) / n, 4),
                mrr_at_k=round(sum(m["mrr"] for m in metrics_list) / n, 4),
                parent_redundancy_rate=round(sum(m["redundancy"] for m in metrics_list) / n, 4),
                avg_latency_ms=round(sum(latencies_ms) / n, 2),
            )
        )

    await store.close()
    return {
        "mode": mode,
        "corpus_docs": len(EVAL_CORPUS),
        "indexed_parents": total_parents,
        "indexed_children": total_children,
        "eval_queries": len(MULTIHOP_EVAL_SET),
        "top_k": top_k,
        "results": [asdict(s) for s in summaries],
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    """Render benchmark results as a clean GitHub Markdown comparison table."""
    k = report["top_k"]
    lines = [
        f"| Pipeline Variant | Doc Recall@{k} | Fact Recall@{k} | Context Precision@{k} | MRR@{k} | Parent Redundancy | Avg Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:
        lines.append(
            f"| {row['config_name']} "
            f"| {row['doc_recall_at_k'] * 100:.1f}% "
            f"| {row['fact_recall_at_k'] * 100:.1f}% "
            f"| {row['context_precision_at_k'] * 100:.1f}% "
            f"| {row['mrr_at_k']:.3f} "
            f"| {row['parent_redundancy_rate'] * 100:.1f}% "
            f"| {row['avg_latency_ms']:.2f} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid RAG multi-hop ablation benchmark.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("eval/results/benchmark_report.json"))
    args = parser.parse_args()

    report = asyncio.run(run_ablation_benchmark(mode=args.mode, top_k=args.top_k))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nBenchmark completed ({args.mode} mode, {report['eval_queries']} multi-hop queries):\n")
    print(format_markdown_table(report))
    print(f"\nSaved JSON report -> {args.output}")


if __name__ == "__main__":
    main()
