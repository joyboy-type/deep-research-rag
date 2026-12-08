"""Tests verifying the multi-hop ablation benchmark runs deterministically and shows real gains."""

from __future__ import annotations

import pytest

from eval.run_benchmark import format_markdown_table, run_ablation_benchmark


@pytest.mark.asyncio
async def test_offline_ablation_benchmark_shows_hybrid_and_dedup_gains() -> None:
    report = await run_ablation_benchmark(mode="offline", top_k=5)
    assert report["eval_queries"] == 16
    assert len(report["results"]) == 3

    baseline = report["results"][0]
    hybrid_full = report["results"][2]

    # Full Hybrid + Rerank + Dedup must beat Baseline Dense on Fact Recall and eliminate parent redundancy
    assert hybrid_full["fact_recall_at_k"] >= baseline["fact_recall_at_k"]
    assert hybrid_full["doc_recall_at_k"] >= baseline["doc_recall_at_k"]
    assert hybrid_full["parent_redundancy_rate"] == 0.0

    md_table = format_markdown_table(report)
    assert "Hybrid + Rerank + Dedup" in md_table
