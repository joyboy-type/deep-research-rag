"""Async SSE TTFT (Time-to-First-Token) and concurrency benchmark for `/api/v1/research/stream`.

Usage:
    python3 -m eval.bench_ttft --mode asgi --concurrencies 1 5 10 20
    python3 -m eval.bench_ttft --mode live --url http://localhost:8001 --concurrencies 1 5 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from agents.graph import DeepResearchAgent
from api.chat import get_agent
from app.main import create_app
from core.config import Settings
from core.rag.reranker import LexicalOverlapReranker
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import QdrantVectorStore
from eval.dataset import EVAL_CORPUS
from eval.run_benchmark import OfflineSemanticHashEmbedder
from mcp_servers.kb_server import MCPToolRegistry


class _SimulatedVLLMStreamLLM:
    """Simulates local vLLM async prefill (~120ms) + token decode (~15ms/tok) for ASGI load tests."""

    def __init__(self, prefill_ms: float = 120.0, decode_ms: float = 15.0) -> None:
        self._prefill_s = prefill_ms / 1000.0
        self._decode_s = decode_ms / 1000.0

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        await asyncio.sleep(0.025)
        if "检索充分性评估器" in system_prompt:
            return '{"sufficient": true, "reason": "证据充分"}', 45, 16
        return "2025 Q4 云算力营收 142.8 亿元 [1]，高于行业增速 [2]。", 120, 32

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        await asyncio.sleep(self._prefill_s)
        tokens = [
            "根据", " 2025 Q4 ", "财报", " [1]，",
            "云基础设施", "营收 ", "142.8 亿元，",
            "同比增长 ", "28.4%，", "高于", "行业均值 ", "19.5% [2]。",
        ]
        for tok in tokens:
            yield tok
            await asyncio.sleep(self._decode_s)


@dataclass
class ConcurrencyLevelResult:
    concurrency: int
    total_requests: int
    success_rate: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    throughput_rps: float


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


async def _single_sse_request(
    client: httpx.AsyncClient,
    url: str,
    question: str,
    thread_id: str,
) -> tuple[bool, float, float]:
    """Send one SSE request and return `(ok, ttft_ms, e2e_ms)`."""
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    try:
        async with client.stream(
            "POST",
            url,
            json={"question": question, "thread_id": thread_id},
            timeout=60.0,
        ) as resp:
            if resp.status_code != 200:
                return False, 0.0, 0.0
            current_event = ""
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    current_event = line[len("event: ") :].strip()
                elif line.startswith("data: ") and current_event == "token" and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        return ttft_ms is not None, ttft_ms or e2e_ms, e2e_ms
    except Exception:  # noqa: BLE001
        return False, 0.0, 0.0


async def _build_asgi_app() -> tuple[Any, QdrantVectorStore]:
    store = QdrantVectorStore(
        embedder=OfflineSemanticHashEmbedder(dim=64),
        collection_name="bench_ttft",
        in_memory=True,
    )
    retriever = HybridRetriever(vector_store=store, reranker=LexicalOverlapReranker())
    for doc in EVAL_CORPUS[:5]:
        await retriever.ingest_markdown(doc.content, source=doc.source, doc_id=doc.doc_id)

    agent = DeepResearchAgent(MCPToolRegistry(retriever), _SimulatedVLLMStreamLLM())
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_agent] = lambda: agent
    return app, store


async def run_ttft_benchmark(
    *,
    mode: str = "asgi",
    base_url: str = "http://localhost:8001",
    concurrencies: list[int] | None = None,
) -> dict[str, Any]:
    levels = concurrencies or [1, 5, 10, 20]
    store: QdrantVectorStore | None = None
    endpoint = "/api/v1/research/stream"

    if mode == "asgi":
        app, store = await _build_asgi_app()
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        )
    else:
        client = httpx.AsyncClient(base_url=base_url.rstrip("/"))

    results: list[ConcurrencyLevelResult] = []
    try:
        for conc in levels:
            t_start = time.perf_counter()
            tasks = [
                _single_sse_request(
                    client,
                    endpoint,
                    "对比 2025 Q4 云基础设施营收增速与行业均值",
                    thread_id=f"bench-c{conc}-r{i}",
                )
                for i in range(conc)
            ]
            outcomes = await asyncio.gather(*tasks)
            wall_s = max(time.perf_counter() - t_start, 1e-6)

            ok_items = [(ttft, e2e) for ok, ttft, e2e in outcomes if ok]
            ttfts = [x[0] for x in ok_items]
            e2es = [x[1] for x in ok_items]

            results.append(
                ConcurrencyLevelResult(
                    concurrency=conc,
                    total_requests=conc,
                    success_rate=round(len(ok_items) / conc, 4),
                    ttft_p50_ms=round(statistics.median(ttfts), 2) if ttfts else 0.0,
                    ttft_p95_ms=_percentile(ttfts, 95),
                    e2e_p50_ms=round(statistics.median(e2es), 2) if e2es else 0.0,
                    e2e_p95_ms=_percentile(e2es, 95),
                    throughput_rps=round(len(ok_items) / wall_s, 2),
                )
            )
    finally:
        await client.aclose()
        if store is not None:
            await store.close()

    return {
        "mode": mode,
        "endpoint": endpoint,
        "levels": [asdict(r) for r in results],
    }


def format_ttft_table(report: dict[str, Any]) -> str:
    lines = [
        "| Concurrency | Success Rate | TTFT P50 | TTFT P95 | E2E P50 | E2E P95 | Throughput |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["levels"]:
        lines.append(
            f"| {row['concurrency']} "
            f"| {row['success_rate'] * 100:.0f}% "
            f"| {row['ttft_p50_ms']:.1f} ms "
            f"| {row['ttft_p95_ms']:.1f} ms "
            f"| {row['e2e_p50_ms']:.1f} ms "
            f"| {row['e2e_p95_ms']:.1f} ms "
            f"| {row['throughput_rps']:.2f} req/s |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI SSE TTFT and concurrency.")
    parser.add_argument("--mode", choices=["asgi", "live"], default="asgi")
    parser.add_argument("--url", default="http://localhost:8001")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 5, 10, 20])
    parser.add_argument("--output", type=Path, default=Path("eval/results/ttft_report.json"))
    args = parser.parse_args()

    report = asyncio.run(
        run_ttft_benchmark(
            mode=args.mode,
            base_url=args.url,
            concurrencies=args.concurrencies,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSSE TTFT Benchmark ({args.mode} mode):\n")
    print(format_ttft_table(report))
    print(f"\nSaved JSON report -> {args.output}")


if __name__ == "__main__":
    main()
