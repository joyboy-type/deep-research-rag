"""Real GPU SSE TTFT & concurrency benchmark running Qwen3-8B + BGE-M3 + FastAPI live on 4090."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from agents.graph import DeepResearchAgent
from api.chat import get_agent
from app.main import create_app
from core.config import Settings
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import QdrantVectorStore
from eval.dataset import EVAL_CORPUS
from eval.real_hotpotqa_ablation import LocalBGEM3Embedder, LocalBGEReranker
from mcp_servers.kb_server import MCPToolRegistry


class RealQwen3StreamingLLM:
    """Real GPU Qwen/Qwen3-8B adapter with genuine token-by-token TextIteratorStreamer."""

    def __init__(self, model_name: str = "Qwen/Qwen3-8B", device: str = "cuda:0") -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16
        ).to(device)
        self.model.eval()
        # Serialize GPU generate calls safely across concurrent FastAPI requests (real queuing latency!)
        self._gpu_sem = asyncio.Semaphore(1)

    def _build_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    @torch.inference_mode()
    def _complete_sync(self, prompt: str, max_new_tokens: int = 64) -> tuple[str, int, int]:
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        in_len = int(inputs["input_ids"].shape[1])
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen_ids = out[0][in_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, in_len, int(len(gen_ids))

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        prompt = self._build_prompt(system_prompt, user_prompt)
        async with self._gpu_sem:
            return await asyncio.to_thread(self._complete_sync, prompt, 64)

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        prompt = self._build_prompt(system_prompt, user_prompt)
        async with self._gpu_sem:
            inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            def _run_gen() -> None:
                try:
                    with torch.inference_mode():
                        self.model.generate(**gen_kwargs)
                finally:
                    streamer.end()

            thread = threading.Thread(target=_run_gen, daemon=True)
            thread.start()
            loop = asyncio.get_running_loop()
            try:
                while True:
                    piece = await loop.run_in_executor(None, next, streamer, None)
                    if piece is None:
                        break
                    if piece:
                        yield piece
            finally:
                thread.join(timeout=5.0)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


async def run_real_ttft_bench(
    *,
    concurrencies: list[int] | None = None,
    output_dir: Path = Path("eval/results"),
) -> dict[str, Any]:
    levels = concurrencies or [1, 5, 10]
    import os

    reranker_path = os.environ.get("RERANKER_MODEL_PATH", "BAAI/bge-reranker-v2-m3")
    embedder = LocalBGEM3Embedder("BAAI/bge-m3", device="cuda:0")
    reranker = LocalBGEReranker(reranker_path, device="cuda:0")
    llm = RealQwen3StreamingLLM("Qwen/Qwen3-8B", device="cuda:0")

    store = QdrantVectorStore(embedder=embedder, collection_name="real_ttft", in_memory=True)
    retriever = HybridRetriever(vector_store=store, reranker=reranker)
    for doc in EVAL_CORPUS[:5]:
        await retriever.ingest_markdown(doc.content, source=doc.source, doc_id=doc.doc_id)

    agent = DeepResearchAgent(MCPToolRegistry(retriever), llm)
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_agent] = lambda: agent

    captured_transcript: list[dict[str, Any]] = []
    level_reports: list[dict[str, Any]] = []

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # Warmup 1 request to compile CUDA kernels
        async with client.stream(
            "POST",
            "/api/v1/research/stream",
            json={"question": "2025 Q4 云基础设施营收和毛利率是多少？", "thread_id": "warmup"},
            timeout=120.0,
        ) as resp:
            cur_ev = ""
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    cur_ev = line[7:].strip()
                elif line.startswith("data: "):
                    captured_transcript.append({"event": cur_ev, "data": json.loads(line[6:])})

        for conc in levels:
            async def _one(req_idx: int) -> tuple[bool, float, float]:
                t0 = time.perf_counter()
                ttft_ms: float | None = None
                try:
                    async with client.stream(
                        "POST",
                        "/api/v1/research/stream",
                        json={
                            "question": "2025 Q4 云基础设施营收是多少？CLUSTER-A9000 部署了什么模型？",
                            "thread_id": f"real-c{conc}-r{req_idx}",
                        },
                        timeout=180.0,
                    ) as resp:
                        if resp.status_code != 200:
                            return False, 0.0, 0.0
                        ev = ""
                        async for line in resp.aiter_lines():
                            if line.startswith("event: "):
                                ev = line[7:].strip()
                            elif line.startswith("data: ") and ev == "token" and ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                    e2e_ms = (time.perf_counter() - t0) * 1000.0
                    return ttft_ms is not None, ttft_ms or e2e_ms, e2e_ms
                except Exception:  # noqa: BLE001
                    return False, 0.0, 0.0

            t_wall = time.perf_counter()
            outcomes = await asyncio.gather(*[_one(i) for i in range(conc)])
            wall_s = max(time.perf_counter() - t_wall, 1e-6)
            ok_items = [(t, e) for ok, t, e in outcomes if ok]
            ttfts = [x[0] for x in ok_items]
            e2es = [x[1] for x in ok_items]
            level_reports.append(
                {
                    "concurrency": conc,
                    "total_requests": conc,
                    "success_rate": round(len(ok_items) / conc, 4),
                    "error_rate": round(1.0 - len(ok_items) / conc, 4),
                    "ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
                    "ttft_p95_ms": _pct(ttfts, 95),
                    "e2e_p50_ms": round(statistics.median(e2es), 2) if e2es else 0.0,
                    "e2e_p95_ms": _pct(e2es, 95),
                    "throughput_rps": round(len(ok_items) / wall_s, 2),
                }
            )

    await store.close()
    report = {
        "hardware": "NVIDIA GeForce RTX 4090 (CUDA_VISIBLE_DEVICES=0)",
        "models": {
            "llm": "Qwen/Qwen3-8B (bf16, Transformers TextIteratorStreamer)",
            "embedding": "BAAI/bge-m3 (fp16)",
            "reranker": "BAAI/bge-reranker-v2-m3 (fp16)",
        },
        "levels": level_reports,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "real_gpu_ttft_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "real_sse_transcript.json").write_text(
        json.dumps(captured_transcript, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== REAL GPU SSE TTFT Benchmark ===")
    print(json.dumps(level_reports, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args()
    asyncio.run(run_real_ttft_bench(concurrencies=args.concurrencies, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
