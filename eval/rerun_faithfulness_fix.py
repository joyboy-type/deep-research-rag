"""Re-run N=40 Ragas-style Faithfulness with the fixed `c[:2000]` context budget.

Uses the exact retrieved document sets recorded in `eval/results/hotpotqa_real_traces.jsonl`
(seed=42) and updates `eval/results/hotpotqa_real_ablation.json` in place without altering
the 150-query retrieval metrics.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

from eval.real_hotpotqa_ablation import LocalQwenJudgeAndRewriter


def main() -> None:
    results_dir = Path("eval/results")
    ablation_path = results_dir / "hotpotqa_real_ablation.json"
    traces_path = results_dir / "hotpotqa_real_traces.jsonl"

    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    traces = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_faith = int(ablation.get("faithfulness_samples", 40))
    seed = int(ablation.get("seed", 42))
    num_samples = int(ablation.get("num_samples", 150))

    print(f"[1/3] Loading HotpotQA distractor validation articles (seed={seed}, N={num_samples})...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    selected = [ds[i] for i in indices[:num_samples]]

    articles: dict[str, str] = {}
    for row in selected:
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"], strict=True):
            if title not in articles:
                articles[title] = " ".join(sents)

    print(f"[2/3] Loading Qwen/Qwen3-8B on cuda:0 for N={n_faith} Faithfulness re-evaluation (c[:2000])...")
    qwen = LocalQwenJudgeAndRewriter("Qwen/Qwen3-8B", device="cuda:0")

    scores = {"baseline": [], "hybrid": [], "full": []}
    detailed: list[dict] = []

    for idx, rec in enumerate(traces[:n_faith]):
        question = rec["question"]
        # Baseline used naive 80-word fixed chunks; Hybrid & Full use full Parent chunks (now c[:2000])
        base_ctxs = [" ".join(articles.get(t, "").split()[:80]) for t in rec["baseline_docs"]]
        hyb_ctxs = [articles.get(t, "") for t in rec["hybrid_docs"]]
        full_ctxs = [articles.get(t, "") for t in rec["full_docs"]]

        ans_b, f_b = qwen.answer_and_judge_faithfulness(question, base_ctxs)
        ans_h, f_h = qwen.answer_and_judge_faithfulness(question, hyb_ctxs)
        ans_f, f_f = qwen.answer_and_judge_faithfulness(question, full_ctxs)

        scores["baseline"].append(f_b)
        scores["hybrid"].append(f_h)
        scores["full"].append(f_f)
        detailed.append(
            {
                "id": rec["id"],
                "question": question,
                "faithfulness_baseline_c2000": f_b,
                "faithfulness_hybrid_c2000": f_h,
                "faithfulness_full_c2000": f_f,
                "full_answer_c2000": ans_f,
            }
        )
        if (idx + 1) % 10 == 0:
            print(f"      Progress: {idx + 1}/{n_faith} Faithfulness samples judged...")

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    new_b, new_h, new_f = _avg(scores["baseline"]), _avg(scores["hybrid"]), _avg(scores["full"])
    print(f"[3/3] Completed c[:2000] Faithfulness -> Baseline={new_b}, Hybrid={new_h}, Full={new_f}")

    # Preserve previous c[:600] numbers for full audit transparency and update primary values
    ablation["faithfulness_context_budget_chars"] = 2000
    ablation["faithfulness_before_truncation_fix_c600"] = {
        v["name"]: v["ragas_faithfulness"] for v in ablation["variants"]
    }
    ablation["variants"][0]["ragas_faithfulness"] = new_b
    ablation["variants"][1]["ragas_faithfulness"] = new_h
    ablation["variants"][2]["ragas_faithfulness"] = new_f

    ablation_path.write_text(json.dumps(ablation, ensure_ascii=False, indent=2), encoding="utf-8")
    (results_dir / "hotpotqa_faithfulness_c2000.json").write_text(
        json.dumps(
            {
                "context_budget_chars": 2000,
                "n_samples": n_faith,
                "summary": {
                    "baseline": new_b,
                    "hybrid": new_h,
                    "full": new_f,
                },
                "samples": detailed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Updated {ablation_path} and saved {results_dir / 'hotpotqa_faithfulness_c2000.json'}")


if __name__ == "__main__":
    main()
