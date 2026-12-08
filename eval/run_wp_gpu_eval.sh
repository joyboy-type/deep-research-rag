#!/usr/bin/env bash
set -euo pipefail

# One-click reproducible GPU evaluation script for wp (RTX 4090 48GB)
# Strictly uses /home/teamwork/zhangman/ isolation and logs start/end to GPU_USAGE_LOG.md.

PROJECT_DIR="/home/teamwork/zhangman/hybrid_rag_deep_research"
LOG_FILE="/home/teamwork/zhangman/GPU_USAGE_LOG.md"
PYTHON_BIN="/opt/miniconda3/envs/yueyin/bin/python"
GPU_ID="${GPU_ID:-0}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export LD_LIBRARY_PATH="/opt/miniconda3/envs/yueyin/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="/home/teamwork/zhangman/.cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export RERANKER_MODEL_PATH="/home/teamwork/zhangman/.cache/bge-reranker-v2-m3"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_DIR}"

cd "${PROJECT_DIR}"

# 1. Pre-flight GPU check
echo "=== GPU Pre-flight Check ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

# 2. Register start in GPU_USAGE_LOG.md
START_TS="$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M')"
DU_SIZE="$(du -sh /home/teamwork/zhangman 2>/dev/null | awk '{print $1}')"
echo "| ${START_TS} | HybridRAG-DeepResearch (HotpotQA N=150 Ablation + Real Qwen3-8B SSE TTFT) | GPU ${GPU_ID} | 运行中 | BGE-M3 + BGE-Reranker-v2-m3 + Qwen3-8B 真实评测, du=${DU_SIZE} |" >> "${LOG_FILE}"

cleanup() {
  local rc=$?
  local end_ts
  local end_du
  end_ts="$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M')"
  end_du="$(du -sh /home/teamwork/zhangman 2>/dev/null | awk '{print $1}')"
  echo "| ${end_ts} | HybridRAG-DeepResearch (HotpotQA N=150 Ablation + Real Qwen3-8B SSE TTFT) | GPU ${GPU_ID} | 已完成 (rc=${rc}) | 评测结束并释放显存, du=${end_du} |" >> "${LOG_FILE}"
}
trap cleanup EXIT

echo "=== Running Real HotpotQA (N=150) 3-Way Ablation ==="
"${PYTHON_BIN}" -m eval.real_hotpotqa_ablation --num-samples 150 --faithfulness-samples 40 --seed 42

echo "=== Running Real GPU Qwen3-8B + BGE-M3 SSE TTFT Load Test ==="
"${PYTHON_BIN}" -m eval.real_gpu_ttft_bench --concurrencies 1 5 10

echo "=== All Real GPU Benchmarks Completed ==="
