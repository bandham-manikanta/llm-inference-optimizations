#!/usr/bin/env bash
# Reproducible vLLM Server Launcher for Qwen3.5-27B TP / DP Scaling Study
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/launch_server.sh 1 1 8000
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/launch_server.sh 2 1 8000
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/launch_server.sh 4 1 8000
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/launch_server.sh 2 2 8000   # Recommended 2x TP=2 (DP=2)
set -euo pipefail

export HF_HOME="${HF_HOME:-/gpfs/projects/MaffeiGroup/cache/hf}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/gpfs/projects/MaffeiGroup/cache/vllm}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"
VLLM_BIN="${VLLM_BIN:-${REPO_ROOT}/.venv/bin/vllm}"
MODEL="${MODEL:-Qwen/Qwen3.5-27B}"

TP_SIZE="${1:-2}"
DP_SIZE="${2:-1}"
PORT="${3:-8000}"

# Note: vLLM v0.27.1 online serve enables chunked prefill by default with max_num_batched_tokens=2048.
exec "${VLLM_BIN}" serve "${MODEL}" \
  --served-model-name "Qwen/Qwen3.5-27B" \
  --tensor-parallel-size "${TP_SIZE}" \
  --data-parallel-size "${DP_SIZE}" \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --trust-remote-code \
  --port "${PORT}"