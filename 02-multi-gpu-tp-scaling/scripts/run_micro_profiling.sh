#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"
TRACES_DIR="${REPO_ROOT}/results/traces"
mkdir -p "${TRACES_DIR}"

VENV_PATH="${REPO_ROOT}/.venv"
if [ -f "${VENV_PATH}/bin/activate" ]; then
    source "${VENV_PATH}/bin/activate"
fi

export HF_HOME="${HF_HOME:-/gpfs/projects/MaffeiGroup/cache/hf}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/gpfs/projects/MaffeiGroup/cache/vllm}"

run_suite() {
    local tp="$1"
    local devs="$2"
    echo ">>> Running single-capture micro-trace suite: TP=${tp} (GPUs ${devs})"
    CUDA_VISIBLE_DEVICES="${devs}" nsys profile \
        -t cuda,nvtx \
        --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --export=sqlite \
        --force-overwrite=true \
        -o "${TRACES_DIR}/suite_tp${tp}" \
        python3 "${SCRIPT_DIR}/profile_tp_step.py" --tp "${tp}" --mode suite
}

TARGET="${1:-all}"
if [ "${TARGET}" == "tp1" ] || [ "${TARGET}" == "all" ]; then run_suite 1 "0"; fi
if [ "${TARGET}" == "tp2" ] || [ "${TARGET}" == "all" ]; then run_suite 2 "0,1"; fi
if [ "${TARGET}" == "tp4" ] || [ "${TARGET}" == "all" ]; then run_suite 4 "0,1,2,3"; fi