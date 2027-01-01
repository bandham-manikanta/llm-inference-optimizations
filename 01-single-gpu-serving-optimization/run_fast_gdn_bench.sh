#!/usr/bin/env bash
set -u
cd /gpfs/projects/MaffeiGroup/2027/inf_optim_12262026 || exit 1
source .venv/bin/activate

pkill -KILL -f "sglang.launch_server.*--port 8000" 2>/dev/null || true
pkill -KILL -f "sglang::" 2>/dev/null || true
sleep 2

CUDA_VISIBLE_DEVICES=0 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_GDN_FAST_VERIFY=1 \
  python -m sglang.launch_server \
    --model-path RedHatAI/Qwen3.5-9B-quantized.w8a8 \
    --dtype bfloat16 \
    --context-length 32768 \
    --chunked-prefill-size 2048 \
    --mem-fraction-static 0.90 \
    --disable-radix-cache \
    --attention-backend flashinfer \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path z-lab/Qwen3.5-9B-DFlash \
    --speculative-dflash-block-size 7 \
    --speculative-draft-attention-backend flashinfer \
    --tp-size 1 \
    --port 8000 > sglang_fast_gdn.log 2>&1 &
SRV_PID=$!

for i in $(seq 1 90); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "SERVER_EXITED_EARLY"
    tail -n 30 sglang_fast_gdn.log
    exit 1
  fi
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "SERVER_READY at ${i}x2s"
    break
  fi
  sleep 2
done

# Short warmup (5 prompts)
python -m sglang.benchmark.server_traffic \
  --backend sglang-oai \
  --host 127.0.0.1 --port 8000 \
  --model RedHatAI/Qwen3.5-9B-quantized.w8a8 \
  --dataset-name sharegpt \
  --dataset-path ./real_code_4k_sglang.json \
  --sharegpt-output-len 512 \
  --extra-request-body '{"temperature": 0, "ignore_eos": true}' \
  --max-concurrency 10 \
  --num-prompts 5 > /dev/null 2>&1

# Full 100-prompt benchmark
python -m sglang.benchmark.server_traffic \
  --backend sglang-oai \
  --host 127.0.0.1 --port 8000 \
  --model RedHatAI/Qwen3.5-9B-quantized.w8a8 \
  --dataset-name sharegpt \
  --dataset-path ./real_code_4k_sglang.json \
  --sharegpt-output-len 512 \
  --extra-request-body '{"temperature": 0, "ignore_eos": true}' \
  --max-concurrency 10 \
  --num-prompts 100

echo "=== FAST VERIFY HIT CHECK ==="
grep -m 3 "GDN-FAST-VERIFY" sglang_fast_gdn.log || echo "NO_GDN_FAST_VERIFY_HIT"

pkill -TERM -f "sglang.launch_server.*--port 8000" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
pkill -KILL -f "sglang::" 2>/dev/null || true