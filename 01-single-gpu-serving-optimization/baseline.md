# Inference Baseline & Optimization Plan
- Noted: LOCKED sections shoudn't be modified without user's approval.

## 1. Baseline Contract (lock before running): LOCKED
- [x] Model: `Qwen/Qwen3.5-9B`
- [x] Engine: vLLM (pin exact version: `vllm==0.36.0`)
- [x] Workload shape: ISL = `4096`, OSL = `512`
- [x] Concurrency: C = 10
- [x] Quantization allowed?: No
- [x] Datatype: `BF16` (A100 native default; FP16 also supported)

## 2. Hardware & Topology (`nvidia-smi` / `nvidia-smi topo -m`): LOCKED
- [x] Driver / CUDA / PyTorch versions: `610.57.04 / CUDA UMD 13.3 / PyTorch 2.14.0+cu130 (CUDA 13.0) / vLLM 0.36.0` (`nvcc` not in PATH)
- [x] Specs: `NVIDIA A100 80GB PCIe` Theoretical Specs & Ridge Point (BF16/FP16):
    - Compute peak (dense BF16/FP16 Tensor Core): `312 TFLOPS`
    - Memory bandwidth (HBM2e): `1,935 GB/s` (`~1.935 TB/s`)
    - Ridge point: `312 / 1.935 ≈ 161.2 FLOP/byte`
        - Below `161.2 FLOP/byte` → HBM-bandwidth bound (decode)
        - Above `161.2 FLOP/byte` → compute bound (prefill)

## 3. Baseline & Layout Runs: LOCKED
- [x] Default `TP=1` (single-GPU baseline; `1× A100 80GB PCIe` currently allocated)

## 4. Launch config:
- command:
vllm serve Qwen/Qwen3.5-9B \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --seed 42 \
  --no-enable-log-requests

## 5. Benchmarking:
### Warmup
vllm bench serve \
  --backend openai \
  --base-url http://localhost:8000 \
  --endpoint /v1/completions \
  --model Qwen/Qwen3.5-9B \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 512 \
  --max-concurrency 10 \
  --num-prompts 100 \
  --ignore-eos
### actual
mkdir -p ./bench_results
vllm bench serve \
  --backend openai \
  --base-url http://localhost:8000 \
  --endpoint /v1/completions \
  --model Qwen/Qwen3.5-9B \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 512 \
  --max-concurrency 10 \
  --num-prompts 100 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --save-result \
  --result-dir ./bench_results

## 6. Nsight system
VLLM_WORKER_MULTIPROC_METHOD=spawn nsys launch \
  --trace=cuda,nvtx \
  --cuda-graph-trace=node \
  vllm serve Qwen/Qwen3.5-9B \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --no-enable-prefix-caching \
    --seed 42 \
    --no-enable-log-requests

# 1. Quick 5-prompt warmup (not recorded)
vllm bench serve \
  --backend openai --base-url http://localhost:8000 --endpoint /v1/completions \
  --model Qwen/Qwen3.5-9B --dataset-name random \
  --random-input-len 4096 --random-output-len 512 \
  --max-concurrency 10 --num-prompts 5 --ignore-eos

# 2. Start recording, run 15-prompt bench, stop recording
nsys start -o /gpfs/projects/MaffeiGroup/2027/baseline_c10 --force-overwrite=true

vllm bench serve \
  --backend openai --base-url http://localhost:8000 --endpoint /v1/completions \
  --model Qwen/Qwen3.5-9B --dataset-name random \
  --random-input-len 4096 --random-output-len 512 \
  --max-concurrency 10 --num-prompts 15 --ignore-eos

nsys stop


# 1. Top 20 GPU kernels by total time
nsys stats --report cuda_gpu_kern_sum --format table baseline_c10.nsys-rep | head -n 30

# 2. CUDA API calls (shows CPU sync / launch overhead)
nsys stats --report cuda_api_sum --format table baseline_c10.nsys-rep | head -n 25



### max-num-batched-tokens to cap the no of tokens in a forward pass
vllm serve Qwen/Qwen3.5-9B \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --seed 42 \
  --no-enable-log-requests \
  --max-num-batched-tokens 2048

-- warnup 10
vllm bench serve \
  --backend openai \
  --base-url http://localhost:8000 \
  --endpoint /v1/completions \
  --model Qwen/Qwen3.5-9B \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 512 \
  --max-concurrency 10 \
  --num-prompts 100 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --save-result \
  --num-warmups 10 \
  --result-dir ./bench_results

## Comparision 1024 / 2048 / 4096
| Metric | `1024` | `2048` (default) | `4096` | Best |
| --- | --- | --- | --- | --- |
| Output tok/s | `501.03` | `504.17` | `508.03` | `4096` (`+0.8%` vs `2048`) |
| P50 TTFT | `714.6 ms` | `974.2 ms` | `1,520.4 ms` | `1024` (`4096` is `+56%`) |
| P95 TTFT | `1,811.2 ms` | `1,764.1 ms` | `1,865.6 ms` | `2048` |
| Mean TPOT | `18.34 ms` | `17.87 ms` | `16.96 ms` | `4096` (`-5.1%` vs `2048`) |
| P95 ITL | `86.86 ms` | `13.95 ms` | `13.93 ms` | `4096` / `2048` |
| P99 ITL | `89.94 ms` | `163.47 ms` | `268.49 ms` | `1024` |
| Mean / P99 E2EL | `10.20 / 12.66 s` | `10.14 / 12.28 s` | `10.07 / 11.81 s` | `4096` |

-- balanced is 2048;

### Keep max-num-batched-tokens at default (2048)
vllm serve Qwen/Qwen3.5-9B \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --compilation-config '{"mode": 3}' \
  --seed 42 \
  --no-enable-log-requests

# Measured run
vllm bench serve \
  --backend openai --base-url http://localhost:8000 --endpoint /v1/completions \
  --model Qwen/Qwen3.5-9B --dataset-name random \
  --random-input-len 4096 --random-output-len 512 \
  --max-concurrency 10 --num-prompts 100 --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --save-result \
  --num-warmups 10 \
  --result-dir ./bench_results


-- Nsight Sys:
VLLM_WORKER_MULTIPROC_METHOD=spawn nsys launch \
  --trace=cuda,nvtx \
  --cuda-graph-trace=node \
  vllm serve Qwen/Qwen3.5-9B \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --no-enable-prefix-caching \
    --seed 42 \
    --no-enable-log-requests \
    --max-num-batched-tokens 2048

### Launch server with FLASHINFER
vllm serve Qwen/Qwen3.5-9B \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --attention-backend FLASHINFER \
  --speculative-config '{"method": "dflash", "num_speculative_tokens": 3}' \
  --seed 42 \
  --no-enable-log-requests

vllm bench serve \
  --backend openai \
  --base-url http://localhost:8000 \
  --endpoint /v1/completions \
  --model RedHatAI/Qwen3.5-9B-quantized.w8a8 \
  --dataset-name custom \
  --dataset-path ./real_code_4k.jsonl \
  --custom-output-len 512 \
  --skip-chat-template \
  --temperature 0 \
  --max-concurrency 10 \
  --num-prompts 100 \
  --num-warmups 10 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --save-result \
  --result-dir ./bench_results

### SGLANG

SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python -m sglang.launch_server   \
  --model-path RedHatAI/Qwen3.5-9B-quantized.w8a8   --dtype bfloat16   --context-length 32768 \   
  --chunked-prefill-size 2048 \
  --mem-fraction-static 0.90 \
  --disable-radix-cache \
  --attention-backend flashinfer   \
  --speculative-algorithm DFLASH   \
  --speculative-draft-model-path z-lab/Qwen3.5-9B-DFlash   \
  --speculative-dflash-block-size 7   \
  --speculative-draft-attention-backend flashinfer   \
  --tp-size 1   \
  --port 8000

# Quick 10-prompt warmup
python -m sglang.benchmark.server_traffic \
  --backend sglang-oai \
  --host 127.0.0.1 --port 8000 \
  --model RedHatAI/Qwen3.5-9B-quantized.w8a8 \
  --dataset-name sharegpt \
  --dataset-path ./real_code_4k_sglang.json \
  --sharegpt-output-len 512 \
  --extra-request-body '{"temperature": 0, "ignore_eos": true}' \
  --max-concurrency 10 \
  --num-prompts 10

# Measured 100-prompt run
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



scp milan1:/gpfs/projects/MaffeiGroup/2027/inf_optim_12262026/.venv/lib/python3.11/site-packages/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py C:\Users\bandh\Documents\2027\inf_optim_12262026\
scp milan1:/gpfs/projects/MaffeiGroup/2027/inf_optim_12262026/.venv/lib/python3.11/site-packages/sglang/srt/layers/attention/linear/kernels/gdn_triton.py C:\Users\bandh\Documents\2027\inf_optim_12262026\


scp C:\Users\bandh\Documents\2027\inf_optim_12262026\fused_sigmoid_gating_recurrent.py milan1:/gpfs/projects/MaffeiGroup/2027/inf_optim_12262026/.venv/lib/python3.11/site-packages/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py






cd /gpfs/projects/MaffeiGroup/2027/inf_optim_12262026

SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 nsys launch \
  --trace=cuda,nvtx \
  --cuda-graph-trace=node \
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
    --port 8000


