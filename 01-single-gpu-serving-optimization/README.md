# Speeding Up `Qwen3.5-9B` on One `A100 80GB` (`505 → 1,184 tok/s`, `2.34×`)

Under fixed constraints (**`1× NVIDIA A100 80GB PCIe`**, **10 concurrent users**, **`4096` input / `512` output tokens**, **no prefix caching**), I sped up `Qwen/Qwen3.5-9B` from **`504.75` to `1,183.98` output tok/s (`2.34×`)**, cutting time per token from **`17.87 ms → 7.42 ms`** and average request latency from **`10.13 s → 4.26 s`**. Below is the exact path I followed—what worked, what didn't, and how profiling guided when to stop.

---

## Summary Results (`100` prompts, `4096/512`, `C=10`)

| Stage | Setup | Out tok/s | TTFT Mean / P95 (ms) | TPOT Mean / P95 (ms) | ITL Mean / P95 (ms) | Mean E2EL |
|---|---|---:|---|---|---|---|
| **Baseline** | `vLLM` `BF16`, `FLASH_ATTN`, `batched=2048` (`random`) | `504.75` | `998.19 / 1757.99` | `17.87 / 18.81` | `17.87 / 13.96` | `10.13 s` |
| **Best Lossless (`BF16`)** | `vLLM` `BF16`, `FLASHINFER`, `DFlash k=6`, `batched=2048` (`real_code_4k`) | `891.57` (`1.77×`) | `747.57 / 1978.32` | `9.60 / 13.27` | `49.21 / 172.45` | `5.65 s` |
| **Best `vLLM` Quantized** | `vLLM` `W8A8` (`RedHatAI`), `FLASHINFER`, `DFlash k=6`, `batched=1024` (`real_code_4k`) | `1,080.45` (`2.14×`) | `701.11 / 1615.59` | `7.73 / 10.40` | `39.90 / 77.80` | `4.65 s` |
| **Best Overall (`SGLang`)** | `SGLang` `W8A8` (`RedHatAI`), `flashinfer`, `DFLASH block=7`, `chunk=2048` (`real_code_4k`) | **`1,183.98` (`2.34×`)** | **`463.10 / 1286.46`** | **`7.42 / 10.93`** | **`7.43 / 32.10`** | **`4.26 s`** |

*Full 19-run log (with P50/P99 & vLLM/SGLang ITL metric notes):* [benchmarking.md](./benchmarking.md)

---

## How I Got There

### 1. Breaking Up Long Prefills (`max-num-batched-tokens`)
Early runs had high tail inter-token latency (P99 ITL `163–268 ms`) because long `4K` prefills were stalling active decode requests. To break prefill into smaller chunks, I tested three `max-num-batched-tokens` sizes in `vLLM`:

| `max-num-batched-tokens` | Out tok/s | Mean TPOT | Mean TTFT | P99 ITL |
|---:|---:|---:|---:|---:|
| `4096` | `508.03` | `16.96 ms` | `1,404.40 ms` | `268.49 ms` |
| **`2048` (chosen)** | **`504.75`** | **`17.87 ms`** | **`998.19 ms`** | **`163.17 ms`** |
| `1024` | `501.03` | `18.34 ms` | `824.37 ms` | `89.94 ms` |

**`2048`** gave the best balance across throughput, TTFT, and decode latency before moving on to kernel profiling.

### 2. Profiling Top Kernels & Testing a Custom Triton GEMM (`nsys` + `ncu`)
I profiled the `2048` `vLLM` baseline with `nsys` and `ncu`. The GPU was already `99.3%` active, with **`82.2%`** of kernel time spent in matrix multiplies (`GEMMs`):

| # | Kernel | Role | Share |
|---|---|---|---:|
| 1 | `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn` | Decode `gate_up_proj` | `29.1%` |
| 2 | `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | Decode `down_proj / o_proj` | `17.7%` |
| 3 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn` | Prefill GEMM | `15.7%` |
| 4 | `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | Decode `qkv / in_proj` | `11.5%` |
| 5 | `flash::flash_fwd_splitkv_kernel` | Decode attention | `5.4%` |
| 6 | `ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn` | Prefill GEMM | `4.6%` |
| 7 | `cublasLt::splitKreduce_kernel` | Split-K reduction | `2.8%` |
| 8 | `fused_recurrent_gated_delta_rule_packed_decode_kernel` | Decode GDN | `2.6%` |
| 9 | `flashinfer::FusedAddRMSNormKernel` | RMSNorm + residual | `2.0%` |
| 10 | `vllm::act_and_mul_kernel` | SwiGLU activation | `1.4%` |

**GEMM total:** `#1–#4` = **`74.0%`** | All GEMMs (`#1–#4`, `#6–#7`, `+0.8%` `cutlass`) = **`82.2%`** of GPU time.

The catch was batch size: at `C=10`, decode only processes `10` tokens at once (`M=10`). Reading all the weights from memory just to multiply `10` tokens meant the GPU spent almost all its time waiting on memory bandwidth (~`10` ops per byte vs. A100's `161.2` compute-bound threshold). `ncu` also showed uneven work distribution across A100's `108` SMs (e.g., `64` blocks on `down_proj` leaving `44` SMs idle, and `192` blocks on `gate_up_proj` running in 2 uneven passes with `24` SMs idle on the second pass).

To check if I could beat `cuBLAS` on these small shapes, I wrote custom Split-K Triton kernels ([bench_splitk.py](./bench_splitk.py) → [bench_splitk_v2.py](./bench_splitk_v2.py) → [bench_splitk_v3.py](./bench_splitk_v3.py)) using `block_ptr` and L2 cache hints. Memory throughput improved from `34.1%` → `68.0%` → **`71.06%`** (`86.78 µs`), matching `cuBLAS`'s `71.46%` (`86.40 µs`)—but Split-K still adds an extra reduction step afterward without raising the hardware memory-bandwidth ceiling at `M=10`. So I dropped custom GEMM tuning.

### 3. Testing `vLLM` Compiler & Attention Backends
Next, I tested `vLLM`'s remaining built-in knobs before changing algorithms:
- **Compilation (`-cc mode:3`):** `vLLM` forced compilation back to `NONE` (`mode: 0`) for `Qwen3.5` (Inductor crashed on its Triton conv kernel), giving no change (`505.52 tok/s`).
- **Attention backend (`FLASH_ATTN` → `FLASHINFER`):** Switching to `FLASHINFER` gave a clean bump (`504.75 → 516.35 tok/s`, TPOT `17.87 → 17.06 ms`), while `VLLM_USE_BREAKABLE_CUDAGRAPH=0` made no difference (`515.20 tok/s`).
- *(Also verified GPU clocks/power via `nvidia-smi`—all 4 A100s were already running at `1,410 MHz` / `300 W` with zero throttling.)*

### 4. Speculative Decoding (`MTP` → `DFlash`)
To reuse weights across multiple tokens per step instead of loading them for just `10` tokens, I turned to speculative decoding:
- **Dataset fix:** Non-speculative speed doesn't depend on prompt content, but speculative acceptance does—running `MTP k=3` on `random` tokens failed (`15.07%` acceptance, `443.62 tok/s`) because random tokens aren't predictable. Building a realistic 4K code prompt set (`real_code_4k`) brought `MTP k=3` up to **`770.57 tok/s`** (`3.57` tokens accepted per step).
- **Switching from `MTP` to `DFlash`:** Native `MTP` runs 3 sequential draft passes per step, whereas **`z-lab/Qwen3.5-9B-DFlash`** drafts a whole block in a single parallel pass. On `BF16` with `k=6`, throughput jumped to **`891.57 tok/s`** (`5.15` tokens accepted per step). Dropping `batched` from `2048 → 1024` traded `-2.1%` throughput (`872.40 tok/s`) for `-42%` lower P95 ITL (`172.45 ms → 100.19 ms`).

### 5. Quantizing to `INT8` (`W8A8` vs `W4A16`)
Since the model was still limited by how fast weights moved from memory, I tested quantization with `DFlash k=6`:
- **`W8A8 INT8` (`RedHatAI/Qwen3.5-9B-quantized.w8a8`):** Halved weight bytes and used A100's native `INT8` Tensor Cores (`624 TOPS`) with zero drop in acceptance (`5.19` tokens / `69.83%`). `vLLM` jumped to **`1,080.45 tok/s`** (`7.73 ms` Mean TPOT, `701 ms` Mean / `1,616 ms` P95 TTFT, `77.80 ms` P95 ITL).
- **`W4A16 INT4` (`Intel/Qwen3.5-9B-int4-AutoRound`):** Dropped to **`784.38 tok/s`**—slower than `BF16`—because A100 doesn't have native `INT4` Tensor Cores and pays dequantization overhead on both verification (`M=70`) and prefill.
- **`vLLM --async-scheduling`:** Tested async scheduling to hide CPU overhead, but in `vLLM 0.36.0` it broke `DFlash` draft conditioning (`69.83% → 6.93%` acceptance, `492.24 tok/s`).

### 6. Switching to `SGLang` (`K=7` / `block=7`, Best Result)
To overlap CPU scheduling and planning cleanly with GPU execution, I moved the `W8A8 + DFlash` setup to **`SGLang`** (`SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`, `--speculative-dflash-block-size 7` + `flashinfer`):
- At `chunk=1024`, `SGLang` beat `vLLM` (`1,117.09 tok/s`, `500 ms` Mean / `1,317 ms` P95 TTFT).
- At `chunk=2048`, it hit our overall best: **`1,183.98 tok/s`** (**`2.34×`** baseline), **`7.42 ms` Mean TPOT**, **`463 ms` Mean / `1,286 ms` P95 TTFT**, and **`4.26 s` Mean E2EL** (`5.25` accept length).
- **Testing `--enable-torch-compile`:** It initially crashed PyTorch Inductor on Qwen3.5's 2D-grid Triton kernels (`_grid_2` error). Wrapping `causal_conv1d_update` ([causal_conv1d_triton.py](./causal_conv1d_triton.py)) and `fused_sigmoid_gating_delta_rule_update` ([fused_sigmoid_gating_recurrent.py](./fused_sigmoid_gating_recurrent.py)) as PyTorch `custom_op`s fixed compilation cleanly (`7.40 → 7.23 ms` median TPOT), but net throughput stayed flat (`1,162.52 tok/s`) because `SGLang` CUDA graphs were already active.

---

## Key Takeaways
- **What moved the needle (`2.34×`):** Weight reuse (`DFlash` turning `M=10` into `M=70`), halving weight traffic (`W8A8 INT8`), and `SGLang`'s overlap scheduling—not GEMM micro-tuning (custom Triton Split-K only tied `cuBLAS` at `M=10`).
- **Why I stopped tuning single-GPU kernels:** A final `nsys` trace on the `1,184 tok/s` `SGLang` run (`87.5%` inside CUDA graphs) showed `GDN` verify (`4.3%`), `RMSNorm` (`3.6%`), `SwiGLU` (`1.9%`), and `INT8` quant (`1.9%`) are all small slices, making custom CUDA kernels low ROI.
- **Only remaining `>10%` levers:** `RedHatAI`'s `W8A8` checkpoint skipped all 24 `linear_attn` layers (`42%` of CUDA-graph GPU time is still `BF16` GEMMs)—quantizing those projections or scaling to **`TP=2` over NVLink** are the only big jumps left.

---

## Run the Best Config (`1,183.98 tok/s`)

```bash
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python -m sglang.launch_server \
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
```

```bash
python -m sglang.benchmark.server_traffic \
  --backend sglang-oai --host 127.0.0.1 --port 8000 \
  --model RedHatAI/Qwen3.5-9B-quantized.w8a8 \
  --dataset-name sharegpt --dataset-path ./real_code_4k_sglang.json \
  --sharegpt-output-len 512 \
  --extra-request-body '{"temperature": 0, "ignore_eos": true}' \
  --max-concurrency 10 --num-prompts 100
```

## Repo Files
- [prepare_dataset.py](./prepare_dataset.py) — Generates the 100 × 4096-token Python code benchmark datasets
- [benchmarking.md](./benchmarking.md) — Complete 19-run table + `nsys`/`ncu` kernel measurements
- [bench_splitk.py](./bench_splitk.py), [bench_splitk_v2.py](./bench_splitk_v2.py), [bench_splitk_v3.py](./bench_splitk_v3.py) — Triton Split-K experiments
- [causal_conv1d_triton.py](./causal_conv1d_triton.py), [fused_sigmoid_gating_recurrent.py](./fused_sigmoid_gating_recurrent.py) — `custom_op` patches for `--enable-torch-compile`
