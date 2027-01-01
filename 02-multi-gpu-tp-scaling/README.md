# vLLM Tensor Parallelism Scaling Study: `Qwen/Qwen3.5-27B` on 4× NVIDIA A100-80GB PCIe

**Question:** On a dual-socket 4× A100-80GB PCIe node (`0↔1` and `2↔3` paired via `NV12` NVLink; cross-socket pairs connected via `SYS` PCIe/UPI), should you serve `Qwen/Qwen3.5-27B` (`43.1 GiB/GPU` KV cache on `TP=2`) by scaling one instance to **`TP=4`**, or keep TP inside each NVLink pair and deploy **`2× TP=2 (DP=2)`**?

**Bottom line:** Stop Tensor Parallelism at the `NV12` boundary (**`TP=2`**). Scaling to **`TP=4`** crosses `SYS` via NCCL (`33.5 GB/s` vs. `174.9 GB/s` on `NV12`), stalling batched decode and regressing intermediate prefill. Re-deploying those same 4 GPUs as **`2× TP=2 (DP=2)`** delivers **`1.96×` higher cluster throughput** than `TP=4` on both prefill-heavy (`11,544.4 vs. 5,903.5 tok/s` total) and decode-heavy (`2,200.5 vs. 1,121.1 tok/s` output) workloads.

---

## Key Findings at a Glance

*(Notation: `M` = prefill tokens; `C` = decode concurrency / active batch size in steady state. All comparison columns read **Left vs. Right**.)*

### 1. `1× TP=2` (`0,1 NV12`) vs. `TP=4` (`0,1,2,3 SYS`): Where `TP=4` Stalls

This model executes **130 sequential collectives/step** (`129` AllReduces + `1` logits AllGather):
- **`1× TP=2` (`0,1 NV12`):** NVLink (`174.9 GB/s`) completes those `130` collectives in **`0.85–1.26 ms` in decode (`4.0%–4.7%`)** and **`5.7–72.1 ms` in prefill (`6.5%–8.4%`)**.
- **`TP=4` (`0,1,2,3 SYS`):** PCIe/UPI (`33.5 GB/s` NCCL) slows those `130` collectives to **`3.40–11.45 ms` in decode (`22.4%–43.8%`)** and **`69.7–506.7 ms` in prefill (`50.8%–61.8%`)** — regressing intermediate prefill and stalling batched decode:

| Regime | Metric | `1× TP=2` (`NV12`) | `TP=4` (`SYS`) | `1× TP=2` vs. `TP=4` |
| :--- | :--- | :---: | :---: | :--- |
| **Intermediate Prefill (`M=512`)** | Step time (`comm %`) | **81.9 ms** (`7.0%`) | 112.8 ms (`61.8%`) | **1.38× faster** |
| **Intermediate Prefill (`M=2048`)** | Step time (`comm %`) | **281.8 ms** (`8.4%`) | 317.8 ms (`58.4%`) | **1.13× faster** |
| **Long Prefill (`M=8192`)** | Step time (`comm %`) | 1,108.2 ms (`6.5%`) | **997.7 ms** (`50.8%`) | `1.11× slower` (`TP=4`: `50.8%` comm) |
| **Batched Decode (`C=32`)** | Micro step (`comm`) | 26.89 ms (`1.26 ms`) | 26.12 ms (`11.45 ms`) | **9.1× less comm**, `1.03×` slower step |
| | Macro output (`256×1024`) | 1,099.8 tok/s | 1,121.1 tok/s | `0.98× (-1.9%)` at `0.5×` GPUs |
| **Low-Batch Decode (`C=1` / `C=8`)** | Micro step (`C=1` / `C=8`) | 20.96 / 22.82 ms | **15.17 / 17.40 ms** | `1.38× / 1.31× slower` (`TP=4` `≤ 2.4%` MFU) |

---

### 2. `2× TP=2 (DP=2)` on `(0,1) + (2,3)` vs. `TP=4` (`0,1,2,3 SYS`): `2× TP=2` Wins

Keeping each `TP=2` replica inside its NVLink pair and scaling Data Parallelism (`DP=2`) across sockets eliminates cross-`SYS` AllReduces:

| Workload & Comparison | Metric | `2× TP=2 (DP=2)` | `TP=4` (`SYS`) | `2× TP=2` vs. `TP=4` |
| :--- | :--- | :---: | :---: | :--- |
| **Prefill-Heavy (`8192×128`)** | Input / Output (`tok/s`) | **11,366.8 / 177.6** | 5,812.6 / 90.8 | **1.96× higher throughput** |
| `2× TP=2` at `C=32` vs. `TP=4` at `C=32` | Total `in+out` (`tok/s`) | **11,544.4** | 5,903.5 | **1.96× higher total** |
| | p99 TTFT (`s`) | **20.0** | 41.9 | **2.09× lower p99 TTFT** |
| **Decode-Heavy (`256×1024`)** | Output (`tok/s`) | **1,246.2** | 1,121.1 | **1.11× higher throughput** |
| `2× TP=2` at `C=32` vs. `TP=4` at `C=32` | Med TTFT (`ms`) | **408.0** | 896.4 | **2.20× lower TTFT** |
| | Med TPOT (`ms`) | **25.1** | 27.6 | **1.10× faster TPOT** |
| **Decode-Heavy (`256×1024`)** | Output / Total (`tok/s`) | **2,200.5 / 2,750.7** | 1,121.1 / 1,401.4 | **1.96× higher throughput** |
| `2× TP=2` at `C=64` vs. `TP=4` at `C=32` | Med TPOT (`ms`) | 28.1 | 27.6 | **~Parity (`1.02×`)** |

---

## Hardware, Model & Runtime Config

| Component | Specification |
| :--- | :--- |
| **GPUs** | 4× NVIDIA A100-80GB PCIe (`311.96 TFLOPs/s` BF16, `1,935.36 GB/s` HBM2e, Ridge Point `161.21 FLOPs/Byte`) |
| **Topology** | Dual-socket: `GPU0↔GPU1` (`NV12`, NUMA 0), `GPU2↔GPU3` (`NV12`, NUMA 1); cross-pair = `SYS` (PCIe + UPI) |
| **Software** | `vLLM 0.27.1` · `PyTorch 2.13.0+cu130` · `CUDA 13.0` · `NCCL 2.29.7` · `Python 3.11.14` |
| **Model** | `Qwen/Qwen3.5-27B` (64 layers: 48 Linear-Attn / Gated DeltaNet + 16 Full-Attn in 3:1 ratio, `d_model=5120`) |
| **KV Cache (`TP=2`)** | `25.85 GiB/GPU` model footprint, leaving `43.07 GiB/GPU` KV cache (`86.14 GiB` per `TP=2` pair) |
| **Online Serving (`vllm serve`)** | `--dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90 --no-enable-prefix-caching` (default `max_num_batched_tokens=2048`; `CUDA graphs` up to `512` PIECEWISE / `256` FULL decode) |
| **Micro-Profiling (`profile_tp_step.py`)** | Offline `vllm.LLM` with `--max-model-len 16384 --gpu-memory-utilization 0.90` (default `max_num_batched_tokens=8192` so `M=8192` prefill runs unchunked in one step) |

*Single-GPU `TP=1` baseline numbers (`17.0 GiB` KV cache) are preserved in [docs/TP1_BASELINE_APPENDIX.md](docs/TP1_BASELINE_APPENDIX.md).*

---

## 1. End-to-End Serving Benchmarks (`1× TP=2` vs. `TP=4`)

### Prefill-Heavy (`8192` input $\times$ `128` output)

| $C$ | Metric | `1× TP=2` (`NV12`) | `TP=4` (`SYS`) | `1× TP=2` vs. `TP=4` |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Median TTFT (ms) | 1,362.1 | 1,356.3 | 1.00× (flat) |
| | Median TPOT (ms) | 21.83 | **15.62** | 1.40× slower |
| | Total (`in+out`) / Output (tok/s) | 1,977.6 / 30.4 | **2,490.2 / 38.3** | 0.79× |
| | MFU (%) | **17.2%** | 10.9% | **1.58×** |
| **8** | Median TTFT (ms) | **2,548.0** | 2,651.6 | **1.04× faster** |
| | Median TPOT (ms) | 80.63 | 78.41 | 1.03× slower |
| | Total (`in+out`) / Output (tok/s) | 5,188.0 / 79.8 | 5,251.5 / 80.8 | 0.99× (-1.2%) |
| | MFU (%) | **45.2%** | 22.9% | **1.97×** |
| **32** | Median TTFT (ms) | 2,733.5 | 2,735.1 | 1.00× (flat) |
| | p99 TTFT (ms) | **40,392.6** | 41,889.3 | **1.04× faster** |
| | Total (`in+out`) / Output (tok/s) | **5,947.0 / 91.5** | 5,903.5 / 90.8 | **1.01× (+0.7%)** |
| | MFU (%) | **51.9%** | 25.7% | **2.02×** |

### Decode-Heavy (`256` input $\times$ `1024` output)

| $C$ | Metric | `1× TP=2` (`NV12`) | `TP=4` (`SYS`) | `1× TP=2` vs. `TP=4` |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Median TTFT (ms) | **66.0** | 70.6 | **1.07× faster** |
| | Median TPOT (ms) | 21.44 | **15.76** | 1.36× slower |
| | Output (tok/s) | 46.5 | **63.2** | 0.74× |
| | MFU (%) | **0.5%** | 0.3% | **1.67×** |
| **8** | Median TTFT (ms) | **351.5** | 362.3 | **1.03× faster** |
| | Median TPOT (ms) | 23.28 | **18.06** | 1.29× slower |
| | Output (tok/s) | 339.0 | **434.9** | 0.78× |
| | MFU (%) | **3.7%** | 2.4% | **1.54×** |
| **32** | Median TTFT (ms) | **859.6** | 896.4 | **1.04× faster** |
| | Median TPOT (ms) | 28.27 | 27.64 | 1.02× (flat) |
| | Output (tok/s) | 1,099.8 | 1,121.1 | 0.98× (-1.9%) |
| | MFU (%) | **12.0%** | 6.1% | **1.97×** |

<p align="center">
  <img src="results/plots/macro_scaling_dashboard.png" width="95%" alt="Macro Scaling Dashboard"/>
</p>
<p align="center"><sub><em>Figure 1: Macro serving dashboard (blue series shows the single-GPU <code>TP=1</code> baseline; full <code>TP=1</code> numbers are in <a href="docs/TP1_BASELINE_APPENDIX.md">docs/TP1_BASELINE_APPENDIX.md</a>).</em></sub></p>

---

## 2. Interconnect & Kernel Root Cause (`1× TP=2` vs. `TP=4`)

### A. Raw NCCL AllReduce Bandwidth (`torch.distributed`, `bf16`)

| Message Size | `1× TP=2` (`0,1 NV12`) | `TP=4` (`0,1,2,3 SYS`) | `1× TP=2` vs. `TP=4` |
| :--- | :---: | :---: | :--- |
| **`20 MB` (`M=2048`)** | **0.15 ms (`142.3 GB/s`)** | 1.42 ms (`22.1 GB/s`) | **6.4× higher busBW** |
| **`80 MB` (`M=8192`)** | **0.48 ms (`174.9 GB/s`)** | 3.76 ms (`33.5 GB/s`) | **5.2× higher busBW** |

### B. Micro-Trace Kernel Decomposition (`NVTX` + `CUPTI`)

Using `nsys profile --cuda-graph-trace=node` and worker-level CUDA profiler isolation (`NVTX_EVENTS` -> `CUPTI_ACTIVITY_KIND_RUNTIME` -> `CUPTI_ACTIVITY_KIND_KERNEL`), we decomposed prefill steps (`M=512, 2048, 8192`) and 20 steady-state CUDA-graphed decode steps (active batch sizes matching macro `C=1, 8, 32`):

#### Prefill Micro Scaling (`M=512, 2048, 8192`)

| Workload | `TP` | Step (ms) | $T_{\text{comp}}$ (ms) | $T_{\text{comm}}$ (ms) | Comm (%) | GEMM (ms) | DeltaNet (ms) | FlashAttn (ms) | ms/Barrier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prefill `M=512`** | `1× TP=2` | **81.87** | 76.17 | 5.70 | 7.0% | 64.66 | 4.88 | 0.67 | 0.0438 |
| | `TP=4` | 112.78 | 43.13 | 69.65 | **61.8%** | 34.23 | 3.50 | 0.58 | 0.5358 |
| **Prefill `M=2048`** | `1× TP=2` | **281.76** | 258.17 | 23.60 | 8.4% | 217.27 | 17.65 | 5.13 | 0.1815 |
| | `TP=4` | 317.79 | 132.08 | 185.71 | **58.4%** | 106.70 | 9.47 | 2.78 | 1.4285 |
| **Prefill `M=8192`** | `1× TP=2` | 1,108.23 | 1,036.16 | 72.07 | 6.5% | 845.82 | 65.97 | 58.88 | 0.5544 |
| | `TP=4` | **997.74** | 491.09 | 506.66 | **50.8%** | 382.41 | 35.22 | 26.53 | 3.8973 |

#### Pure Steady-State Decode Scaling (`C=1, 8, 32`)

| Workload | `TP` | Step (ms) | $T_{\text{comp}}$ (ms) | $T_{\text{comm}}$ (ms) | Comm (%) | GEMM (ms) | DeltaNet (ms) | FlashAttn (ms) | ms/Barrier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decode `C=1`** | `1× TP=2` | 20.96 | 20.10 | 0.85 | 4.1% | 17.28 | 0.53 | 0.57 | 0.0066 |
| | `TP=4` | **15.17** | 11.76 | 3.40 | 22.4% | 9.02 | 0.49 | 0.70 | 0.0262 |
| **Decode `C=8`** | `1× TP=2` | 22.82 | 21.90 | 0.92 | 4.0% | 19.05 | 1.10 | 0.35 | 0.0071 |
| | `TP=4` | **17.40** | 12.70 | 4.70 | 27.0% | 10.29 | 0.78 | 0.38 | 0.0362 |
| **Decode `C=32`** | `1× TP=2` | 26.89 | 25.63 | 1.26 | 4.7% | 20.30 | 3.15 | 0.53 | 0.0097 |
| | `TP=4` | 26.12 | 14.67 | 11.45 | **43.8%** | 11.23 | 1.67 | 0.44 | 0.0881 |

<p align="center">
  <img src="results/plots/micro_scaling_decomposition.png" width="95%" alt="Micro Scaling Decomposition"/>
</p>
<p align="center"><sub><em>Figure 2: Compute vs. communication decomposition (blue series shows the single-GPU <code>TP=1</code> baseline; full <code>TP=1</code> breakdown is in <a href="docs/TP1_BASELINE_APPENDIX.md">docs/TP1_BASELINE_APPENDIX.md</a>).</em></sub></p>

### Why `TP=4` Is Interconnect-Bound (Not Compute-Bound)
1. **Compute (`GEMM` + `DeltaNet` + `FlashAttn`) scales cleanly from `1× TP=2` to `TP=4`:** At `M=8192`, compute drops **2.11×** (`1,036.16 → 491.09 ms`); at `Decode C=32`, DeltaNet drops **1.89×** (`3.15 → 1.67 ms`) and GEMM drops **1.81×** (`20.30 → 11.23 ms`). The bottleneck at `TP=4` is not kernel compute—it is **130 sequential AllReduce/AllGather barriers per step** crossing `SYS`.
2. **`NV12` P2P (`cross_device_reduce`) vs. `SYS` NCCL Ring:** At `C=1–32`, `1× TP=2` (`NV12`) finishes each barrier in **6.6–9.7 µs**. Across `SYS`, `TP=4` disables custom P2P and falls back to `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` (`26.2–88.1 µs/barrier`), inflating `C=32` comm **9.1×** (`1.26 → 11.45 ms`).

---

## Reproduction

```bash
# 1. Start server (recommended 2x TP=2 DP=2 on 4 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/launch_server.sh 2 2 8000

# 2. Macro benchmarks (per TP)
bash scripts/run_benchmarks.sh Qwen/Qwen3.5-27B 2 8000 127.0.0.1
python3 scripts/parse_macro_results.py
python3 scripts/plot_macro_results.py

# 3. Single-capture NVTX+CUPTI micro-trace suites & plots
bash scripts/run_micro_profiling.sh all
python3 scripts/parse_micro_traces.py
python3 scripts/plot_micro_scaling.py
```

---

## Repository Structure

```text
vllm-tp-scaling-study/
├── README.md
├── docs/
│   ├── THEORETICAL_ROOFLINE_MODEL.md
│   └── TP1_BASELINE_APPENDIX.md         # Archived TP=1 single-GPU baseline tables
├── env_info/
│   ├── cpu_info.txt / gpu_info.csv / numa_info.txt / software_stack.json / topo_matrix.txt
├── results/
│   ├── MACRO_BENCHMARK_SUMMARY.md
│   ├── MICRO_BENCHMARK_SUMMARY.md
│   ├── micro_trace_results.json
│   ├── tp1/ , tp2/ , tp4/ , dp2_tp2/
│   └── plots/
│       ├── macro_scaling_dashboard.png
│       ├── micro_scaling_decomposition.png
│       └── roofline_model.png (plus ttft, itl, mfu, pareto plots)
└── scripts/
    ├── launch_server.sh
    ├── run_benchmarks.sh / parse_macro_results.py / plot_macro_results.py
    └── profile_tp_step.py / run_micro_profiling.sh / parse_micro_traces.py / plot_micro_scaling.py
```