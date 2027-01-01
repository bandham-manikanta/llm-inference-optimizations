# LLM Inference Optimizations

Empirical systems-level studies profiling and optimizing LLM inference throughput, latency, and hardware utilization on **NVIDIA A100-80GB PCIe** GPUs across **vLLM** and **SGLang**.

Each study isolates hardware ceilings (`HBM2e` bandwidth, `NVLink` vs. `PCIe/UPI` interconnects, SM wave occupancy) using Nsight Systems (`nsys`), Nsight Compute (`ncu`), and end-to-end serving benchmarks before applying targeted runtime or architectural fixes.

---

## Studies

| # | Study | Model & Hardware | Primary Bottleneck | Key Result | Directory |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Single-GPU Serving Optimization** | `Qwen/Qwen3.5-9B` · `1× A100-80GB` (`TP=1`) | Memory-bandwidth bound `M=10` decode GEMMs & synchronous CPU scheduling | **`504.75 → 1,183.98 tok/s` (`2.34×`)** via `W8A8` + `DFlash` + `SGLang` (`TPOT 17.87 → 7.42 ms`) | [`01-single-gpu-serving-optimization/`](./01-single-gpu-serving-optimization/) |
| **02** | **Multi-GPU TP Scaling** | `Qwen/Qwen3.5-27B` · `4× A100-80GB` (`NV12` + `SYS`) | `130` collectives/step across `SYS` (`33.5` vs. `174.9 GB/s` NVLink) | **`2× TP=2 (DP=2)` beats `TP=4` by `1.96×`** (`11,544.4 vs. 5,903.5 tok/s` prefill total; `2,200.5 vs. 1,121.1 tok/s` decode output) | [`02-multi-gpu-tp-scaling/`](./02-multi-gpu-tp-scaling/) |

---

## Narrative Flow

1. **[`01-single-gpu-serving-optimization/`](./01-single-gpu-serving-optimization/):** Pushes one `A100` to its physical ceiling (`2.34×` speedup via weight reuse with `DFlash`, `W8A8` INT8 quantization, and `SGLang` overlap scheduling), proving via `nsys`/`ncu` why custom Split-K Triton GEMM and Inductor `torch.compile` cannot move past the single-GPU memory wall—leaving `TP=2` over NVLink as the next scaling lever.
2. **[`02-multi-gpu-tp-scaling/`](./02-multi-gpu-tp-scaling/):** Evaluates scaling `Qwen/Qwen3.5-27B` across `1× TP=2` (`NV12` NVLink) vs. `TP=4` (`SYS` PCIe/UPI) on 4× A100 PCIe, proving `TP=4` becomes interconnect-bound (`50.8%–61.8%` prefill comm; `43.8%` batched decode comm) and showing **`2× TP=2 (DP=2)`** restores `1.96×` cluster throughput.