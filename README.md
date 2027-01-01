# LLM Inference Optimizations

This is a collection of my systems-level LLM inference optimization studies across production serving setups—covering **runtime scheduling, speculative decoding, quantization, multi-GPU topology placement**, and upcoming work in **custom CUDA/Triton kernels and prefill/decode (PD) disaggregation**.

Every study follows the same engineering workflow: benchmark a realistic workload under latency/concurrency constraints, isolate the actual hardware or scheduling bottleneck using Nsight Systems (`nsys`), Nsight Compute (`ncu`), and CUPTI traces, and apply fixes backed by profiler evidence. Below are the completed case studies.

---

## Case Studies

| # | Focus Area | Workload & Hardware | Bottleneck Identified | Optimization & Measured Impact | Study |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Single-GPU Latency & Throughput** | `Qwen/Qwen3.5-9B` · `1× A100-80GB` (`TP=1`) | Memory-bandwidth bound `M=10` decode GEMMs & host scheduling stalls | **`504.75 → 1,183.98 tok/s` (`2.34×`)** via `DFlash` block speculation + `W8A8` INT8 + overlap scheduling (`TPOT 17.87 → 7.42 ms`) | [`01-single-gpu-serving-optimization/`](./01-single-gpu-serving-optimization/) |
| **02** | **Multi-GPU Parallelism & Topology** | `Qwen/Qwen3.5-27B` · `4× A100-80GB` (`NV12` + `SYS`) | `130` collectives/step crossing `SYS` PCIe/UPI (`33.5` vs. `174.9 GB/s` NVLink) | **`2× TP=2 (DP=2)` outperforms `TP=4` by `1.96×`** (`11,544.4 vs. 5,903.5 tok/s` prefill total; `2,200.5 vs. 1,121.1 tok/s` decode output) | [`02-multi-gpu-tp-scaling/`](./02-multi-gpu-tp-scaling/) |

---

## Technical Scope

- **[`01-single-gpu-serving-optimization/`](./01-single-gpu-serving-optimization/):** Breaks single-GPU HBM bandwidth starvation via parallel block drafting (`DFlash`), native `INT8` Tensor Core execution (`W8A8`), and overlap scheduling (`SGLang`)—while documenting via `nsys`/`ncu` why custom Split-K Triton GEMMs and Inductor `torch.compile` hit diminishing returns once CUDA graphs cover `87.5%` of GPU time.
- **[`02-multi-gpu-tp-scaling/`](./02-multi-gpu-tp-scaling/):** Uses NVTX-to-CUPTI kernel decomposition (`cross_device_reduce_1stage` vs. NCCL `RING_LL`) to prove `TP=4` bottlenecks on cross-socket `SYS` collectives rather than kernel compute, establishing the deployment rule of keeping Tensor Parallelism inside `NVLink` pairs (`1× TP=2`) and scaling Data Parallelism (`DP=2`) across sockets.