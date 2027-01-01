# Appendix: Single-GPU (`TP=1`) Baseline Reference

To keep the main [README.md](../README.md) focused on the architectural `1× TP=2` (`NV12`) vs. `TP=4` (`SYS`) and `2× TP=2 (DP=2)` decision, all single-GPU (`TP=1`) measurements are archived here.

---

## Why `TP=2` Replaced `TP=1` as the Starting Baseline
- **KV Cache Headroom:** Loading `Qwen/Qwen3.5-27B` in BF16 (`~51.8 GiB` weights) onto a single `80 GB` A100 leaves only **`17.03 GiB`** of KV cache (`~279K` tokens total), causing severe queueing at `8192×128, C=32` (`p99 TTFT = 74,404.3 ms`). Moving to `TP=2` cuts per-GPU model footprint to `25.85 GiB` and opens **`43.07 GiB/GPU`** (`86.14 GiB` combined) of KV cache.
- **Interactive Latency & Linear Scaling:** Moving `TP=1 → TP=2` over `NV12` achieves **`1.72×–1.86×` speedup** across both prefill and decode, bringing decode ITL down from `36.9–48.7 ms` to `21.4–28.3 ms`.

---

## 1. End-to-End Serving Benchmarks (`TP=1` vs. `TP=2`)

### Prefill-Heavy (`8192` input $\times$ `128` output)

| $C$ | Metric | `TP=1` | `TP=2` (`NV12`) | `TP=2` vs. `TP=1` |
| :---: | :--- | :---: | :---: | :---: |
| **1** | Median TTFT (ms) | 2,494.2 | 1,362.1 | 1.83× faster |
| | p99 TTFT (ms) | 4,159.0 | 1,798.2 | 2.31× faster |
| | Median ITL / TPOT (ms) | 37.47 | 21.83 | 1.72× faster |
| | Total (`in+out`) / Output (tok/s) | 1,091.6 / 16.8 | 1,977.6 / 30.4 | 1.81× |
| | MFU (%) | 19.0% | 17.2% | 0.91× |
| **8** | Median TTFT (ms) | 3,941.5 | 2,548.0 | 1.55× faster |
| | p99 TTFT (ms) | 16,961.1 | 9,548.3 | 1.78× faster |
| | Median ITL / TPOT (ms) | 144.80 | 80.63 | 1.80× faster |
| | Total (`in+out`) / Output (tok/s) | 2,970.0 / 45.7 | 5,188.0 / 79.8 | 1.75× |
| | MFU (%) | 51.8% | 45.2% | 0.87× |
| **32** | Median TTFT (ms) | 20,372.2 | 2,733.5 | 7.45× faster |
| | p99 TTFT (ms) | 74,404.3 | 40,392.6 | 1.84× faster |
| | Median ITL / TPOT (ms) | 460.99 | 325.93 | 1.41× faster |
| | Total (`in+out`) / Output (tok/s) | 3,319.5 / 51.1 | 5,947.0 / 91.5 | 1.79× |
| | MFU (%) | 57.9% | 51.9% | 0.90× |

### Decode-Heavy (`256` input $\times$ `1024` output)

| $C$ | Metric | `TP=1` | `TP=2` (`NV12`) | `TP=2` vs. `TP=1` |
| :---: | :--- | :---: | :---: | :---: |
| **1** | Median TTFT (ms) | 93.4 | 66.0 | 1.41× faster |
| | Median ITL / TPOT (ms) | 36.86 | 21.44 | 1.72× faster |
| | Output / Total (tok/s) | 27.1 / 33.9 | 46.5 / 58.2 | 1.72× |
| | MFU (%) | 0.6% | 0.5% | 0.86× |
| **8** | Median TTFT (ms) | 582.7 | 351.5 | 1.66× faster |
| | Median ITL / TPOT (ms) | 39.06 | 23.28 | 1.68× faster |
| | Output / Total (tok/s) | 202.1 / 252.7 | 339.0 / 423.8 | 1.68× |
| | MFU (%) | 4.4% | 3.7% | 0.84× |
| **32** | Median TTFT (ms) | 1,369.5 | 859.6 | 1.59× faster |
| | Median ITL / TPOT (ms) | 48.66 | 28.27 | 1.72× faster |
| | Output / Total (tok/s) | 639.8 / 799.7 | 1,099.8 / 1,374.8 | 1.72× |
| | MFU (%) | 13.9% | 12.0% | 0.86× |

---

## 2. Micro-Trace Kernel Breakdown (`TP=1`, `NVTX` + `CUPTI`)

| Workload | Total Step (ms) | GEMM (ms) | DeltaNet (ms) | FlashAttn (ms) | Norm/Elem (ms) | `TP=2` Speedup vs. `TP=1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prefill `M=512`** | 139.80 | 120.96 | 8.99 | 1.14 | 8.07 | 1.71× (`81.87 ms`) |
| **Prefill `M=2048`** | 503.19 | 435.05 | 32.27 | 9.06 | 24.14 | 1.79× (`281.76 ms`) |
| **Prefill `M=8192`** | 2,058.63 | 1,719.93 | 121.18 | 116.24 | 90.34 | 1.86× (`1,108.23 ms`) |
| **Decode `C=1`** | 36.26 | 33.57 | 0.61 | 0.47 | 1.39 | 1.73× (`20.96 ms`) |
| **Decode `C=8`** | 38.50 | 34.87 | 1.66 | 0.43 | 1.52 | 1.69× (`22.82 ms`) |
| **Decode `C=32`** | 46.55 | 37.76 | 6.23 | 0.84 | 1.72 | 1.73× (`26.89 ms`) |