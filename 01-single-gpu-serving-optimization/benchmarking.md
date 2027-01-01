# Benchmarking & Profiling Log — `Qwen/Qwen3.5-9B` on `1× NVIDIA A100 80GB PCIe`

## Hardware & Software Context
- **Node / GPU:** `1× NVIDIA A100 80GB PCIe` (`81,920 MiB` HBM2e, `108` SMs, `1,410 MHz` max SM, `300 W` TDP; node topology has `NV12` NVLink between `GPU0↔GPU1` and `GPU2↔GPU3`)
- **Theoretical Peak & Ridge Point (BF16/FP16 dense):** `312 TFLOPS` | `1,935 GB/s` HBM2e → **`161.2 FLOP/byte`**
- **Theoretical Peak (INT8):** `624 TOPS`
- **Software:** Driver `610.57.04` (CUDA UMD `13.3`) | PyTorch `2.14.0+cu130` | `vllm==0.36.0` (V1 engine) | `TP=1` | `C=10` | `max_model_len=32768` | `gpu_memory_utilization=0.90`

---

## 1. Main Serving Experiments (`ISL=4096, OSL=512`, `100` prompts, `C=10`)

| # | Model / Precision | Backend | Batched Tokens | Speculative Config | Dataset | Duration (s) | Req/s | Out tok/s (Peak) | TTFT Mean / P50 / P95 / P99 (ms) | TPOT Mean / P50 / P95 / P99 (ms) | ITL Mean / P50 / P95 / P99 (ms) | E2EL Mean / P50 / P95 / P99 (ms) | Accept Len (Rate) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASH_ATTN` | `2048` (def) | None | `random` | `101.44` | `0.99` | `504.75` (`730.00`) | `998.19 / 971.33 / 1757.99 / 3010.21` | `17.87 / 17.98 / 18.81 / 18.91` | `17.87 / 13.83 / 13.96 / 163.17` | `10131.91 / 10121.53 / 10976.77 / 12238.66` | `1.00` |
| 2 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASH_ATTN` | `1024` | None | `random` | `102.19` | `0.98` | `501.03` (`730.00`) | `824.37 / 714.60 / 1811.15 / 3183.91` | `18.34 / 18.51 / 18.97 / 19.08` | `18.34 / 13.81 / 86.86 / 89.94` | `10196.29 / 10205.45 / 11274.28 / 12662.44` | `1.00` |
| 3 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASH_ATTN` | `4096` | None | `random` | `100.78` | `0.99` | `508.03` (`730.00`) | `1404.40 / 1520.40 / 1865.64 / 3031.40` | `16.96 / 16.77 / 18.44 / 18.54` | `16.96 / 13.82 / 13.93 / 268.49` | `10072.23 / 10082.39 / 10609.19 / 11810.71` | `1.00` |
| 4 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASH_ATTN` | `2048` | None (`-cc mode:3` → `0`, 10 warmups) | `random` | `101.28` | `0.99` | `505.52` (`730.00`) | `1032.95 / 978.65 / 1755.31 / 3009.67` | `17.78 / 17.86 / 18.77 / 18.85` | `17.78 / 13.81 / 13.94 / 162.59` | `10116.72 / 10118.45 / 10970.50 / 12235.39` | `1.00` |
| 5 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `2048` | None | `random` | `99.16` | `1.01` | `516.35` (`750.00`) | `1186.59 / 1157.90 / 1783.00 / 3032.31` | `17.06 / 17.07 / 18.32 / 18.38` | `17.06 / 13.42 / 13.61 / 160.49` | `9903.50 / 9907.10 / 10509.62 / 11763.27` | `1.00` |
| 6 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `2048` | None (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`) | `random` | `99.38` | `1.01` | `515.20` (`752.00`) | `1205.41 / 1176.16 / 1817.14 / 3081.91` | `17.07 / 17.07 / 18.34 / 18.41` | `17.07 / 13.35 / 13.59 / 163.03` | `9925.70 / 9932.43 / 10544.64 / 11815.25` | `1.00` |
| 7 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `2048` | `MTP k=3` | `random` | `115.42` | `0.87` | `443.62` (`830.01`) | `666.97 / 465.32 / 2116.88 / 3483.20` | `20.75 / 20.47 / 29.80 / 30.51` | `30.09 / 22.22 / 48.64 / 177.99` | `11270.46 / 11078.80 / 15692.48 / 16049.09` | `1.45` (`15.07%`) |
| 8 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `2048` | `MTP k=3` | `real_code_4k` | `66.44` | `1.51` | `770.57` (`1615.20`) | `818.58 / 733.75 / 2103.60 / 3471.26` | `11.18 / 11.35 / 13.05 / 14.14` | `39.76 / 22.25 / 174.29 / 177.23` | `6533.15 / 6527.82 / 7842.64 / 8595.02` | `3.57` (`85.51%`) |
| 9 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `2048` | `DFlash k=3` (`z-lab/Qwen3.5-9B-DFlash`) | `real_code_4k` | `64.95` | `1.54` | `788.25` (`1750.85`) | `789.22 / 555.66 / 1980.81 / 3355.33` | `10.97 / 11.20 / 13.26 / 14.74` | `38.49 / 21.05 / 170.74 / 175.77` | `6395.31 / 6406.54 / 8033.18 / 8702.22` | `3.52` (`83.93%`) |
| 10 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `2048` | `DFlash k=6` (`z-lab/Qwen3.5-9B-DFlash`) | `real_code_4k` | `57.43` | `1.74` | `891.57` (`2323.14`) | `747.57 / 562.06 / 1978.32 / 3343.69` | `9.60 / 9.62 / 13.27 / 15.19` | `49.21 / 23.62 / 172.45 / 176.85` | `5652.28 / 5574.22 / 7988.71 / 8577.53` | `5.15` (`69.19%`) |
| 11 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `1024` | `DFlash k=6` (`z-lab/Qwen3.5-9B-DFlash`) | `real_code_4k` | `58.69` | `1.70` | `872.40` (`2365.96`) | `904.38 / 616.16 / 2084.78 / 3622.71` | `9.54 / 9.42 / 12.98 / 14.44` | `49.23 / 23.69 / 100.19 / 101.85` | `5777.02 / 5730.76 / 7759.43 / 8436.57` | `5.19` (`69.78%`) |
| 12 | `Qwen/Qwen3.5-9B` (`BF16`) | `FLASHINFER` | `1024` | `DFlash k=6` + Prefix Cache ON | `real_code_4k` | `60.37` | `1.66` | `848.11` (`1432.50`) | `1000.98 / 692.04 / 2374.49 / 4257.83` | `9.66 / 9.57 / 13.09 / 14.83` | `49.58 / 67.21 / 75.11 / 76.20` | `5937.04 / 5833.95 / 8137.57 / 9434.41` | `5.16` (`69.33%`) |
| **13** | **`RedHatAI/Qwen3.5-9B-quantized.w8a8`** (`W8A8 INT8`) | **`FLASHINFER`** | **`1024`** | **`DFlash k=6`** (`z-lab/Qwen3.5-9B-DFlash`) | **`real_code_4k`** | **`47.39`** | **`2.11`** | **`1080.45` (`2474.70`)** | **`701.11 / 502.75 / 1615.59 / 2797.49`** | **`7.73 / 7.53 / 10.40 / 13.03`** | **`39.90 / 20.94 / 77.80 / 79.28`** | **`4649.96 / 4541.31 / 6111.90 / 7074.00`** | **`5.19` (`69.83%`)** |
| 14 | `Intel/Qwen3.5-9B-int4-AutoRound` (`W4A16 INT4`) | `FLASHINFER` | `1024` | `DFlash k=6` (`z-lab/Qwen3.5-9B-DFlash`) | `real_code_4k` | `65.27` | `1.53` | `784.38` (`2166.55`) | `1022.49 / 711.84 / 2398.25 / 4163.89` | `10.60 / 10.85 / 13.39 / 15.33` | `56.20 / 26.23 / 115.44 / 117.25` | `6438.91 / 6406.36 / 8923.32 / 9456.44` | `5.33` (`72.17%`) |
| 15 | `RedHatAI/Qwen3.5-9B-quantized.w8a8` (`vLLM + --async-scheduling`) | `FLASHINFER` | `1024` | `DFlash k=6` | `real_code_4k` | `104.01` | `0.96` | `492.24` (`803.51`) | `588.94 / 431.09 / 1627.55 / 2814.53` | `18.74 / 17.84 / 27.09 / 28.37` | `26.48 / 20.92 / 76.99 / 78.46` | `10164.77 / 9772.62 / 14275.38 / 15286.66` | `1.42` (`6.93%`) |
| 16 | `RedHatAI` (`W8A8`, SGLang `OVERLAP_PLAN_STREAM=1`, run 1) | `flashinfer` | `1024` | `DFLASH` (`block=7`, draft=`flashinfer`) | `real_code_4k` (`sglang`) | `45.83` | `2.18` | `1117.09` (`2715.00`) | `500.24 / 327.99 / 1316.75 / 2303.65` | `7.83 / 7.83 / 11.21 / 12.66` | `7.83 / 2.82 / 35.23 / 82.31` *(per-tok)* | `4499.65 / 4356.91 / 6240.02 / 6810.31` | `5.19` |
| 17 | `RedHatAI` (`W8A8`, SGLang `OVERLAP_PLAN_STREAM=1`, run 2) | `flashinfer` | `1024` | `DFLASH` (`block=7`, draft=`flashinfer`) | `real_code_4k` (`sglang`) | `46.85` | `2.13` | `1092.87` (`2705.00`) | `483.72 / 326.31 / 1364.46 / 2350.49` | `7.88 / 7.79 / 11.25 / 14.88` | `7.88 / 2.82 / 35.23 / 82.53` *(per-tok)* | `4512.17 / 4365.75 / 6175.52 / 7911.14` | `5.10` |
| **18** | **`RedHatAI` (`W8A8`, SGLang `OVERLAP_PLAN_STREAM=1`)** | **`flashinfer`** | **`2048`** | **`DFLASH` (`block=7`, draft=`flashinfer`)** | **`real_code_4k` (`sglang-oai`)** | **`43.24`** | **`2.31`** | **`1183.98`** (`497.00`*) | **`463.10 / 309.02 / 1286.46 / 2192.71`** | **`7.42 / 7.40 / 10.93 / 11.74`** | `7.43 / 2.83 / 32.10 / 76.34` *(per-tok)* | **`4257.21 / 4130.66 / 6098.80 / 6631.67`** | **`5.25`** |
| 19 | `RedHatAI` (`W8A8`, SGLang `OVERLAP_PLAN_STREAM=1`) | `flashinfer` | `2048` | `DFLASH` (`block=7`, draft=`triton`) | `real_code_4k` (`sglang`) | `43.60` | `2.29` | `1174.18` (`2478.00`) | `444.50 / 290.65 / 1232.62 / 2141.77` | `7.53 / 7.47 / 10.57 / 12.30` | `7.53 / 2.84 / 32.29 / 75.56` *(per-tok)* | `4292.00 / 4160.28 / 6180.80 / 6659.27` | `5.23` |

*(Note: A repeat of `FLASH_ATTN`, `batched=2048`, `random` recorded `101.55 s`, `504.17 tok/s`, `17.87` Mean TPOT, `163.47` P99 ITL. In SGLang runs 16–19, `sglang.benchmark.server_traffic` reports per-token ITL within bursts rather than vLLM's per-step burst ITL; `--backend sglang` uses native `/generate`, while `--backend sglang-oai` uses OpenAI `/v1/completions` and reports its per-second peak window counter differently (`497.00`*) while wall duration `43.24 s` and `1183.98 tok/s` are exact.)*

---

## 2. Speculative Sweep Sub-Series (`~4105 / 256`, `410,542` in / `25,600` out, `FLASHINFER`, `batched=2048`, `C=10`)

| # | Spec Config | Duration (s) | Req/s | Out tok/s (Peak) | TTFT Mean / P50 / P95 / P99 (ms) | TPOT Mean / P50 / P95 / P99 (ms) | ITL Mean / P50 / P95 / P99 (ms) | E2EL Mean / P50 / P95 / P99 (ms) | Accept Len (Rate) |
|---|---|---|---|---|---|---|---|---|---|
| S1 | None | `65.07` | `1.54` | `393.39` (`750.00`) | `1112.62 / 1123.21 / 1793.10 / 3052.93` | `21.11 / 21.09 / 23.35 / 23.45` | `21.11 / 13.42 / 114.73 / 164.62` | `6495.38 / 6492.25 / 7115.30 / 8381.38` | `1.00` |
| S2 | `MTP k=2` | `56.21` | `1.78` | `455.45` (`1162.66`) | `881.32 / 733.70 / 2085.76 / 3444.83` | `18.33 / 18.59 / 23.08 / 25.21` | `41.02 / 19.63 / 174.88 / 177.97` | `5556.48 / 5542.05 / 7056.90 / 7908.58` | `2.25` (`62.25%`) |
| S3 | `MTP k=3` | `55.91` | `1.79` | `457.92` (`1191.83`) | `866.22 / 740.38 / 2108.79 / 3479.91` | `18.33 / 18.55 / 24.21 / 25.84` | `46.81 / 22.10 / 176.76 / 179.37` | `5540.16 / 5433.63 / 7053.20 / 8509.77` | `2.56` (`52.12%`) |
| S4 | `DFlash k=15` | `63.71` | `1.57` | `401.82` (`851.64`) | `840.52 / 661.58 / 1977.12 / 3361.78` | `21.37 / 21.91 / 28.71 / 30.02` | `65.94 / 36.84 / 179.34 / 182.27` | `6290.73 / 6324.01 / 8346.09 / 9491.58` | `3.12` (`14.16%`) |
| **S5** | **`DFlash k=5`** | **`53.40`** | **`1.87`** | **`479.38` (`1217.51`)** | **`773.98 / 628.69 / 1959.01 / 3316.30`** | **`17.60 / 18.26 / 22.44 / 24.79`** | **`50.69 / 22.02 / 172.33 / 176.49`** | **`5262.66 / 5281.34 / 6945.75 / 7959.32`** | **`2.90` (`37.95%`)** |

---

## 3. Hardware & Kernel Profiling (`nsys` + `ncu`, `Qwen/Qwen3.5-9B` `BF16`)
- **System-wide `nsys` (`baseline_c10.sqlite`, `batched=2048`):** `18,080.9 ms` trace span | **`99.3%` GPU active** (`0.7%` idle, max gap `0.74 ms`) | GPU kernel time split: **GEMMs `82.2%`**, **`FLASH_ATTN` `6.6%`**, **`GDN_ATTN` `4.9%`**, `FusedAddRMSNorm` `2.0%`, `act_and_mul` `1.4%`.

| Kernel / Micro-Experiment | GPU % (`nsys`) | Grid (`blocks` on `108` SMs) | Duration | DRAM % | Compute (SM) % |
|---|---|---|---|---|---|
| `ampere_bf16_..._128x64` (`gate_up_proj` decode) | `29.1%` | `(192, 1, 1)` | `138.72 – 144.10 µs` | `78.88 – 80.92%` | `38.27 – 39.94%` |
| `ampere_bf16_..._64x64_5` (`qkv / in_proj_qkvz` decode) | `11.5%` | `(160, 1, 1)` | `68.03 µs` | `74.36%` | `33.71%` |
| `ampere_bf16_..._64x64_6` (`down_proj / o_proj` decode) | `17.7%` | `(64, 1, 1)` | `40.19 – 86.40 µs` | `65.10 – 71.46%` (avg `69.27%`) | `23.74 – 34.15%` |
| `ampere_bf16_..._256x128` (prefill GEMM) | `15.7%` | `(16, 64, 1)` | `3.87 ms` | `15.12%` | **`90.53%`** |
| `chunk_gated_delta_rule_fwd` (GDN prefill) | `0.5%` | `(4, 32, 1)` | `13.89 µs` | `27.77%` | `10.03%` |
| `FusedAddRMSNormKernel` (prefill) | `2.0%` | `(4096, 1, 1)` | `165.18 µs` | **`83.30%`** | `17.64%` |
| `act_and_mul_kernel` (prefill SiLU) | `1.4%` | `(8192, 1, 1)` | `571.73 µs` | `55.31%` | `76.92%` |
| Custom Triton Split-K v1 (`(10,12288,4096)`, `SPLIT_K=2`) | — | `(64, 2, 1)` | `174.78 µs` | `34.14%` | `21.96%` |
| Custom Triton Split-K v1 (`SPLIT_K=3`) | — | `(64, 3, 1)` | `125.89 µs` | `46.79%` | `29.47%` |
| Custom Triton Split-K v2 (`block_ptr`, `BN=32, SK=2`) | — | `(128, 2, 1)` | `90.62 µs` | `68.03%` | `15.37%` |
| Custom Triton Split-K v3 (`block_ptr + evict`, `BN=64, SK=4`) | — | `(64, 4, 1)` | **`86.78 µs`** | **`71.06%`** | `11.53%` |

---

## Key Conclusions
1. **Lossless `BF16` Winner (`real_code_4k`, `C=10`):**
   - **Throughput / TTFT:** `FLASHINFER + DFlash k=6 + batched=2048` → **`891.57 tok/s`** (`+76.4%` vs Day-0), **`9.60 ms` Mean TPOT**, **`562 ms` P50 TTFT**, `176.85 ms` P99 ITL.
   - **Tail ITL Balanced:** `FLASHINFER + DFlash k=6 + batched=1024` → **`872.40 tok/s`**, **`9.54 ms` Mean TPOT**, **`100.19 / 101.85 ms` P95/P99 ITL** (`-42%` tail ITL).
   - **Official `Qwen/` Weights Only:** `FLASHINFER + MTP k=3 + batched=2048` → **`770.57 tok/s`**, **`11.18 ms` Mean TPOT**.
2. **Overall Quantized Winner (`SGLang` vs `vLLM`, `W8A8 INT8` vs `W4A16` on A100):**
   - **#1 Overall (`SGLang`, `OVERLAP_PLAN_STREAM=1` + `RedHatAI` `W8A8 INT8` + `DFLASH block=7` + `chunk=2048` + `flashinfer`):** **`1,183.98 tok/s`** (**`2.34×` Day-0**, `10,655.78` total tok/s), **`7.42 ms` Mean TPOT**, **`309.02 ms` Median TTFT**, **`4.26 s` Mean E2EL**, `5.25` accept length — verified on OpenAI `/v1/completions` (`sglang-oai`). (`draft=triton` was nearly tied at `1,174.18 tok/s`, `290.65 ms` Median TTFT.)
   - **SGLang `chunk=1024` (`OVERLAP_PLAN_STREAM=1`):** `1,117.09 tok/s` (`4.50 s` E2EL, `327.99 ms` Median TTFT, `7.83 ms` Mean TPOT).
   - **Best vLLM (`RedHatAI` `W8A8 INT8` + `FLASHINFER` + `DFlash k=6` + `batched=1024`):** **`1,080.45 tok/s`** (**`2.14×` Day-0**), **`7.73 ms` Mean TPOT**, **`502.75 ms` P50 TTFT**, **`77.80 / 79.28 ms` P95/P99 ITL**, **`4.65 s` Mean E2EL**, `69.83%` acceptance.
   - `W4A16` (`Intel/Qwen3.5-9B-int4-AutoRound`) dropped to `784.38 tok/s` (`-10%` vs BF16) because INT4→BF16 dequantization penalized both `M=1024` prefill and `M=70` verification on A100.
3. **Engine & Compiler Findings:**
   - **vLLM `--async-scheduling` + `DFlash` (`v0.36.0`):** Broke `DFlash` draft conditioning (acceptance collapsed `69.83% → 6.93%`, `492.24 tok/s`).
   - **`torch.compile` (`--enable-torch-compile` in SGLang / `mode: 3` in vLLM):** Crashes in PyTorch 2.14 Inductor on Qwen3.5's `_causal_conv1d_update_kernel` (`TypeError: launcher() missing 1 required positional argument: '_grid_2'`), which explains why vLLM `0.36.0` forces `CompilationMode.NONE` on `Qwen3_5ForConditionalGeneration`.
