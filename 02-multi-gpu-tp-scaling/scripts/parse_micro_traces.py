#!/usr/bin/env python3
"""
CUPTI + NVTX Trace Parser for vLLM TP Scaling Study.
Correlates NVTX execute_context/execute_generation step ranges through
CUPTI_ACTIVITY_KIND_RUNTIME -> CUPTI_ACTIVITY_KIND_KERNEL (with --cuda-graph-trace=node)
so prefill (M=512,2048,8192) and steady-state pure decode (B=1,8,32) are cleanly isolated.
"""

import bisect
import json
import re
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
TRACES_DIR = RESULTS_DIR / "traces"
OUTPUT_MD = RESULTS_DIR / "MICRO_BENCHMARK_SUMMARY.md"
OUTPUT_JSON = RESULTS_DIR / "micro_trace_results.json"

SUITE_WORKLOADS = [
    ("prefill_m512", "execute_context_1(512)_generation_0(0)", None),
    ("prefill_m2048", "execute_context_1(2048)_generation_0(0)", None),
    ("prefill_m8192", "execute_context_1(8192)_generation_0(0)", None),
    ("decode_b1", "execute_context_0(0)_generation_1(1)", (5, 25)),
    ("decode_b8", "execute_context_0(0)_generation_8(8)", (5, 25)),
    ("decode_b32", "execute_context_0(0)_generation_32(32)", (5, 25)),
]


def classify_kernel(name: str) -> str:
    n = name.lower()
    if any(x in n for x in ["nccl", "allreduce", "allgather", "cross_device_reduce", "custom_all_reduce", "reduce_scatter"]):
        return "nccl"
    if any(x in n for x in ["causal_conv", "delta_rule", "merge_16x16", "chunk_fwd", "kkt", "recompute_w_u", "chunk_local", "fused_gdn", "l2norm_fwd"]):
        return "deltanet"
    if any(x in n for x in ["flash::", "flash_fwd", "splitkv", "attention", "reshape_and_cache"]):
        return "flash_attn"
    # Classify norms/activations before GEMM/CUTLASS so FlashInfer/Triton norm kernels are not counted as GEMMs.
    if any(x in n for x in ["norm", "rmsnorm", "layernorm", "silu", "act_and_mul"]):
        return "norm_elem"
    if any(x in n for x in ["gemm", "cutlass", "s16816", "splitkreduce"]):
        return "gemm"
    if any(x in n for x in ["elementwise", "triton_"]):
        return "norm_elem"
    return "other_compute"


def parse_suite_sqlite(db_path: Path, tp_tag: str) -> dict:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    str_map = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
    has_graph_table = cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'"
    ).fetchone() is not None

    kmap = {}
    for corr, gpid, dur, dev, dname, sname in cur.execute("""
        SELECT correlationId, (globalPid >> 24), (end - start)/1e6, deviceId, demangledName, shortName
        FROM CUPTI_ACTIVITY_KIND_KERNEL
    """):
        name = str_map.get(dname) or str_map.get(sname) or ""
        kmap.setdefault((gpid, corr), []).append((dur, dev, classify_kernel(name)))

    rt_by_tid = {}
    for tid, s, e, corr in cur.execute(
        "SELECT globalTid, start, end, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start"
    ):
        pid = tid >> 24
        if (pid, corr) in kmap:
            rt_by_tid.setdefault(tid, ([], []))[0].append(s)
            rt_by_tid[tid][1].append((s, e, pid, corr))

    out = {}
    for base_key, nvtx_text, sl in SUITE_WORKLOADS:
        evs = cur.execute(
            "SELECT start, end, globalTid FROM NVTX_EVENTS WHERE text = ? ORDER BY start",
            (nvtx_text,),
        ).fetchall()
        steps = []
        for s, e, tid in evs:
            if not steps or (s - steps[-1][0][0]) > 5_000_000:
                steps.append([(s, e, tid)])
            else:
                steps[-1].append((s, e, tid))
        if sl is not None and len(steps) >= sl[1]:
            steps = steps[sl[0]:sl[1]]
        elif sl is not None and len(steps) > 2:
            steps = steps[1:-1]

        n_steps = max(1, len(steps))
        cats = {"gemm": 0.0, "deltanet": 0.0, "flash_attn": 0.0, "norm_elem": 0.0, "nccl": 0.0, "other_compute": 0.0}
        devs = set()
        kcnt = 0
        nccl_cnt = 0
        wall_sum = 0.0

        for st in steps:
            wall_sum += max(e - s for s, e, _ in st) / 1e6
            for s, e, tid in st:
                if tid not in rt_by_tid:
                    continue
                starts, items = rt_by_tid[tid]
                idx = bisect.bisect_left(starts, s)
                while idx < len(starts) and starts[idx] <= e:
                    rs, re, pid, corr = items[idx]
                    if re <= e:
                        for dur, dev, cat in kmap[(pid, corr)]:
                            devs.add(dev)
                            cats[cat] += dur
                            kcnt += 1
                            if cat == "nccl":
                                nccl_cnt += 1
                    idx += 1

        ndev = max(1, len(devs))
        div = ndev * n_steps
        cats_avg = {k: v / div for k, v in cats.items()}
        t_comm = cats_avg["nccl"]
        t_comp = sum(v for k, v in cats_avg.items() if k != "nccl")
        t_tot = t_comm + t_comp
        barriers = nccl_cnt / div
        trace_name = f"{base_key}_{tp_tag}"
        out[trace_name] = {
            "trace_name": trace_name,
            "num_devices": ndev,
            "steps_averaged": n_steps,
            "step_wall_clock_ms": wall_sum / n_steps,
            "total_gpu_time_ms": t_tot,
            "t_comp_ms": t_comp,
            "t_comm_ms": t_comm,
            "comm_pct": (t_comm / t_tot * 100.0) if t_tot else 0.0,
            "comp_pct": (t_comp / t_tot * 100.0) if t_tot else 100.0,
            "barriers_per_step": barriers,
            "ms_per_barrier": (t_comm / barriers) if barriers > 0 else 0.0,
            "categories_ms": cats_avg,
            "is_graph": base_key.startswith("decode_") or has_graph_table,
            "graph_count": n_steps if base_key.startswith("decode_") else 0,
            "kernel_count": int(round(kcnt / div)),
        }

    conn.close()
    return out


def main() -> None:
    all_results = {"tp1": {}, "tp2": {}, "tp4": {}}
    for tp in ["tp1", "tp2", "tp4"]:
        suite_db = TRACES_DIR / f"suite_{tp}.sqlite"
        if suite_db.exists():
            print(f"Parsing {suite_db.name} via NVTX-Runtime-Kernel correlation...")
            all_results[tp] = parse_suite_sqlite(suite_db, tp)
        else:
            print(f"[!] Missing {suite_db}")

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[✓] Saved parsed JSON: {OUTPUT_JSON}")

    lines = [
        "# Micro-Trace Profiling Summary (GPU Kernel Compute vs. Communication Breakdown)",
        "",
        "Extracted via `NVTX_EVENTS` -> `CUPTI_ACTIVITY_KIND_RUNTIME` -> `CUPTI_ACTIVITY_KIND_KERNEL` (`--cuda-graph-trace=node`) on 4× NVIDIA A100-80GB PCIe (`TP=2` on NV12 NVLink GPUs `0,1`; `TP=4` across `SYS` PCIe/UPI). Decode rows average 20 steady-state pure-decode CUDA-graph steps.",
        "",
        "## 1. Prefill Workload Scaling ($T_{\\text{comp}}$ vs. $T_{\\text{comm}}$)",
        "",
        "| Workload | TP | Total Kernel Time (ms) | Compute $T_{\\text{comp}}$ (ms) | Comm $T_{\\text{comm}}$ (ms) | Comm (%) | GEMM (ms) | DeltaNet (ms) | FlashAttn (ms) | Norm/Elem (ms) | ms/Barrier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in [512, 2048, 8192]:
        for tp in ["tp1", "tp2", "tp4"]:
            d = all_results.get(tp, {}).get(f"prefill_m{m}_{tp}")
            if d:
                c = d["categories_ms"]
                lines.append(
                    f"| **Prefill M={m}** | {tp.upper()} | {d['total_gpu_time_ms']:8.2f} | "
                    f"{d['t_comp_ms']:8.2f} ({d['comp_pct']:4.1f}%) | "
                    f"{d['t_comm_ms']:7.2f} ({d['comm_pct']:4.1f}%) | "
                    f"**{d['comm_pct']:4.1f}%** | "
                    f"{c['gemm']:7.2f} | {c['deltanet']:6.2f} | {c['flash_attn']:6.2f} | {c['norm_elem']:6.2f} | {d['ms_per_barrier']:6.4f} |"
                )

    lines.extend([
        "",
        "## 2. Decode Workload Scaling ($T_{\\text{comp}}$ vs. $T_{\\text{comm}}$ — Pure Steady-State Step)",
        "",
        "| Workload | TP | Total Kernel Time (ms) | Compute $T_{\\text{comp}}$ (ms) | Comm $T_{\\text{comm}}$ (ms) | Comm (%) | GEMM (ms) | DeltaNet (ms) | FlashAttn (ms) | Norm/Elem (ms) | ms/Barrier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for b in [1, 8, 32]:
        for tp in ["tp1", "tp2", "tp4"]:
            d = all_results.get(tp, {}).get(f"decode_b{b}_{tp}")
            if d:
                c = d["categories_ms"]
                lines.append(
                    f"| **Decode B={b}** | {tp.upper()} | {d['total_gpu_time_ms']:8.2f} | "
                    f"{d['t_comp_ms']:8.2f} ({d['comp_pct']:4.1f}%) | "
                    f"{d['t_comm_ms']:7.2f} ({d['comm_pct']:4.1f}%) | "
                    f"**{d['comm_pct']:4.1f}%** | "
                    f"{c['gemm']:7.2f} | {c['deltanet']:6.2f} | {c['flash_attn']:6.2f} | {c['norm_elem']:6.2f} | {d['ms_per_barrier']:6.4f} |"
                )

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[✓] Saved Markdown Summary: {OUTPUT_MD}")


if __name__ == "__main__":
    main()