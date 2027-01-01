#!/usr/bin/env python3
"""Micro Scaling Decomposition Plot (T_comp vs T_comm) for Qwen3.5-27B on A100."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_JSON = RESULTS_DIR / "micro_trace_results.json"
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def main() -> None:
    with open(OUTPUT_JSON, encoding="utf-8") as f:
        all_results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    colors_comp = ["#1f77b4", "#2ca02c", "#d95f02"]
    colors_comm = ["#aec7e8", "#98df8a", "#ffbb78"]
    width = 0.25

    # Panel 1: Prefill
    ax1 = axes[0]
    workloads_p = ["M=512", "M=2048", "M=8192"]
    x = np.arange(len(workloads_p))
    for i, tp in enumerate(["tp1", "tp2", "tp4"]):
        t_comp = [all_results[tp][f"prefill_m{m}_{tp}"]["t_comp_ms"] for m in [512, 2048, 8192]]
        t_comm = [all_results[tp][f"prefill_m{m}_{tp}"]["t_comm_ms"] for m in [512, 2048, 8192]]
        pos = x + (i - 1) * width
        ax1.bar(pos, t_comp, width, label=f"{tp.upper()} Compute ($T_{{comp}}$)", color=colors_comp[i], alpha=0.9)
        ax1.bar(pos, t_comm, width, bottom=t_comp, label=f"{tp.upper()} Comm ($T_{{comm}}$)", color=colors_comm[i], hatch="//", edgecolor="black", linewidth=0.5)

    tp1_m8k = all_results["tp1"]["prefill_m8192_tp1"]["total_gpu_time_ms"]
    tp2_m8k = all_results["tp2"]["prefill_m8192_tp2"]
    tp4_m8k = all_results["tp4"]["prefill_m8192_tp4"]
    ax1.annotate(
        f"TP=2 NV12 Sweet Spot\n{tp2_m8k['comp_pct']:.1f}% Compute ({tp1_m8k/tp2_m8k['total_gpu_time_ms']:.2f}× vs TP=1)",
        xy=(2.0, tp2_m8k["total_gpu_time_ms"] + 25),
        xytext=(1.15, tp2_m8k["total_gpu_time_ms"] + 460),
        arrowprops=dict(facecolor="#2ca02c", edgecolor="#2ca02c", arrowstyle="->", lw=2.0),
        fontsize=9.5, fontweight="bold", color="#1b7837",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e5f5e0", edgecolor="#2ca02c", alpha=0.9),
    )
    ax1.annotate(
        f"{tp4_m8k['comm_pct']:.1f}% Comm Wall\n({tp4_m8k['t_comm_ms']:.1f} ms over SYS PCIe+UPI)",
        xy=(2.25, tp4_m8k["total_gpu_time_ms"] + 25),
        xytext=(1.45, tp4_m8k["total_gpu_time_ms"] + 820),
        arrowprops=dict(facecolor="#d95f02", edgecolor="#d95f02", arrowstyle="->", lw=2.0),
        fontsize=9.5, fontweight="bold", color="#a63603",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#feedde", edgecolor="#d95f02", alpha=0.9),
    )
    ax1.set_title("Prefill Micro Scaling: Compute ($T_{comp}$) vs Comm ($T_{comm}$)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Prefill Prompt Length (Tokens)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("GPU Kernel Time per Step (ms)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(workloads_p, fontsize=11)
    ax1.set_ylim(0, 2500)
    ax1.legend(fontsize=8.5, loc="upper left", ncol=2)

    # Panel 2: Decode (pure steady-state step)
    ax2 = axes[1]
    workloads_d = ["B=1", "B=8", "B=32"]
    x2 = np.arange(len(workloads_d))
    for i, tp in enumerate(["tp1", "tp2", "tp4"]):
        t_comp = [all_results[tp][f"decode_b{b}_{tp}"]["t_comp_ms"] for b in [1, 8, 32]]
        t_comm = [all_results[tp][f"decode_b{b}_{tp}"]["t_comm_ms"] for b in [1, 8, 32]]
        pos = x2 + (i - 1) * width
        ax2.bar(pos, t_comp, width, label=f"{tp.upper()} Compute ($T_{{comp}}$)", color=colors_comp[i], alpha=0.9)
        ax2.bar(pos, t_comm, width, bottom=t_comp, label=f"{tp.upper()} Comm ($T_{{comm}}$)", color=colors_comm[i], hatch="//", edgecolor="black", linewidth=0.5)

    tp2_b32 = all_results["tp2"]["decode_b32_tp2"]
    tp4_b32 = all_results["tp4"]["decode_b32_tp4"]
    ax2.annotate(
        f"TP=2 NV12: {tp2_b32['total_gpu_time_ms']:.2f} ms\n({tp2_b32['comm_pct']:.1f}% P2P Comm, 2× GPU efficiency)",
        xy=(2.0, tp2_b32["total_gpu_time_ms"] + 0.8),
        xytext=(1.05, 42.0),
        arrowprops=dict(facecolor="#2ca02c", edgecolor="#2ca02c", arrowstyle="->", lw=2.0),
        fontsize=9.5, fontweight="bold", color="#1b7837",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e5f5e0", edgecolor="#2ca02c", alpha=0.9),
    )
    ax2.annotate(
        f"TP=4 SYS: {tp4_b32['comm_pct']:.1f}% Comm Wall\n({tp4_b32['t_comm_ms']:.2f} ms, only {tp2_b32['total_gpu_time_ms']/tp4_b32['total_gpu_time_ms']:.2f}× vs TP=2)",
        xy=(2.25, tp4_b32["total_gpu_time_ms"] + 0.8),
        xytext=(1.15, 52.0),
        arrowprops=dict(facecolor="#d95f02", edgecolor="#d95f02", arrowstyle="->", lw=2.0),
        fontsize=9.5, fontweight="bold", color="#a63603",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#feedde", edgecolor="#d95f02", alpha=0.9),
    )
    ax2.set_title("Decode Micro Scaling (Pure Step): Compute ($T_{comp}$) vs Comm ($T_{comm}$)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Decode Batch Size", fontsize=11, fontweight="bold")
    ax2.set_ylabel("GPU Kernel Time per Step (ms)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(workloads_d, fontsize=11)
    ax2.set_ylim(0, 62)
    ax2.legend(fontsize=8.5, loc="upper left", ncol=2)

    plt.tight_layout()
    plot_file = PLOTS_DIR / "micro_scaling_decomposition.png"
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"[✓] Generated Micro Scaling Plot: {plot_file}")


if __name__ == "__main__":
    main()