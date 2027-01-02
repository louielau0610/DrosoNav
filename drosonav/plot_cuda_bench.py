"""Generate publication figures (SVG + 300 DPI PNG) from verified DrosoNav CUDA benchmark outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drosonav.bench_cuda import verify_provenance_manifest


PALETTE = {
    "gray": "#6B7280",
    "amber": "#D97706",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "green": "#16A34A",
    "red": "#DC2626",
    "slate": "#1F2937",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def _save(fig: plt.Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    out_png = stem.with_suffix(".png")
    out_svg = stem.with_suffix(".svg")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    return [out_png, out_svg]


def plot_fig1_inference_ladder(p1: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 1: 5-Engine Real-Time Inference Latency Ladder (Log-Scale µs + P99/P99.9)."""
    _apply_style()
    blocks = sorted(p1["blocks"], key=lambda b: int(b["batch_size"]))
    modes = [
        ("V0_eager", "V0: Eager\n(ATen)", PALETTE["gray"]),
        ("V2_triton_default", "V2: Triton\n(default)", PALETTE["amber"]),
        ("V1_hand_cuda_graph", "V1: Hand\nCUDAGraph", PALETTE["blue"]),
        ("V3_triton_reduce_overhead", "V3: Triton\n(reduce-ovhd)", PALETTE["teal"]),
        ("V4_triton_hand_cuda_graph", "V4: Triton +\nStatic Graph", PALETTE["green"]),
    ]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left panel: Pipelined hardware latency across B={1, 8, 64} (log scale)
    bs_vals = [int(b["batch_size"]) for b in blocks]
    x = np.arange(len(bs_vals))
    w = 0.15
    for idx, (mkey, mlabel, color) in enumerate(modes):
        vals = [
            float(b["mode_summaries"][mkey]["pipelined_cuda_event"]["mean_us"])
            if mkey in b["mode_summaries"]
            else np.nan
            for b in blocks
        ]
        offset = (idx - (len(modes) - 1) / 2.0) * w
        bars = ax_l.bar(x + offset, vals, width=w, label=mlabel.replace("\n", " "), color=color, edgecolor="#1F2937", linewidth=0.5)
        for bar, v in zip(bars, vals, strict=True):
            if np.isfinite(v):
                txt = f"{v/1000:.1f}ms" if v >= 1000 else f"{v:.0f}µs"
                ax_l.text(bar.get_x() + bar.get_width() / 2, v * 1.13, txt, ha="center", va="bottom", fontsize=6.5, rotation=35, fontweight="bold")

    ax_l.set_yscale("log")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"B={b}" for b in bs_vals], fontsize=9.2)
    ax_l.set_ylabel("Per-Tick GPU Latency (µs, log scale)")
    ax_l.set_ylim(100, 1.4e6)
    kf = p1.get("kernel_fusion_b1", {})
    ratio_str = (
        f"ATen Ops → Triton Kernels: {kf.get('eager_aten_dispatch_calls')} → {kf.get('inductor_fused_triton_kernels')} "
        f"({kf.get('fusion_compression_ratio')}×)"
        if kf.get("inductor_fused_triton_kernels")
        else ""
    )
    ax_l.set_title(f"Pipelined Execution Latency Across Batch Sizes\n{ratio_str}")
    ax_l.legend(loc="upper center", ncol=2, fontsize=6.9, framealpha=0.92)

    # Right panel: Closed-loop synchronized B=1 P50, P95, P99, P99.9 (µs)
    b1 = blocks[0]
    m_present = [(k, lbl, c) for k, lbl, c in modes if k in b1["mode_summaries"]]
    y = np.arange(len(m_present))
    p50s = [float(b1["mode_summaries"][k]["closed_loop_per_step"]["median_us"]) for k, _, _ in m_present]
    p99s = [float(b1["mode_summaries"][k]["closed_loop_per_step"]["p99_us"]) for k, _, _ in m_present]
    p999s = [float(b1["mode_summaries"][k]["closed_loop_per_step"]["p99_9_us"]) for k, _, _ in m_present]
    colors = [c for _, _, c in m_present]
    ax_r.barh(y, p50s, height=0.48, color=colors, alpha=0.85, edgecolor="#1F2937", linewidth=0.5, label="Median (P50)")
    ax_r.scatter(p99s, y, color="#111827", marker="D", s=32, zorder=5, label="P99")
    ax_r.scatter(p999s, y, color=PALETTE["red"], marker="x", s=40, zorder=6, label="P99.9")
    for yi, p50, p99, p999 in zip(y, p50s, p99s, p999s, strict=True):
        ax_r.text(max(p50, p99, p999) * 1.22, yi, f"P50 {p50:.0f}µs | P99 {p99:.0f}µs", va="center", fontsize=7.2, fontweight="bold")
    ax_r.set_xscale("log")
    ax_r.set_yticks(y)
    ax_r.set_yticklabels([lbl.replace("\n", " ") for _, lbl, _ in m_present], fontsize=8.0)
    ax_r.invert_yaxis()
    ax_r.set_xlim(100, 8e6)
    ax_r.set_xlabel("Closed-Loop Synchronized Latency (µs, B=1, log scale)")
    ax_r.set_title("B=1 Real-Time Closed-Loop Tail Latency\n(Strict FP32, TF32=False, 912 Deployed Params)")
    ax_r.legend(loc="lower right", fontsize=7.6)

    fig.suptitle(
        "DrosoNav Experiment P1: Kernel Fusion vs. CUDA Graph Replay on Launch-Bound Control Inference",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return _save(fig, out_dir / "fig1_inference_latency_ladder")


def plot_fig2_ppo_breakdown(p2: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 2: Recurrent PPO Training Round Stage Decomposition & Amdahl's Law."""
    _apply_style()
    variants = p2["variants"]
    ordered = [
        ("T0_eager", "T0: Eager\n(n=1)"),
        ("T1_existing_window_graph", "T1: Existing\nWindow Graph"),
        ("T2_hardened_cuda_graph", "T2: Hardened\nCUDA Graph"),
        ("T3_hybrid_triton_rollout_hardened_graph", "T3: Triton Rollout\n+ Hardened Graph"),
    ]
    present = [(k, lbl) for k, lbl in ordered if k in variants]

    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left panel: Full comparison including T0 Eager (log scale total ms)
    x = np.arange(len(present))
    totals = [float(variants[k]["steady_state_summary"]["total_ms_mean"]) / 1000.0 for k, _ in present]
    t0_s = totals[0]
    bar_colors = [PALETTE["gray"], PALETTE["blue"], PALETTE["teal"], PALETTE["green"]][: len(present)]
    bars = ax_all.bar(x, totals, width=0.52, color=bar_colors, edgecolor="#1F2937", linewidth=0.6)
    for bar, s in zip(bars, totals, strict=True):
        sp = t0_s / s if s > 0 else 1.0
        ax_all.text(bar.get_x() + bar.get_width() / 2, s * 1.15, f"{s:.2f}s\n({sp:.1f}×)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_all.set_yscale("log")
    ax_all.set_ylim(1.0, max(totals) * 3.0)
    ax_all.set_xticks(x)
    ax_all.set_xticklabels([lbl for _, lbl in present], fontsize=8.2)
    ax_all.set_ylabel("Wall-Clock Time per PPO Round (s, log scale)")
    ax_all.set_title("Observed Round Time (T0: Round 1 n=1; T1–T3: r=2..5 mean)\nRatio vs. T0 Round 1 (not a steady-state T0 comparison)")

    # Right panel: Zoomed stacked breakdown of GPU-graphed variants (T1 vs T2 vs T3)
    graphed = [(k, lbl) for k, lbl in present if k != "T0_eager"]
    xg = np.arange(len(graphed))
    pack = np.array([float(variants[k]["steady_state_summary"]["pack_worlds_ms_mean"]) / 1000.0 for k, _ in graphed])
    coll = np.array([float(variants[k]["steady_state_summary"]["collect_gae_ms_mean"]) / 1000.0 for k, _ in graphed])
    opt = np.array([float(variants[k]["steady_state_summary"]["optimize_ms_mean"]) / 1000.0 for k, _ in graphed])

    ax_zoom.bar(xg, opt, width=0.48, label="PPO Optimize (64× 32-step BPTT)", color=PALETTE["blue"], edgecolor="#1F2937", linewidth=0.5)
    ax_zoom.bar(xg, coll, width=0.48, bottom=opt, label="Rollout Collect + GAE (16,384 steps)", color=PALETTE["green"], edgecolor="#1F2937", linewidth=0.5)
    ax_zoom.bar(xg, pack, width=0.48, bottom=opt + coll, label="CPU World Packing (Dijkstra + EDT)", color=PALETTE["amber"], edgecolor="#1F2937", linewidth=0.5)
    tot_g = pack + coll + opt
    t1_tot = tot_g[0]
    for i, tval in enumerate(tot_g):
        sp = t1_tot / tval if tval > 0 else 1.0
        ax_zoom.text(
            i,
            tval + max(tot_g) * 0.025,
            f"{tval:.2f}s ({sp:.2f}×)\ncollect={coll[i]*1000:.0f}ms",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax_zoom.set_xticks(xg)
    ax_zoom.set_xticklabels([lbl for _, lbl in graphed], fontsize=8.4)
    ax_zoom.set_ylim(0, max(tot_g) * 1.44)
    ax_zoom.set_ylabel("Steady-State Round Time (s, linear scale)")
    ax_zoom.set_title("Stage Decomposition (T1 → T2 → T3, 4 Steady Rounds)\nHoisted Graph + In-Graph Adam + Triton Rollout + CPU Prefetch")
    ax_zoom.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    fig.suptitle(
        "DrosoNav Experiment P2: Recurrent PPO Training Optimization & Stage Breakdown",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return _save(fig, out_dir / "fig2_ppo_training_breakdown")


def plot_fig3_parity_and_trajectories(p1: dict[str, Any], p2: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 3: Multi-Round PPO Trajectory Parity (T1 vs T2 vs T3) & 50-Step Control Parity."""
    _apply_style()
    fig, (ax_loss, ax_par) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Left panel: Per-round PPO loss & grad norm parity across rounds 1..5
    variants = p2["variants"]
    style_map = {
        "T1_existing_window_graph": ("T1: Existing Window Graph", PALETTE["blue"], "o", "-"),
        "T2_hardened_cuda_graph": ("T2: Hardened CUDA Graph", PALETTE["teal"], "s", "--"),
        "T3_hybrid_triton_rollout_hardened_graph": ("T3: Triton Rollout + Hardened Graph", PALETTE["green"], "^", ":"),
    }
    for k, (lbl, col, mk, ls) in style_map.items():
        if k not in variants:
            continue
        rds = variants[k]["rounds"]
        xs = [int(r["round"]) for r in rds]
        ys = [float(r["metrics"]["value_loss"]) for r in rds]
        ax_loss.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=6)
    ax_loss.set_xlabel("Curriculum Training Round")
    ax_loss.set_ylabel("PPO Value Loss (Smooth L1)")
    ax_loss.set_title("5-Round Training Trajectory Equivalence\n(Identical Seed, Curriculum, & Cosine LR Annealing)")
    ax_loss.legend(loc="best", fontsize=7.8)

    # Right panel: Summary parity bars (log scale max abs diff across inference & training)
    labels: list[str] = []
    diffs: list[float] = []
    bar_cols: list[str] = []

    b1_ms = p1["blocks"][0]["mode_summaries"]
    for mkey, lbl in [
        ("V1_hand_cuda_graph", "P1 V1\n(50-step)"),
        ("V3_triton_reduce_overhead", "P1 V3\n(50-step)"),
        ("V4_triton_hand_cuda_graph", "P1 V4\n(50-step)"),
    ]:
        if mkey in b1_ms:
            dval = max(float(b1_ms[mkey]["parity_50step"]["max_abs_command_diff"]), 1e-10)
            labels.append(lbl)
            diffs.append(dval)
            bar_cols.append(PALETTE["green"])

    par = p2.get("parity", {})
    for pkey, lbl in [
        ("round1_T2_hardened_cuda_graph_vs_T1", "P2 R1\nT2 vs T1"),
        ("round5_T2_hardened_cuda_graph_vs_T1", "P2 R5\nT2 vs T1"),
        ("round5_T3_hybrid_triton_rollout_hardened_graph_vs_T1", "P2 R5\nT3 vs T1"),
    ]:
        if pkey in par:
            dval = max(float(par[pkey]["max_abs_param_diff"]), 1e-10)
            labels.append(lbl)
            diffs.append(dval)
            bar_cols.append(PALETTE["blue"])

    xp = np.arange(len(labels))
    ax_par.bar(xp, diffs, width=0.52, color=bar_cols, edgecolor="#1F2937", linewidth=0.5)
    for i, dv in enumerate(diffs):
        txt = "0 (exact)" if dv <= 1e-10 else f"{dv:.1e}"
        ax_par.text(i, dv * 1.5, txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax_par.set_yscale("log")
    ax_par.set_ylim(1e-11, max(diffs + [1e-4]) * 20)
    ax_par.axhline(1e-4, color=PALETTE["red"], linestyle="--", linewidth=0.9, label="1e-4 FP32 parity tolerance")
    ax_par.set_xticks(xp)
    ax_par.set_xticklabels(labels, fontsize=7.2)
    ax_par.set_ylabel("Max Absolute Numerical Difference (log scale)")
    ax_par.set_title("End-to-End Numerical & Weight Parity Verification")
    ax_par.legend(loc="upper left", fontsize=7.6)

    fig.suptitle(
        "DrosoNav Numerical Parity: 50-Step Recurrent Rollout & 5-Round PPO Weight Equivalence",
        fontsize=11.4,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return _save(fig, out_dir / "fig3_parity_and_trajectories")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/cuda_graphs_benchmark"))
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    ok, errs, info = verify_provenance_manifest(args.input)
    if not ok:
        raise SystemExit(f"Refusing to plot unverified artifacts: {errs}")
    p1 = json.loads((args.input / "p1_inference_tail_latency.json").read_text(encoding="utf-8"))
    p2 = json.loads((args.input / "p2_ppo_training_decomposition.json").read_text(encoding="utf-8"))
    fig_dir = args.figures_dir or (args.input / "figures")
    generated: list[Path] = []
    generated.extend(plot_fig1_inference_ladder(p1, fig_dir))
    generated.extend(plot_fig2_ppo_breakdown(p2, fig_dir))
    generated.extend(plot_fig3_parity_and_trajectories(p1, p2, fig_dir))
    print(f"Generated {len(generated)} figure files in {fig_dir} (verified {info['verified']}/{info['total']} inputs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
