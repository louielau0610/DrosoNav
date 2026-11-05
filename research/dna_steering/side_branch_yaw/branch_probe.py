"""Execute isolated side-branch yaw reachability probe across decoding and low-level variants."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .branch_plant import BranchGo2Plant, BranchResponsivePolicy
from ..go2.e1_reachability import reachability_worlds
from ..go2.e1_world import e1_rollout
from ..statistics import interval

PLANTS = {}

VARIANTS = (
    ("mainline_unidirectional", "Mainline unidirectional S/P", "Unchanged Go2Plant: l = -0.03*S + (0.03 - 0.03*S + 0.04*P)*c"),
    ("branch_b1_bistride", "Branch B1: Bidirectional S stride", "Same [0,1]^2 S/P space: l = -0.03*S + (0.03 - 0.05*S + 0.04*P)*c"),
    ("branch_b2_lateral", "Branch B2: Lateral foot coupling", "Goal-blind lateral foot offset from S/P left-right asymmetry"),
    ("branch_b3_duty58", "Branch B3: Duty factor 0.58", "Reduced stance duty (0.58 vs 0.70) to lower multi-leg skid drag"),
    ("branch_b4_bistride_lateral", "Branch B4: Bistride + Lateral", "Combined bidirectional S stride and lateral foot coupling"),
)


def _get_plant(variant):
    if variant not in PLANTS:
        PLANTS[variant] = BranchGo2Plant(variant=variant)
    return PLANTS[variant]


def _run_one(args):
    variant, case = args
    plant = _get_plant(variant)
    actor = BranchResponsivePolicy(variant=variant)
    metric, _ = e1_rollout(actor, case, plant=plant, collect=False)
    mode = "standstill" if (case["family"] == "turn_start" and case["initial_speed"] == 0.0) else (
        "moving" if case["family"] == "turn_start" else case["family"]
    )
    return dict(
        variant=variant,
        case_id=case["id"],
        base_id=case["base_id"],
        family=case["family"],
        turn_mode=mode,
        mirror=case["mirror"],
        initial_speed=case["initial_speed"],
        **metric,
    )


def run_branch_probe(out, workers=10):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = reachability_worlds(810101, 20)
    (out / "worlds.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")

    tasks = [(v[0], case) for v in VARIANTS for case in scenarios]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run_one, tasks))
    elapsed = time.perf_counter() - start

    df = pd.DataFrame(rows)
    df.to_csv(out / "episodes.csv", index=False)

    fields = [
        "task_cost",
        "response_cost",
        "directed_yaw_05",
        "directed_yaw_15",
        "response_delay",
        "early_heading_iae",
        "late_heading_iae",
        "speed_mae",
        "pivot_adjusted_speed_mae",
        "mechanical_work",
        "mean_S",
        "mean_P",
        "fall",
        "response_pass",
    ]
    order = [v[0] for v in VARIANTS]
    summary = df.groupby("variant")[fields].mean().reindex(order).reset_index()
    summary.to_csv(out / "summary.csv", index=False)

    turn_modes = df[df["family"] == "turn_start"].groupby(["turn_mode", "variant"])[fields].mean().reset_index()
    turn_modes.to_csv(out / "turn_start_standstill_vs_moving.csv", index=False)

    comparisons = []
    turn_df = df[df["family"] != "speed_switch"]
    for cand, _, _ in VARIANTS[1:]:
        for metric in ("directed_yaw_05", "directed_yaw_15", "response_delay", "speed_mae", "response_cost", "task_cost"):
            src = turn_df if "yaw" in metric or "delay" in metric else df
            piv = src.groupby(["variant", "base_id"])[metric].mean().unstack("base_id")
            delta = (piv.loc[cand] - piv.loc["mainline_unidirectional"]).to_numpy(float)[None, :]
            lo, hi = interval(delta, confidence=0.95)
            comparisons.append(
                dict(
                    reference="mainline_unidirectional",
                    candidate=cand,
                    metric=metric,
                    difference=float(delta.mean()),
                    low_95=float(lo),
                    high_95=float(hi),
                )
            )
    pd.DataFrame(comparisons).to_csv(out / "paired_comparisons.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    labels = [v[1] for v in VARIANTS]
    x = np.arange(len(order))

    stand = turn_modes[turn_modes["turn_mode"] == "standstill"].set_index("variant").reindex(order)
    move = turn_modes[turn_modes["turn_mode"] == "moving"].set_index("variant").reindex(order)

    axes[0].bar(x - 0.17, stand["directed_yaw_15"], width=0.34, label="Standstill turn 1.5s yaw (rad)")
    axes[0].bar(x + 0.17, move["directed_yaw_15"], width=0.34, label="Moving turn 1.5s yaw (rad)")
    axes[0].set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("Directed yaw at 1.5s (rad)")
    axes[0].set_title("Standstill vs Moving Turn Reachability")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)

    axes[1].bar(x - 0.17, stand["speed_mae"], width=0.34, label="Standstill turn speed MAE (m/s)")
    axes[1].bar(x + 0.17, summary["speed_mae"], width=0.34, label="All-family speed MAE (m/s)")
    axes[1].set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    axes[1].set_ylabel("Speed MAE (m/s)")
    axes[1].set_title("Pivot-Turn Speed Drift Decoupling")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)

    axes[2].plot(x, summary["response_cost"], "-s", label="E1 response_cost")
    axes[2].plot(x, summary["task_cost"], "-o", label="E0 task_cost")
    axes[2].set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    axes[2].set_ylabel("Cost")
    axes[2].set_title("Overall Cost Across Decoding Variants")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.2)

    fig.savefig(out / "side_branch_comparison.png", dpi=180)
    plt.close(fig)

    payload = dict(
        scope="Isolated side-branch decoding/low-level probe; not merged into mainline.",
        episodes=len(rows),
        base_worlds=20,
        paired_scenarios=len(scenarios),
        elapsed_wall_seconds=elapsed,
        variants=[dict(id=v[0], label=v[1], description=v[2]) for v in VARIANTS],
        summary=summary.to_dict("records"),
        standstill_vs_moving=turn_modes.to_dict("records"),
        paired_comparisons=comparisons,
    )
    (out / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Side-branch probe complete: {len(rows)} episodes in {elapsed:.1f}s", flush=True)
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run_branch_probe(a.output, a.workers)
