"""Stage 0: Mainline S/P yaw reachability and privileged shooting verification on new worlds."""
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .control import Go2Plant, ReferencePolicy
from .e0_world import TrainingReference
from .e1_world import (
    E0_TUNED_GAINS,
    ResponsiveReferencePolicy,
    PhaseModulatedReferencePolicy,
    PrivilegedShootingTeacher,
    e1_worlds,
    e1_rollout,
)
from ..statistics import interval

PLANT = None

CONTROLLERS = (
    ("reference_original", "E0 original reference", False),
    ("reference_tuned_e0", "E0 cost-tuned reference", False),
    ("responsive_static_sp", "Same-domain responsive S/P", False),
    ("responsive_phase_sp", "Same-domain phase-modulated S/P", False),
    ("privileged_shooting_sp", "Privileged short-horizon shooting (S/P)", True),
)


def _cached_plant():
    global PLANT
    if PLANT is None:
        PLANT = Go2Plant()
    return PLANT


def _make_controller(name):
    if name == "reference_original":
        return ReferencePolicy()
    if name == "reference_tuned_e0":
        return TrainingReference(E0_TUNED_GAINS)
    if name == "responsive_static_sp":
        return ResponsiveReferencePolicy()
    if name == "responsive_phase_sp":
        return PhaseModulatedReferencePolicy()
    if name == "privileged_shooting_sp":
        return PrivilegedShootingTeacher()
    raise ValueError(name)


def reachability_worlds(seed=810101, base_count=20):
    bases = e1_worlds(seed, base_count, training=False)
    scenarios = []
    for base in bases:
        for mirror in (0, 1):
            case = copy.deepcopy(base)
            case["id"] = f'{base["id"]}_m{mirror}'
            case["mirror"] = mirror
            case["phase0"] = (base["phase0"] + 0.5 * mirror) % 1.0
            if mirror:
                for ev in case["events"]:
                    if "heading" in ev:
                        ev["heading"] *= -1
            scenarios.append(case)
    return scenarios


def _eval_task(args):
    controller_name, privileged, case = args
    actor = _make_controller(controller_name)
    metric, _ = e1_rollout(actor, case, plant=_cached_plant(), collect=False)
    mode = "standstill" if (case["family"] == "turn_start" and case["initial_speed"] == 0.0) else (
        "moving" if case["family"] == "turn_start" else case["family"]
    )
    return dict(
        controller=controller_name,
        privileged=privileged,
        case_id=case["id"],
        base_id=case["base_id"],
        family=case["family"],
        turn_mode=mode,
        mirror=case["mirror"],
        initial_speed=case["initial_speed"],
        **metric,
    )


def verify_stance_endpoint_theorem():
    """Verify the analytical bound: full-stance displacement <= 0 for all S, P in [0, 1]."""
    grid = np.linspace(0.0, 1.0, 101)
    s_td, p_td, s_lo, p_lo = np.meshgrid(grid, grid, grid, grid, indexing="ij")
    l_td = -0.03 * s_td + (0.03 - 0.03 * s_td + 0.04 * p_td) * (+1.0)
    l_lo = -0.03 * s_lo + (0.03 - 0.03 * s_lo + 0.04 * p_lo) * (-1.0)
    delta_l = l_lo - l_td
    max_delta = float(np.max(delta_l))
    min_delta = float(np.min(delta_l))
    return dict(
        max_full_stance_displacement_unscaled=max_delta,
        max_full_stance_displacement_meters=1.5 * max_delta,
        min_full_stance_displacement_meters=1.5 * min_delta,
        can_reverse_full_stance_stride=bool(max_delta > 1e-12),
        formula="delta_l = -0.06*(1 - S_TD) - 0.04*(P_TD + P_LO) <= 0",
    )


def run_reachability(out, workers=10):
    out = Path(out)
    dest = out / "reachability"
    dest.mkdir(parents=True, exist_ok=True)
    scenarios = reachability_worlds(810101, 20)
    (dest / "worlds.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")

    tasks = []
    for name, _, privileged in CONTROLLERS:
        for case in scenarios:
            tasks.append((name, privileged, case))

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_eval_task, tasks))
    elapsed = time.perf_counter() - start

    df = pd.DataFrame(rows)
    df.to_csv(dest / "episodes.csv", index=False)

    fields = [
        "task_cost",
        "response_cost",
        "directed_yaw_05",
        "directed_yaw_15",
        "response_delay",
        "response_censored",
        "early_heading_iae",
        "late_heading_iae",
        "event_relative_heading_iae",
        "speed_mae",
        "pivot_adjusted_speed_mae",
        "mean_S",
        "mean_P",
        "fall",
        "joint_pass",
        "response_pass",
    ]
    order = [c[0] for c in CONTROLLERS]
    summary = df.groupby("controller")[fields].mean().reindex(order).reset_index()
    summary["privileged"] = [c[2] for c in CONTROLLERS]
    summary.to_csv(dest / "summary.csv", index=False)

    by_family = df.groupby(["family", "controller"])[fields].mean().reset_index()
    by_family.to_csv(dest / "by_family.csv", index=False)

    turn_modes = df[df["family"] == "turn_start"].groupby(["turn_mode", "controller"])[fields].mean().reset_index()
    turn_modes.to_csv(dest / "turn_start_standstill_vs_moving.csv", index=False)

    # Paired bootstrap intervals across base_id (20 independent base worlds)
    comparisons = []
    turn_df = df[df["family"] != "speed_switch"]
    for cand in ("reference_tuned_e0", "responsive_static_sp", "responsive_phase_sp", "privileged_shooting_sp"):
        for metric in ("directed_yaw_05", "directed_yaw_15", "response_delay", "response_cost", "task_cost"):
            src = turn_df if "yaw" in metric or "delay" in metric else df
            piv = src.groupby(["controller", "base_id"])[metric].mean().unstack("base_id")
            delta = (piv.loc[cand] - piv.loc["reference_original"]).to_numpy(float)[None, :]
            lo, hi = interval(delta, confidence=0.95)
            comparisons.append(
                dict(
                    reference="reference_original",
                    candidate=cand,
                    metric=metric,
                    difference=float(delta.mean()),
                    low_95=float(lo),
                    high_95=float(hi),
                )
            )
    pd.DataFrame(comparisons).to_csv(dest / "paired_comparisons.csv", index=False)

    theorem = verify_stance_endpoint_theorem()
    # Gate decision before neural training: is >= 0.35 rad in 1.5s reachable in unchanged S/P domain?
    resp_row = summary.set_index("controller").loc["responsive_static_sp"]
    shoot_row = summary.set_index("controller").loc["privileged_shooting_sp"]
    reachable = bool(resp_row["directed_yaw_15"] >= 0.35 and resp_row["fall"] == 0.0)

    payload = dict(
        episodes=len(rows),
        base_worlds=20,
        paired_scenarios=len(scenarios),
        elapsed_wall_seconds=elapsed,
        stance_endpoint_theorem=theorem,
        reachable_in_unchanged_sp_domain=reachable,
        responsive_static_yaw05=float(resp_row["directed_yaw_05"]),
        responsive_static_yaw15=float(resp_row["directed_yaw_15"]),
        responsive_static_delay=float(resp_row["response_delay"]),
        privileged_shooting_yaw05=float(shoot_row["directed_yaw_05"]),
        privileged_shooting_yaw15=float(shoot_row["directed_yaw_15"]),
        privileged_shooting_delay=float(shoot_row["response_delay"]),
        e0_original_yaw05=float(summary.set_index("controller").loc["reference_original", "directed_yaw_05"]),
        e0_original_yaw15=float(summary.set_index("controller").loc["reference_original", "directed_yaw_15"]),
        e0_tuned_yaw15=float(summary.set_index("controller").loc["reference_tuned_e0", "directed_yaw_15"]),
        comparisons=comparisons,
    )
    (dest / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot reachability comparison
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    labels = [c[1] for c in CONTROLLERS]
    x = np.arange(len(order))
    axes[0].bar(x - 0.17, summary["directed_yaw_05"], width=0.34, label="0.5s directed yaw (rad)")
    axes[0].bar(x + 0.17, summary["directed_yaw_15"], width=0.34, label="1.5s directed yaw (rad)")
    axes[0].set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("Directed yaw displacement (rad)")
    axes[0].set_title("Mainline S/P Yaw Reachability")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)

    axes[1].bar(x, summary["response_delay"], color="#d95f02", width=0.5)
    axes[1].set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    axes[1].set_ylabel("Response delay (s)")
    axes[1].set_title("Onset Delay (10% target threshold)")
    axes[1].grid(alpha=0.2)

    axes[2].plot(x, summary["task_cost"], "-o", label="E0 task_cost (penalizes fast turns)")
    axes[2].plot(x, summary["response_cost"], "-s", label="E1 response_cost (aligned)")
    axes[2].set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    axes[2].set_ylabel("Cost")
    axes[2].set_title("Objective Divergence: E0 vs E1 Cost")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.2)

    fig.savefig(dest / "reachability_comparison.png", dpi=180)
    plt.close(fig)
    print(f"E1 Stage 0 reachability complete: {len(rows)} episodes in {elapsed:.1f}s", flush=True)
    return payload
