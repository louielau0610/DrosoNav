"""E1 entry point: reachability verification, causal target repair, matched training and confirmation."""
import argparse
import json
import os
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .control import Go2Plant, ReferencePolicy
from .e0_world import NumpyPolicy
from .e1_world import (
    ResponsiveReferencePolicy,
    e1_worlds,
    e1_rollout,
)
from .e1_reachability import run_reachability, verify_stance_endpoint_theorem
from .e1_train import (
    E1_METHODS,
    save,
    model_for,
    collect_reference_corpora,
    supervised_e1,
    search_e1,
    confirm_e1,
)
from .e0_models import reset_model, weights_numpy

HERE = Path(__file__).parent
E1_SEEDS = [2301, 2302, 2303, 2304, 2305]

LABELS = {
    "functional_e0_control": "Functional (E0 teacher + E0 cost)",
    "functional_teacher_only": "Functional (New teacher + E0 cost)",
    "functional_repaired": "Functional repaired (New teacher + E1 cost)",
    "generic_repaired": "Generic recurrent (New teacher + E1 cost)",
    "functional_ff": "Functional FF (New teacher + E1 cost)",
    "generic_gru": "Generic GRU 170p (New teacher + E1 cost)",
}

METRICS = [
    "response_cost",
    "task_cost",
    "directed_yaw_05",
    "directed_yaw_15",
    "response_delay",
    "response_censored",
    "early_heading_iae",
    "late_heading_iae",
    "event_relative_heading_iae",
    "early_speed_iae",
    "late_speed_iae",
    "heading_mae",
    "speed_mae",
    "pivot_adjusted_speed_mae",
    "progress_deficit_05",
    "progress_deficit_15",
    "prestop_deficit",
    "poststop_hold_cost",
    "mechanical_work",
    "activity_change",
    "mean_S",
    "mean_P",
    "fall",
    "joint_pass",
    "response_pass",
]


def source_archive(out, name="source_e1.zip"):
    with zipfile.ZipFile(Path(out) / name, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HERE.glob("e1_*.py")):
            z.write(p, p.name)
        for p in sorted(HERE.glob("e0_*.py")):
            z.write(p, p.name)
        for p in (HERE / "control.py", HERE.parent / "policy.py"):
            z.write(p, p.name)


def initialize(out, updates=600, rounds=24):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        date="2026-11-03",
        scope="E1 mainline: verify S/P yaw reachability, repair response objective and teacher, keep architecture and control.py unchanged.",
        methods=list(E1_METHODS),
        seeds=E1_SEEDS,
        supervised_updates=updates,
        es_rounds=rounds,
        es_directions=4,
        es_worlds_per_candidate=2,
        train_world_seed=842101,
        train_world_count=20,
        dev_world_seed=842201,
        dev_world_count=10,
        reachability_world_seed=810101,
        confirmation_world_seed=843301,
        primary_comparisons=[
            ["functional_e0_control", "functional_repaired"],
            ["functional_teacher_only", "functional_repaired"],
            ["generic_repaired", "functional_repaired"],
        ],
        primary_confidence=0.9833333333333333,
        no_P_reward=True,
        no_new_observations=True,
        no_TER=True,
        confirmation_generated=False,
    )
    save(out / "protocol.json", protocol)
    formal = out / "formal"
    formal.mkdir()
    save(formal / "train_worlds.json", e1_worlds(842101, 20, training=True))
    save(formal / "dev_worlds.json", e1_worlds(842201, 10, training=False))
    source_archive(out)
    print(f"Initialized E1 directory {out} with disjoint world seeds; confirmation worlds not generated.", flush=True)


def preflight(out):
    import torch
    out = Path(out)
    torch.set_num_threads(1)
    rng = np.random.default_rng(840011)
    max_diff = 0.0
    param_counts = {}
    for method in E1_METHODS:
        model = model_for(method, [2301])
        reset_model(model, 1, "cpu")
        actor = NumpyPolicy(E1_METHODS[method][0], weights_numpy(model.single_weights(0)))
        param_counts[method] = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            for _ in range(20):
                obs = (
                    rng.normal(size=(1, 7)).astype(np.float32),
                    rng.normal(size=(1, 4, 5)).astype(np.float32),
                )
                model(tuple(torch.tensor(x) for x in obs))
                actual = actor(obs)
                max_diff = max(max_diff, float(np.max(np.abs(actual - model.activity.numpy()[0]))))
    assert max_diff < 3e-7

    theorem = verify_stance_endpoint_theorem()
    assert not theorem["can_reverse_full_stance_stride"]

    c = e1_worlds(840099, 2, training=False)[1]
    p1 = Go2Plant()
    p2 = Go2Plant()
    m_old, _ = e1_rollout(ReferencePolicy(), c, plant=p1, collect=False)
    m_resp, _ = e1_rollout(ResponsiveReferencePolicy(), c, plant=p2, collect=False)
    assert m_resp["directed_yaw_15"] > m_old["directed_yaw_15"] * 2.0
    assert m_resp["response_cost"] < m_old["response_cost"]

    payload = dict(
        numpy_torch_max_activity_difference=max_diff,
        parameter_counts=param_counts,
        stance_endpoint_theorem=theorem,
        responsive_teacher_yaw15_check=dict(
            old_yaw15=m_old["directed_yaw_15"],
            responsive_yaw15=m_resp["directed_yaw_15"],
            old_response_cost=m_old["response_cost"],
            responsive_response_cost=m_resp["response_cost"],
        ),
    )
    save(out / "preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def train_and_confirm(out, workers=10, device="cuda"):
    out = Path(out)
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    formal = out / "formal"
    seeds = protocol["seeds"]
    updates = protocol["supervised_updates"]
    rounds = protocol["es_rounds"]
    methods = protocol["methods"]

    start = time.perf_counter()
    collect_reference_corpora(formal, workers)
    supervised_e1(formal, seeds, updates, workers, device=device)
    search_e1(formal, methods, seeds, rounds, updates, workers)
    save(
        out / "formal_training_complete.json",
        dict(
            methods=methods,
            seeds=seeds,
            updates=updates,
            rounds=rounds,
            elapsed_wall_seconds=time.perf_counter() - start,
            confirmation_not_generated=True,
        ),
    )
    source_archive(out, "frozen_source_e1.zip")
    budgets = sorted(set([0, rounds // 2, rounds]))
    confirm_e1(formal, methods, seeds, budgets, workers)


def paired_interval(frame, a, b, metric, confidence, higher_is_better=False, seed=844901):
    cluster = frame.groupby(["method", "seed", "base_id"])[metric].mean()
    x = cluster.loc[a].unstack("base_id").sort_index().sort_index(axis=1)
    y = cluster.loc[b].unstack("base_id").reindex(index=x.index, columns=x.columns)
    # Benefit is positive when candidate b improves over reference a
    delta = (y.to_numpy(float) - x.to_numpy(float)) if higher_is_better else (x.to_numpy(float) - y.to_numpy(float))
    rng = np.random.default_rng(seed)
    s, w = delta.shape
    si = rng.integers(s, size=(10000, s))
    wi = rng.integers(w, size=(10000, w))
    values = delta[si[:, :, None], wi[:, None, :]].mean((1, 2))
    lo, hi = np.quantile(values, [(1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0])
    return dict(
        reference=a,
        candidate=b,
        metric=metric,
        higher_is_better=higher_is_better,
        benefit=float(delta.mean()),
        low=float(lo),
        high=float(hi),
        confidence=confidence,
        seeds=s,
        base_worlds=w,
    )


def analyze_e1(out):
    out = Path(out)
    dest = out / "analysis"
    dest.mkdir(exist_ok=True)
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    completion = json.loads((out / "formal/confirmation/complete.json").read_text(encoding="utf-8"))
    methods = completion["methods"]
    seeds = completion["seeds"]
    budgets = completion["budgets"]

    frame = pd.read_csv(out / "formal/confirmation/metrics.csv")
    final = frame[frame.budget == budgets[-1]].copy()
    turn_final = final[final.family != "speed_switch"].copy()

    aggregate = final.groupby("method")[METRICS].mean().reindex(methods).reset_index()
    aggregate.to_csv(dest / "summary_overall.csv", index=False)

    final.groupby(["condition", "method"])[METRICS].mean().to_csv(dest / "summary_by_condition.csv")
    final.groupby(["method", "seed"])[METRICS].mean().to_csv(dest / "by_seed.csv")
    final.groupby(["method", "family"])[METRICS].mean().to_csv(dest / "by_task_family.csv")

    by_seed = final.groupby(["method", "seed"])[
        ["response_cost", "task_cost", "directed_yaw_05", "directed_yaw_15", "response_delay", "speed_mae", "fall"]
    ].mean().reset_index()
    worst = by_seed.loc[by_seed.groupby("method").response_cost.idxmax()]
    worst.to_csv(dest / "worst_seed_by_method.csv", index=False)

    primary = []
    secondary = []
    for a, b in protocol["primary_comparisons"]:
        primary.append(paired_interval(final, a, b, "response_cost", protocol["primary_confidence"], higher_is_better=False))
        secondary.append(paired_interval(turn_final, a, b, "directed_yaw_15", 0.95, higher_is_better=True))
        secondary.append(paired_interval(turn_final, a, b, "directed_yaw_05", 0.95, higher_is_better=True))
        secondary.append(paired_interval(turn_final, a, b, "response_delay", 0.95, higher_is_better=False))
        secondary.append(paired_interval(final, a, b, "task_cost", 0.95, higher_is_better=False))
        secondary.append(paired_interval(final, a, b, "speed_mae", 0.95, higher_is_better=False))

    for a, b in [
        ("functional_e0_control", "functional_teacher_only"),
        ("generic_gru", "functional_repaired"),
        ("functional_ff", "functional_repaired"),
    ]:
        secondary.append(paired_interval(final, a, b, "response_cost", 0.95, higher_is_better=False))
        secondary.append(paired_interval(turn_final, a, b, "directed_yaw_15", 0.95, higher_is_better=True))
        secondary.append(paired_interval(turn_final, a, b, "response_delay", 0.95, higher_is_better=False))
        secondary.append(paired_interval(final, a, b, "task_cost", 0.95, higher_is_better=False))

    save(dest / "primary_comparisons.json", primary)
    pd.DataFrame(secondary).to_csv(dest / "secondary_comparisons.csv", index=False)

    # Checkpoint progression on nominal turning families
    nom_turn = frame[(frame.condition == "nominal") & (frame.family.isin(["turn_start", "reversal", "combined"]))]
    prog = nom_turn.groupby(["method", "budget", "seed"])[
        ["response_cost", "task_cost", "directed_yaw_05", "directed_yaw_15", "response_delay", "speed_mae"]
    ].mean()
    prog.to_csv(dest / "nominal_turning_progression.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    for method in methods:
        sub = prog.loc[method]
        axes[0, 0].plot(budgets, sub["response_cost"].unstack("seed").mean(axis=1), "-o", label=LABELS[method])
        axes[0, 1].plot(budgets, sub["task_cost"].unstack("seed").mean(axis=1), "-o", label=LABELS[method])
        axes[1, 0].plot(budgets, sub["directed_yaw_15"].unstack("seed").mean(axis=1), "-o", label=LABELS[method])
        axes[1, 1].plot(budgets, sub["response_delay"].unstack("seed").mean(axis=1), "-o", label=LABELS[method])
    axes[0, 0].set(title="E1 Response Cost across ES Budget", xlabel="Physical ES rounds", ylabel="response_cost")
    axes[0, 1].set(title="Legacy E0 Task Cost across ES Budget", xlabel="Physical ES rounds", ylabel="task_cost")
    axes[1, 0].set(title="1.5s Directed Yaw across ES Budget", xlabel="Physical ES rounds", ylabel="rad")
    axes[1, 1].set(title="Response Delay across ES Budget", xlabel="Physical ES rounds", ylabel="s")
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7.5)
    fig.suptitle("E1 Independent Confirmation: Causal Teacher vs Objective Decomposition")
    fig.savefig(dest / "e1_learning_and_response.png", dpi=180)
    plt.close(fig)

    summary_payload = dict(
        methods=methods,
        seeds=seeds,
        budgets=budgets,
        confirmation_episodes=completion["episodes"],
        final_episodes=len(final),
        independent_base_worlds=10,
        final_falls=int(final.fall.sum()),
        primary_comparisons=primary,
        secondary_comparisons=secondary,
        aggregate_final=aggregate.to_dict("records"),
    )
    save(dest / "result.json", summary_payload)
    print(json.dumps(dict(primary=primary, final_falls=int(final.fall.sum())), indent=2), flush=True)
    return summary_payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["init", "preflight", "reachability", "train", "analyze", "all"])
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--rounds", type=int, default=24)
    a = p.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    if a.stage == "init":
        initialize(a.output, updates=a.updates, rounds=a.rounds)
    elif a.stage == "preflight":
        preflight(a.output)
    elif a.stage == "reachability":
        run_reachability(a.output, workers=a.workers)
    elif a.stage == "train":
        train_and_confirm(a.output, workers=a.workers, device=a.device)
    elif a.stage == "analyze":
        analyze_e1(a.output)
    elif a.stage == "all":
        initialize(a.output, updates=a.updates, rounds=a.rounds)
        preflight(a.output)
        run_reachability(a.output, workers=a.workers)
        train_and_confirm(a.output, workers=a.workers, device=a.device)
        analyze_e1(a.output)


if __name__ == "__main__":
    main()
