"""E2 entry point: 3D physical efficacy probe, matched architecture training, and causal mechanism confirmation."""
import argparse
import json
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .control import Go2Plant
from .e0_models import weights_numpy
from .e2_world import (
    AdaptiveEfficacyTeacher,
    CausalEfficacyTracker,
    e2_worlds,
    e2_rollout,
)
from .e2_models import (
    E2_METHODS,
    E2NumpyPolicy,
    make_e2_model,
    reset_e2_model,
)
from .e2_train import (
    FROZEN_E1_BASELINES,
    TER_ABLATIONS,
    save,
    run_stage1_probe,
    collect_e2_reference_corpus,
    supervised_e2,
    search_e2,
    confirm_e2,
)

HERE = Path(__file__).parent
E2_SEEDS = [3301, 3302, 3303, 3304, 3305]

LABELS = {
    "e1_functional_ff_frozen": "Frozen E1 Functional FF (161p)",
    "e1_functional_repaired_frozen": "Frozen E1 Functional Mem (181p)",
    "e1_generic_repaired_frozen": "Frozen E1 Generic Mem (181p)",
    "e1_generic_gru_frozen": "Frozen E1 Generic GRU (170p)",
    "functional_ff": "E2 Functional FF (161p, per-leg)",
    "functional_memory": "E2 Functional Mem (181p, per-leg)",
    "generic_memory": "E2 Generic Mem (181p, per-leg)",
    "generic_gru": "E2 Generic GRU (170p, per-leg)",
    "generic_cross_gru": "E2 Generic Cross-Leg GRU (206p)",
    "functional_pooled_memory": "E2 Functional Pooled Mem (221p)",
    "ter_efficacy_recruitment": "E2 TER Efficacy Recruitment (221p)",
    "ter_no_eta": "TER Ablation: No Eta (eta=1)",
    "ter_scrambled_leg": "TER Ablation: Scrambled Leg ID",
    "ter_healthy_clamped": "TER Ablation: Healthy Legs Clamped",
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
    "mechanical_work",
    "activity_change",
    "mean_S",
    "mean_P",
    "pre_event_yaw_drift",
    "fault_S",
    "fault_P",
    "partner_S",
    "partner_P",
    "contra_S",
    "contra_P",
    "eta_fault_mean",
    "eta_healthy_mean",
    "eta_separation",
    "eta_id_correct",
    "eta_id_delay",
    "fall",
    "joint_pass",
    "response_pass",
]


def source_archive(out, name="source_e2.zip"):
    with zipfile.ZipFile(Path(out) / name, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for pattern in ("e2_*.py", "e1_*.py", "e0_*.py"):
            for p in sorted(HERE.glob(pattern)):
                z.write(p, p.name)
        for p in (HERE / "control.py", HERE.parent / "policy.py"):
            z.write(p, p.name)


def initialize(out, updates=600, rounds=12):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        date="2026-11-04",
        scope="E2 unknown single-leg execution efficacy identification, cross-leg S/P recruitment, and TER evaluation.",
        methods=list(E2_METHODS),
        ter_ablations=list(TER_ABLATIONS),
        frozen_e1_baselines=list(FROZEN_E1_BASELINES),
        seeds=E2_SEEDS,
        supervised_updates=updates,
        es_rounds=rounds,
        es_directions=4,
        es_worlds_per_candidate=2,
        train_world_seed=942101,
        train_world_count=24,
        dev_world_seed=942201,
        dev_world_count=8,
        diagnostic_world_seed=910101,
        confirmation_world_seed=943301,
        key_comparisons=[
            ["e1_functional_repaired_frozen", "functional_memory"],
            ["functional_ff", "functional_memory"],
            ["generic_memory", "functional_memory"],
            ["generic_gru", "functional_memory"],
            ["functional_memory", "functional_pooled_memory"],
            ["generic_cross_gru", "functional_pooled_memory"],
            ["functional_pooled_memory", "ter_efficacy_recruitment"],
            ["ter_no_eta", "ter_efficacy_recruitment"],
            ["ter_scrambled_leg", "ter_efficacy_recruitment"],
            ["ter_healthy_clamped", "ter_efficacy_recruitment"],
        ],
        confirmation_generated=False,
    )
    save(out / "protocol.json", protocol)
    formal = out / "formal"
    formal.mkdir()
    save(formal / "train_worlds.json", e2_worlds(942101, 24, training=True))
    save(formal / "dev_worlds.json", e2_worlds(942201, 8, training=False))
    source_archive(out)
    print(f"Initialized E2 directory {out} with disjoint world seeds; confirmation worlds not generated.", flush=True)


def preflight(out):
    import torch
    out = Path(out)
    torch.set_num_threads(1)
    rng = np.random.default_rng(940011)
    max_diff = 0.0
    param_counts = {}
    for method in E2_METHODS:
        model = make_e2_model(method, [3301], "cpu")
        reset_e2_model(model, 1, "cpu")
        actor = E2NumpyPolicy(model.kind, weights_numpy(model.single_weights(0)))
        param_counts[method] = sum(p.numel() for p in model.parameters())
        tracker = CausalEfficacyTracker()
        with torch.no_grad():
            for _ in range(20):
                obs = (
                    rng.normal(size=(1, 7)).astype(np.float32),
                    rng.normal(size=(1, 4, 5)).astype(np.float32),
                )
                es, ep = tracker.update_from_obs(obs)
                if model.kind == "ter":
                    model.eta_s = torch.tensor(es, dtype=torch.float32).reshape(1, 1, 4)
                    model.eta_p = torch.tensor(ep, dtype=torch.float32).reshape(1, 1, 4)
                model(tuple(torch.tensor(x) for x in obs))
                t_act = model.activity.numpy()[0]
                tracker.record_command(obs, t_act)
                n_act = actor(obs)
                max_diff = max(max_diff, float(np.max(np.abs(n_act - t_act))))
    assert max_diff < 3e-7, f"Torch-NumPy parity failed: {max_diff}"
    assert param_counts["functional_pooled_memory"] == param_counts["ter_efficacy_recruitment"] == 221

    # Verify physical fault impact and cross-leg compensation on a prop_loss turn scenario
    c_prop = e2_worlds(940099, 4, training=False)[1]  # turn_start with prop_loss
    plant = Go2Plant()
    m_uncomp, _ = e2_rollout(AdaptiveEfficacyTeacher("uncompensated"), c_prop, plant=plant)
    m_fault, _ = e2_rollout(AdaptiveEfficacyTeacher("fault_only"), c_prop, plant=plant)
    m_healthy, _ = e2_rollout(AdaptiveEfficacyTeacher("healthy_only"), c_prop, plant=plant)
    assert m_healthy["directed_yaw_15"] > m_uncomp["directed_yaw_15"] + 0.10
    assert m_healthy["eta_id_correct"] == 1

    payload = dict(
        numpy_torch_max_activity_difference=max_diff,
        parameter_counts=param_counts,
        prop_loss_compensation_check=dict(
            uncompensated_yaw15=m_uncomp["directed_yaw_15"],
            fault_only_yaw15=m_fault["directed_yaw_15"],
            healthy_only_yaw15=m_healthy["directed_yaw_15"],
            eta_id_correct=m_healthy["eta_id_correct"],
            eta_id_delay=m_healthy["eta_id_delay"],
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
    collect_e2_reference_corpus(formal, workers)
    supervised_e2(formal, methods, seeds, updates, workers, device=device)
    search_e2(formal, methods, seeds, rounds, updates, workers)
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
    source_archive(out, "frozen_source_e2.zip")
    budgets = sorted(set([0, rounds // 2, rounds]))
    confirm_e2(formal, methods, seeds, budgets, workers)


def paired_interval(frame, a, b, metric, confidence=0.95, higher_is_better=False, seed=944901):
    cluster = frame.groupby(["method", "seed", "base_id"])[metric].mean()
    x = cluster.loc[a].unstack("base_id").sort_index().sort_index(axis=1)
    y = cluster.loc[b].unstack("base_id").reindex(index=x.index, columns=x.columns)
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
        ref_mean=float(x.to_numpy(float).mean()),
        cand_mean=float(y.to_numpy(float).mean()),
        benefit=float(delta.mean()),
        low=float(lo),
        high=float(hi),
        confidence=confidence,
        seeds=s,
        base_worlds=w,
    )


def analyze_e2(out):
    out = Path(out)
    dest = out / "analysis"
    dest.mkdir(exist_ok=True)
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    completion = json.loads((out / "formal/confirmation/complete.json").read_text(encoding="utf-8"))
    all_methods = completion["all_methods"]
    trained_methods = completion["trained_methods"]
    budgets = completion["budgets"]

    # 1. Stage 1 Probe visualization if probe exists
    probe_csv = out / "probe/probe_metrics.csv"
    if probe_csv.exists():
        p_df = pd.read_csv(probe_csv)
        p_turn = p_df[p_df.family != "speed_switch"]
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), layout="constrained")
        cond_order = ["nominal", "foot_slip", "prop_loss", "brake_loss", "joint_paralysis"]
        actors_plot = [
            ("teacher_uncompensated", "Uncompensated Teacher"),
            ("e1_functional_repaired_frozen", "Frozen E1 Functional Mem"),
            ("teacher_fault_only", "Self-Leg Boost Only (fault_only)"),
            ("teacher_healthy_only", "Cross-Leg Recruitment Only (healthy_only)"),
            ("teacher_full", "Full Causal Compensation"),
            ("teacher_oracle", "Oracle Compensation"),
        ]
        x_idx = np.arange(len(cond_order))
        width = 0.13
        for idx, (act_key, act_label) in enumerate(actors_plot):
            sub = p_turn[p_turn.actor == act_key].groupby("condition")["directed_yaw_15"].mean().reindex(cond_order)
            axes[0].bar(x_idx + (idx - 2.5) * width, sub.values, width=width, label=act_label)
        axes[0].set_xticks(x_idx, cond_order, rotation=20)
        axes[0].set(title="Stage 1: 1.5s Directed Yaw by Fault & Mode", ylabel="directed_yaw_15 (rad)")
        axes[0].grid(alpha=0.25, axis="y")
        axes[0].legend(fontsize=7)

        for idx, (act_key, act_label) in enumerate(actors_plot):
            sub = p_df[p_df.actor == act_key].groupby("condition")["response_cost"].mean().reindex(cond_order)
            axes[1].bar(x_idx + (idx - 2.5) * width, sub.values, width=width, label=act_label)
        axes[1].set_xticks(x_idx, cond_order, rotation=20)
        axes[1].set(title="Stage 1: Response Cost by Fault & Mode", ylabel="response_cost")
        axes[1].grid(alpha=0.25, axis="y")

        # Causal identification accuracy & separation
        sub_id = p_df[p_df.actor == "teacher_full"].groupby("condition")[["eta_fault_mean", "eta_healthy_mean", "eta_id_correct"]].mean().reindex(cond_order)
        axes[2].plot(cond_order, sub_id["eta_healthy_mean"], "-o", label="Healthy Legs Mean Eta_hat", lw=2)
        axes[2].plot(cond_order, sub_id["eta_fault_mean"], "-s", label="Faulted Leg Mean Eta_hat", lw=2)
        axes[2].plot(cond_order, sub_id["eta_id_correct"], "--^", label="Fault Leg ID Accuracy", lw=2)
        axes[2].set_xticks(x_idx, cond_order, rotation=20)
        axes[2].set_ylim(0.0, 1.08)
        axes[2].set(title="Stage 1: Causal Action-Outcome Efficacy ID", ylabel="Value / Accuracy")
        axes[2].grid(alpha=0.25)
        axes[2].legend(fontsize=8)
        fig.suptitle("Stage 1 3D Physical & Control Probe: Fault Impact, Cross-Leg Capacity & Causal Identification")
        fig.savefig(dest / "e2_stage1_probe.png", dpi=180)
        plt.close(fig)

    # 2. Stage 3 Independent Confirmation Tables
    frame = pd.read_csv(out / "formal/confirmation/metrics.csv")
    final = frame[frame.budget == budgets[-1]].copy()
    turn_final = final[final.family != "speed_switch"].copy()
    fault_final = final[final.condition != "nominal"].copy()
    fault_turn_final = final[(final.condition != "nominal") & (final.family != "speed_switch")].copy()

    overall = final.groupby("method")[METRICS].mean().reindex(all_methods).reset_index()
    overall.to_csv(dest / "summary_overall.csv", index=False)

    fault_summary = fault_final.groupby("method")[METRICS].mean().reindex(all_methods).reset_index()
    fault_summary.to_csv(dest / "summary_faults_only.csv", index=False)

    fault_turn_summary = fault_turn_final.groupby("method")[METRICS].mean().reindex(all_methods).reset_index()
    fault_turn_summary.to_csv(dest / "summary_fault_turning.csv", index=False)

    final.groupby(["condition", "method"])[METRICS].mean().to_csv(dest / "summary_by_condition.csv")
    turn_final.groupby(["condition", "method"])[METRICS].mean().to_csv(dest / "summary_turning_by_condition.csv")
    final.groupby(["method", "seed"])[METRICS].mean().to_csv(dest / "by_seed.csv")
    final.groupby(["method", "family"])[METRICS].mean().to_csv(dest / "by_task_family.csv")

    by_seed = fault_final.groupby(["method", "seed"])[
        ["response_cost", "task_cost", "directed_yaw_05", "directed_yaw_15", "response_delay", "speed_mae", "fall"]
    ].mean().reset_index()
    worst = by_seed.loc[by_seed.groupby("method").response_cost.idxmax()]
    worst.to_csv(dest / "worst_seed_faults_by_method.csv", index=False)

    # Progression across budgets [0, 6, 12] for the 7 trained methods on fault scenarios
    prog = frame[(frame.method.isin(trained_methods)) & (frame.condition != "nominal")].groupby(
        ["method", "budget", "seed"]
    )[["response_cost", "task_cost", "directed_yaw_05", "directed_yaw_15", "response_delay", "speed_mae", "partner_P"]].mean()
    prog.to_csv(dest / "progression_by_budget.csv")

    # 3. Paired bootstrap comparisons (evaluated on fault scenarios and overall)
    comparisons = []
    for a, b in protocol["key_comparisons"]:
        comparisons.append(
            dict(subset="fault_all", **paired_interval(fault_final, a, b, "response_cost", 0.95, higher_is_better=False))
        )
        comparisons.append(
            dict(subset="fault_turn", **paired_interval(fault_turn_final, a, b, "directed_yaw_15", 0.95, higher_is_better=True))
        )
        comparisons.append(
            dict(subset="fault_turn", **paired_interval(fault_turn_final, a, b, "directed_yaw_05", 0.95, higher_is_better=True))
        )
        comparisons.append(
            dict(subset="fault_turn", **paired_interval(fault_turn_final, a, b, "response_delay", 0.95, higher_is_better=False))
        )
        comparisons.append(
            dict(subset="fault_all", **paired_interval(fault_final, a, b, "speed_mae", 0.95, higher_is_better=False))
        )
        comparisons.append(
            dict(subset="overall_all", **paired_interval(final, a, b, "response_cost", 0.95, higher_is_better=False))
        )

    save(dest / "paired_comparisons.json", comparisons)
    pd.DataFrame(comparisons).to_csv(dest / "paired_comparisons.csv", index=False)

    # 4. Figure 2: Architecture Comparison across Conditions
    arch_order = [
        "e1_functional_repaired_frozen",
        "functional_ff",
        "functional_memory",
        "generic_memory",
        "generic_gru",
        "generic_cross_gru",
        "functional_pooled_memory",
        "ter_efficacy_recruitment",
    ]
    conds = ["nominal", "prop_loss", "brake_loss", "joint_paralysis"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    x = np.arange(len(conds))
    w = 0.095
    for i, m in enumerate(arch_order):
        sub_all = final[final.method == m].groupby("condition")["response_cost"].mean().reindex(conds)
        sub_turn = turn_final[turn_final.method == m].groupby("condition")["directed_yaw_15"].mean().reindex(conds)
        sub_part = turn_final[turn_final.method == m].groupby("condition")["partner_P"].mean().reindex(conds)
        sub_delay = turn_final[turn_final.method == m].groupby("condition")["response_delay"].mean().reindex(conds)
        offset = (i - 3.5) * w
        axes[0, 0].bar(x + offset, sub_all.values, width=w, label=LABELS[m])
        axes[0, 1].bar(x + offset, sub_turn.values, width=w, label=LABELS[m])
        axes[1, 0].bar(x + offset, sub_part.values, width=w, label=LABELS[m])
        axes[1, 1].bar(x + offset, sub_delay.values, width=w, label=LABELS[m])
    axes[0, 0].set(title="Confirmation Response Cost by Fault Condition", ylabel="response_cost")
    axes[0, 1].set(title="Confirmation 1.5s Directed Yaw (Turning)", ylabel="directed_yaw_15 (rad)")
    axes[1, 0].set(title="Ipsilateral Partner Leg P Recruitment", ylabel="partner_P")
    axes[1, 1].set(title="Turn Response Delay (s)", ylabel="response_delay (s)")
    for ax in axes.ravel():
        ax.set_xticks(x, conds)
        ax.grid(alpha=0.25, axis="y")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Stage 2 & 3 Independent Confirmation (Seed 943301): Architecture & Representation Comparison")
    fig.savefig(dest / "e2_architecture_comparison.png", dpi=180)
    plt.close(fig)

    # 5. Figure 3: TER Causal Mechanism Ablations
    abl_order = [
        "functional_memory",
        "functional_pooled_memory",
        "ter_efficacy_recruitment",
        "ter_no_eta",
        "ter_scrambled_leg",
        "ter_healthy_clamped",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), layout="constrained")
    x_f = np.arange(3)
    f_conds = ["prop_loss", "brake_loss", "joint_paralysis"]
    w_a = 0.13
    for i, m in enumerate(abl_order):
        sub_c = final[final.method == m].groupby("condition")["response_cost"].mean().reindex(f_conds)
        sub_y = turn_final[turn_final.method == m].groupby("condition")["directed_yaw_15"].mean().reindex(f_conds)
        sub_p = turn_final[turn_final.method == m].groupby("condition")["partner_P"].mean().reindex(f_conds)
        off = (i - 2.5) * w_a
        axes[0].bar(x_f + off, sub_c.values, width=w_a, label=LABELS[m])
        axes[1].bar(x_f + off, sub_y.values, width=w_a, label=LABELS[m])
        axes[2].bar(x_f + off, sub_p.values, width=w_a, label=LABELS[m])
    axes[0].set(title="Fault Response Cost (Lower is Better)", ylabel="response_cost")
    axes[1].set(title="1.5s Directed Yaw Under Fault (Higher is Better)", ylabel="directed_yaw_15 (rad)")
    axes[2].set(title="Healthy Partner Leg P Recruitment", ylabel="partner_P")
    for ax in axes.ravel():
        ax.set_xticks(x_f, f_conds)
        ax.grid(alpha=0.25, axis="y")
    axes[0].legend(fontsize=7.2)
    fig.suptitle("Stage 3 Causal Mechanism Dissection: Why Explicit Efficacy Attribution & Healthy-Leg Routing Matter")
    fig.savefig(dest / "e2_ter_causal_ablations.png", dpi=180)
    plt.close(fig)

    summary_payload = dict(
        overall=overall.to_dict(orient="records"),
        faults_only=fault_summary.to_dict(orient="records"),
        fault_turning=fault_turn_summary.to_dict(orient="records"),
        paired_comparisons=comparisons,
    )
    save(dest / "summary.json", summary_payload)
    print(json.dumps(summary_payload["paired_comparisons"][:12], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["init", "preflight", "probe", "train", "analyze", "all"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.stage in ("init", "all"):
        initialize(args.out, updates=args.updates, rounds=args.rounds)
    if args.stage in ("preflight", "all"):
        preflight(args.out)
    if args.stage in ("probe", "all"):
        run_stage1_probe(args.out, workers=args.workers)
    if args.stage in ("train", "all"):
        train_and_confirm(args.out, workers=args.workers, device=args.device)
    if args.stage in ("analyze", "all"):
        analyze_e2(args.out)


if __name__ == "__main__":
    main()
