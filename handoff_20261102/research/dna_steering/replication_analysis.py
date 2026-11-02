"""Predefined five-seed inference, independent interventions and scientific figures."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .primitive_core import Config
from .replication_core import METHODS, SEEDS, FastPlant, training_worlds, subset, repeat_worlds, primary_worlds, generalization_worlds, rollout, metrics
from .replication_run import load_selected, save

HIGH_SLOW = "speed0.18_tau0.085"
MAIN_REFERENCES = ["generic", "functional_ff", "functional_state"]


def diagnostic(out):
    torch.set_num_threads(1)
    json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    dest = out/"demand_diagnostic"; dest.mkdir(exist_ok=False)
    original = training_worlds(245501)
    indices = [next(j for j, task in enumerate(original["tasks"]) if task == (angle, .18, timing))
               for angle in (-1., -.6, .6, 1.) for timing in (0, 2)]
    base = subset(original, indices)
    base["speed"][:] = .12; base["available"][:] = 1.
    for j in range(8):
        base["motor_tau"][j] = .045 if j % 2 == 0 else .085
        base["available"][130:, j, j % 6] = 0.
    base["base_ids"] = [f"diagnostic_245501_{j}" for j in range(8)]
    events = [int(np.flatnonzero(base["target"][:, j].numpy())[0])+10 for j in range(8)]
    torch.save(base, dest/"base_worlds.pt")
    w = repeat_worlds(base, 5)
    queries, rows = [], []
    for kind in METHODS:
        model = load_selected(out, kind); model.reset(40)
        plant = FastPlant(w, Config())
        with torch.no_grad():
            for i in range(141):
                g, local = plant.observe(i)
                chosen = [(j, "turn") for j, event in enumerate(events) if event == i]
                if i == 140: chosen += [(j, "fault") for j in range(8)]
                if chosen:
                    answers = []
                    for demand in (.12, .18):
                        altered = g.clone(); altered[:, 5] = demand/.2; altered[:, 6] = demand/.2-g[:, 2]
                        candidate = copy.deepcopy(model)
                        action = candidate((altered, local)); answers.append(action)
                        a = candidate.activity
                        for seed_index, seed in enumerate(SEEDS):
                            for j, label in chosen:
                                k = seed_index*8+j
                                sign = np.sign(float(g[k, 0]))
                                queries.append(dict(kind=kind, seed=seed, base_id=base["base_ids"][j], event=label,
                                    demand=demand, short=float(a[k, :, 0].mean()), extend=float(a[k, :, 1].mean()),
                                    short_bias=float((a[k, :3, 0].mean()-a[k, 3:, 0].mean())*sign),
                                    extend_bias=float((a[k, 3:, 1].mean()-a[k, :3, 1].mean())*sign),
                                    target_norm=float(action[k].norm())))
                    for row in queries[-2*5*len(chosen):]:
                        k = SEEDS.index(row["seed"])*8+base["base_ids"].index(row["base_id"])
                        row["action_change"] = float((answers[1][k]-answers[0][k]).norm())
                model((g, local))  # history from common observations; outputs do not drive this prefix
                reference = -.015+.035*local[..., 4]  # task-independent S=P=.5 reference gait
                plant.step(reference, i)
            for demand in (.12, .18):
                paired = dict(base); paired["speed"] = base["speed"].clone()
                for j, event in enumerate(events): paired["speed"][event:, j] = demand
                paired["tasks"] = [(a, demand, t) for a, _, t in base["tasks"]]
                _, trace = rollout(model, repeat_worlds(paired, 5), collect=True)
                for row in metrics(trace, repeat_worlds(paired, 5), SEEDS):
                    row.update(kind=kind, demand=demand); rows.append(row)
                np.savez_compressed(dest/f"{kind}_{demand}.npz", **trace)
        print(f"diagnostic {kind}", flush=True)
    pd.DataFrame(queries).to_csv(dest/"queries.csv", index=False)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(rows).groupby(["kind", "demand"])[["achieved_late", "heading_late", "speed_late", "joint_pass", "fault_pass"]].mean().to_csv(dest/"summary.csv")
    save(dest/"protocol.json", dict(independent_worlds=8, queries=len(queries), episodes=len(rows),
        prefix="shared physical observations from fixed S=P=.5 gait; policy-specific internal histories",
        paired_closed_loop="each policy controls itself, persistent contact loss from2.6s", frozen_weights=True))


def acute(out):
    torch.set_num_threads(1)
    json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    dest = out/"acute_interventions"; dest.mkdir(exist_ok=False)
    cases = {HIGH_SLOW: primary_worlds()[HIGH_SLOW],
             "persistent_contact": generalization_worlds()["persistent_contact"]}
    rows = []
    for name, base in cases.items():
        w = repeat_worlds(base, 5)
        for intervention in ("no_history", "no_local"):
            model = load_selected(out, "roles"); model.intervention = intervention
            with torch.no_grad(): _, trace = rollout(model, w, collect=True)
            for row in metrics(trace, w, SEEDS):
                row.update(intervention=intervention, condition=name); rows.append(row)
            np.savez_compressed(dest/f"{name}_{intervention}.npz", **trace)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(rows).groupby(["condition", "intervention"])[["joint_pass", "heading_late", "speed_late", "fault_pass", "fault_speed"]].mean().to_csv(dest/"summary.csv")
    save(dest/"counts.json", dict(episodes=len(rows), additional_independent_base_worlds=0,
                                 interpretation="acute removal, not retrained necessity"))


def array(frame, kind, condition, metric):
    part = frame[(frame.kind == kind) & (frame.condition == condition)]
    return part.pivot(index="seed", columns="base_id", values=metric).loc[SEEDS].sort_index(axis=1).to_numpy(dtype=float)


def interval(delta, confidence=.95, draws=8000):
    rng = np.random.default_rng(245901)
    s, b = delta.shape
    sampled_seeds = rng.integers(s, size=(draws, s))
    sampled_worlds = rng.integers(b, size=(draws, b))
    sampled = delta[sampled_seeds[:, :, None], sampled_worlds[:, None, :]].mean((1, 2))
    low, high = np.quantile(sampled, [(1-confidence)/2, (1+confidence)/2])
    return float(low), float(high)


def report(out):
    dest = out/"confirmation"
    frame = pd.read_csv(dest/"metrics.csv")
    columns = ["joint_pass", "heading_late", "speed_late", "achieved_late", "fault_pass", "fault_speed", "work_J"]
    per_seed = frame.groupby(["condition", "kind", "seed"])[columns].mean().reset_index()
    per_seed.to_csv(dest/"by_seed.csv", index=False)
    frame.groupby(["condition", "kind", "angle"])[columns].mean().to_csv(dest/"by_angle.csv")
    frame.groupby(["condition", "kind", "demand_speed"])[columns].mean().to_csv(dest/"by_speed.csv")
    comparisons = []
    for reference in [kind for kind in METHODS if kind != "roles"]:
        delta = array(frame, "roles", HIGH_SLOW, "joint_pass")-array(frame, reference, HIGH_SLOW, "joint_pass")
        confidence = 1-.05/5 if reference in MAIN_REFERENCES else .95
        low, high = interval(delta, confidence)
        comparisons.append(dict(reference=reference, metric="joint_pass", contrast="high_slow", delta=float(delta.mean()),
            low=low, high=high, confidence=confidence, primary=reference in MAIN_REFERENCES))
        interaction = np.zeros_like(delta)
        for condition, coefficient in [(HIGH_SLOW, 1.), ("speed0.18_tau0.045", -1.),
                                        ("speed0.12_tau0.085", -1.), ("speed0.12_tau0.045", 1.)]:
            interaction += coefficient*(array(frame, "roles", condition, "joint_pass")-array(frame, reference, condition, "joint_pass"))
        low, high = interval(interaction)
        comparisons.append(dict(reference=reference, metric="joint_pass", contrast="speed_tau_interaction", delta=float(interaction.mean()),
            low=low, high=high, confidence=.95, primary=False))
    rich_delta = array(frame, "functional_state", HIGH_SLOW, "joint_pass")-array(frame, "generic_state", HIGH_SLOW, "joint_pass")
    low, high = interval(rich_delta, 1-.05/5)
    comparisons.append(dict(reference="functional_state_minus_generic_state", metric="joint_pass", contrast="high_slow",
        delta=float(rich_delta.mean()), low=low, high=high, confidence=1-.05/5, primary=True))
    matched_delta = array(frame, "roles", "matched_slow", "joint_pass")-array(frame, "generic", "matched_slow", "joint_pass")
    low, high = interval(matched_delta, 1-.05/5)
    comparisons.append(dict(reference="generic", metric="joint_pass", contrast="matched_slow", delta=float(matched_delta.mean()),
        low=low, high=high, confidence=1-.05/5, primary=True))
    ff_delta = array(frame, "functional_ff", HIGH_SLOW, "joint_pass")-array(frame, "generic_ff", HIGH_SLOW, "joint_pass")
    recurrent_delta = array(frame, "roles", HIGH_SLOW, "joint_pass")-array(frame, "generic", HIGH_SLOW, "joint_pass")
    for name, delta in [("functional_ff_minus_generic_ff", ff_delta),
                        ("coordinate_by_memory_interaction", recurrent_delta-ff_delta)]:
        low, high = interval(delta)
        comparisons.append(dict(reference=name, metric="joint_pass", contrast="high_slow",
            delta=float(delta.mean()), low=low, high=high, confidence=.95, primary=False))
    pd.DataFrame(comparisons).to_csv(dest/"comparisons.csv", index=False)
    mechanisms = []
    for reference in ("generic", "roles_ff", "functional_ff", "functional_state", "no_local", "ca", "central"):
        delta = array(frame, "roles", "persistent_contact", "fault_pass")-array(frame, reference, "persistent_contact", "fault_pass")
        low, high = interval(delta)
        mechanisms.append(dict(reference=reference, contrast="persistent_during_fault", delta=float(delta.mean()), low=low, high=high))
        penalty = delta-(array(frame, "roles", "continuous_servo", "fault_pass")-array(frame, reference, "continuous_servo", "fault_pass"))
        low, high = interval(penalty)
        mechanisms.append(dict(reference=reference, contrast="incremental_contact_penalty", delta=float(penalty.mean()), low=low, high=high))
    pd.DataFrame(mechanisms).to_csv(dest/"mechanism_comparisons.csv", index=False)
    acute_frame = pd.read_csv(out/"acute_interventions"/"metrics.csv").rename(columns={"intervention": "kind"})
    acute_rows = []
    for condition, metric in [(HIGH_SLOW, "joint_pass"), ("persistent_contact", "fault_pass")]:
        for intervention in ("no_history", "no_local"):
            delta = array(frame, "roles", condition, metric)-array(acute_frame, intervention, condition, metric)
            low, high = interval(delta)
            acute_rows.append(dict(condition=condition, intervention=intervention, delta_full_minus_acute=float(delta.mean()), low=low, high=high))
    pd.DataFrame(acute_rows).to_csv(out/"acute_interventions"/"paired.csv", index=False)
    tails, tolerances = [], []
    for (condition, kind, seed), part in frame.groupby(["condition", "kind", "seed"]):
        tails.append(dict(condition=condition, kind=kind, seed=seed,
            speed_p90=float(part.speed_late.quantile(.9)), speed_max=float(part.speed_late.max())))
        for tolerance in (.02, .03, .04):
            tolerances.append(dict(condition=condition, kind=kind, seed=seed, tolerance=tolerance,
                joint_pass=float(((part.heading_late <= .15) & (part.speed_late <= tolerance)).mean())))
    pd.DataFrame(tails).to_csv(dest/"tails.csv", index=False)
    pd.DataFrame(tolerances).to_csv(dest/"tolerances.csv", index=False)
    high = per_seed[per_seed.condition == HIGH_SLOW]
    learning_rows = []
    for kind in METHODS:
        history = pd.read_csv(out/"models"/kind/"history.csv")
        for seed, fit in history.groupby("seed"):
            fit = fit.sort_values("update")
            above = fit.joint_pass.to_numpy() >= .95
            steps = fit["update"].to_numpy()
            first = int(steps[np.flatnonzero(above)[0]]) if above.any() else None
            steady = next((int(steps[j]) for j in range(len(steps)) if above[j:].all()), None)
            learning_rows.append(dict(kind=kind, seed=int(seed), first95_updates=first,
                sustained95_updates=steady, reached=bool(above.any()), budget=int(steps[-1]),
                interpretation="exploratory development learning efficiency; 60-update resolution, not an independent test endpoint"))
    pd.DataFrame(learning_rows).to_csv(dest/"development_learning_efficiency.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    colors = plt.get_cmap("tab10")
    for j, kind in enumerate(METHODS):
        history = pd.read_csv(out/"models"/kind/"history.csv")
        scores = history.pivot(index="update", columns="seed", values="dev_objective")
        axes[0, 0].plot(scores.index, scores.mean(axis=1), label=kind, color=colors(j))
        axes[0, 0].fill_between(scores.index, scores.min(axis=1), scores.max(axis=1), color=colors(j), alpha=.08)
        points = high[high.kind == kind].joint_pass
        axes[0, 1].scatter(np.full(len(points), j), points, color=colors(j), alpha=.7)
        axes[0, 1].plot([j-.2,j+.2], [points.mean()]*2, color="black")
        tail = pd.DataFrame(tails); values = tail[(tail.condition == HIGH_SLOW) & (tail.kind == kind)].speed_p90
        axes[1, 0].scatter(np.full(len(values), j), values, color=colors(j))
        contact = per_seed[(per_seed.condition == "persistent_contact") & (per_seed.kind == kind)].fault_pass
        axes[1, 1].scatter(np.full(len(contact), j), contact, color=colors(j))
    axes[0, 0].set(xlabel="Updates per fitted seed", ylabel="Normalized dev objective", yscale="log")
    axes[0, 0].legend(fontsize=7, ncol=2)
    axes[0, 1].set(title="High speed + slow actuator: five fits", ylabel="Joint late-tolerance fraction", ylim=(-.03,1.03))
    axes[1, 0].set(title="High speed + slow actuator", ylabel="90th percentile speed MAE (m/s)")
    axes[1, 1].set(title="Persistent support loss: during fault", ylabel="Joint tolerance fraction", ylim=(-.03,1.03))
    for ax in [axes[0, 1], *axes[1]]:
        ax.set_xticks(range(len(METHODS)), METHODS, rotation=30, ha="right", fontsize=8)
    for ax in axes.flat: ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(dest/"replication_results.png", dpi=180); plt.close(fig)
    # Prespecified illustration: first persistent-contact base world, first seed.
    example_worlds = torch.load(dest/"persistent_contact_worlds.pt", weights_only=False)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    time = np.arange(300)*.02
    for j, kind in enumerate(("roles", "functional_state", "no_local")):
        trace = np.load(dest/f"persistent_contact_{kind}.npz")
        axes[0, j].plot(time, example_worlds["speed"][:, 0], "k--", label="requested")
        axes[0, j].plot(time, trace["body"][:, 0, 3], label="forward speed")
        axes[0, j].axvline(2.6, color="gray", linestyle=":")
        axes[0, j].set(title=f"{kind}: first world / first seed", ylabel="Speed (m/s)")
        axes[0, j].legend(fontsize=7)
        for role, style in [(0, "-"), (1, "--")]:
            for side, selection in [("left", slice(0,3)), ("right", slice(3,6))]:
                axes[1, j].plot(time, trace["activity"][:, 0, selection, role].mean(1), style,
                                label=f"{'S' if role == 0 else 'P'} {side}")
        axes[1, j].axvline(2.6, color="gray", linestyle=":")
        axes[1, j].set(xlabel="Time (s)", ylabel="Primitive activity", ylim=(0,1))
        axes[1, j].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(dest/"prespecified_coordination.png", dpi=180); plt.close(fig)
    summary = high.groupby("kind").agg(pass_mean=("joint_pass", "mean"), pass_sd=("joint_pass", "std"),
        pass_min=("joint_pass", "min"), heading=("heading_late", "mean"), speed=("speed_late", "mean"), work=("work_J", "mean")).reindex(METHODS)
    summary.to_csv(dest/"primary_summary.csv")
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    table = ["| Method | High/slow fraction | Across-seed SD | Min seed | Heading MAE rad | Speed MAE m/s |", "|---|---:|---:|---:|---:|---:|"]
    for kind, row in summary.iterrows():
        table.append(f"| {kind} | {row.pass_mean:.4f} | {row.pass_sd:.4f} | {row.pass_min:.4f} | {row.heading:.5f} | {row.speed:.5f} |")
    text = ["# Five-seed replication: actual synthetic results", "", "2026-11-02. Planar, externally height-constrained mechanics; no quadruped/hardware transfer executed.", "",
        f"{len(frozen['entries'])} fits, {sum(e['updates'] for e in frozen['entries'])} individual optimizer updates; five independent initialization/sampling seeds.",
        f"Development plateau rule satisfied: {frozen['development_plateau']}. A finite-budget rule, not global convergence proof.",
        "Primary condition: requested .18 m/s, actuator tau .085 s, 60 paired physical worlds. Final1.5s heading MAE <= .15rad and speed MAE <= .03m/s.", "",
        *table, "", "![Learning, primary fits and persistent contact](replication_results.png)", "",
        "See interpretation.md for scientific conclusions. comparisons.csv contains five predefined main contrasts at99% confidence and secondary95% interactions, using paired seed/base-world resampling. Contrast4 is functional_state minus generic_state; contrast5 repeats roles minus generic under the prior per-leg slow-actuator distribution. by_seed/tails/tolerances/by_speed retain tradeoffs and variation.",
        "", "Input coordinate priors, feedforward replacements and no-local observations are distinct comparisons. Acute interventions are separate from retrained ablations. Tests were generated only after final freezing; old opened datasets were not reused.", ""]
    (dest/"result.md").write_text("\n".join(text), encoding="utf-8")
    print(summary.to_string())
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["diagnostic", "acute", "report"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    globals()[args.stage](args.output)
