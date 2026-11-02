"""Training-side diagnostics, frozen mechanism interventions, and paired reporting."""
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
from .replication_core import subset, repeat_worlds, metrics
from .stability_core import SEEDS, HEXAPOD, QUADRUPED, MorphologyPlant, pool, rollout
from .stability_run import save, load_model


def development(out):
    """No confirmation data: compare truncation gradients on one common dev batch."""
    torch.set_num_threads(1)
    dest = out/"development_diagnosis"; dest.mkdir(exist_ok=False)
    base = torch.load(out/"dev_worlds.pt", weights_only=False)
    base = subset(base, [regime*90+j for regime in range(3) for j in (6, 16, 24, 35, 42)])
    w = repeat_worlds(base, len(SEEDS))
    rows = []
    for name in ("nominal_roles", "covered_roles", "nominal_long", "covered_long"):
        vectors = {}
        for chunk in (50, 150, 300):
            model = load_model(out, name, 720)
            loss, _ = rollout(model, w, backward=True, chunk=chunk)
            gradient = torch.cat([param.grad.flatten(1) for param in model.parameters()], 1)
            vectors[chunk] = gradient
            for j, seed in enumerate(SEEDS):
                rows.append(dict(experiment=name, seed=seed, chunk=chunk, budget=720,
                    objective=float(loss[j]), norm=float(gradient[j].norm())))
        full = vectors[300]
        for row in rows[-15:]:
            j = SEEDS.index(row["seed"]); g, ref = vectors[row["chunk"]][j], full[j]
            row["cosine_to_full"] = float(torch.nn.functional.cosine_similarity(g, ref, dim=0))
    pd.DataFrame(rows).to_csv(dest/"gradient_horizon.csv", index=False)
    # The predeclared POC gate uses selected mixed-dev continuous errors only.
    errors = {}
    for name in ("nominal_roles", "covered_roles"):
        errors[name] = [float(pd.read_csv(out/"models"/name/str(s)/"budget_720_dev.csv").speed_late.mean()) for s in SEEDS]
    before, after = np.asarray(errors["nominal_roles"]), np.asarray(errors["covered_roles"])
    save(dest/"quadruped_gate.json", dict(dev_speed_mae=errors,
        mean_improved=bool(after.mean() < before.mean()), worst_improved=bool(after.max() < before.max()),
        execute_poc=bool(after.mean() < before.mean() and after.max() < before.max()),
        test_generated=False, budget=720, source="selected mixed development trajectories, no independent test"))


def mechanism(out):
    torch.set_num_threads(1)
    p = json.loads((out/"frozen.json").read_text(encoding="utf-8"))["protocol"]
    dest = out/"mechanism"; dest.mkdir(exist_ok=False)
    base = pool(p["diagnostic_seed"], legs=p["legs"])
    indices = [next(j for j, t in enumerate(base["tasks"]) if t == (a, .18, timing))
               for a in (-1., -.6, .6, 1.) for timing in (0, 2)]
    base = subset(base, indices)
    base["available"][:] = 1.; base["motor_tau"][:] = .085; base["speed"][:] = .12
    for j in range(8):
        base["available"][130:, j, j % p["legs"]] = 0.
    base["base_ids"] = [f"mechanism_{p['diagnostic_seed']}_{j}" for j in range(8)]
    torch.save(base, dest/"worlds.pt")
    w = repeat_worlds(base, len(SEEDS))
    chosen = [name for name in p["experiments"] if name.startswith("covered_") and name != "covered_long"]
    queries, episodes = [], []
    events = [int(np.flatnonzero(base["target"][:, j].numpy())[0])+10 for j in range(8)]
    for name in chosen:
        model = load_model(out, name); model.reset(40)
        plant = MorphologyPlant(w, Config())
        with torch.no_grad():
            for i in range(141):
                g, local = plant.observe(i)
                selected = [(j, "turn") for j, event in enumerate(events) if event == i]
                if i == 140:
                    selected += [(j, "fault") for j in range(8)]
                for demand in (.12, .18) if selected else ():
                    altered = g.clone(); altered[:, 5] = demand/.2; altered[:, 6] = demand/.2-g[:, 2]
                    candidate = copy.deepcopy(model)
                    action = candidate((altered, local))
                    for si, seed in enumerate(SEEDS):
                        for j, event in selected:
                            k = si*8+j
                            a = candidate.activity[k]
                            queries.append(dict(experiment=name, seed=seed, base_id=base["base_ids"][j], event=event,
                                demand=demand, short=float(a[:, 0].mean()), extend=float(a[:, 1].mean()),
                                command_norm=float(action[k].norm())))
                model((g, local))
                plant.step(-.015+.035*local[..., 4], i)
            for demand in (.12, .18):
                paired = dict(base); paired["speed"] = base["speed"].clone()
                for j, event in enumerate(events):
                    paired["speed"][event:, j] = demand
                paired["tasks"] = [(a, demand, t) for a, _, t in base["tasks"]]
                pw = repeat_worlds(paired, len(SEEDS))
                _, trace = rollout(model, pw, collect=True)
                for row in metrics(trace, pw, SEEDS):
                    row.update(experiment=name, demand=demand); episodes.append(row)
                np.savez_compressed(dest/f"demand_{name}_{demand}.npz", **trace)
    pd.DataFrame(queries).to_csv(dest/"queries.csv", index=False)
    pd.DataFrame(episodes).to_csv(dest/"demand_metrics.csv", index=False)
    interventions = []
    for condition in ("slow", "fault"):
        base = torch.load(out/"confirmation"/f"{condition}_worlds.pt", weights_only=False)
        w = repeat_worlds(base, len(SEEDS))
        for intervention in ("fixed_activity", "no_history", "no_local"):
            model = load_model(out, "covered_roles"); model.intervention = intervention
            if intervention == "fixed_activity":
                activity = []
                for seed in SEEDS:
                    f = pd.read_csv(out/"models"/"covered_roles"/str(seed)/"selected_dev.csv")
                    activity.append([f.short_mean.mean(), f.extend_mean.mean()])
                model.fixed_activity = torch.tensor(activity, dtype=torch.float32)[:, None, None, :]
            with torch.no_grad():
                _, trace = rollout(model, w, collect=True)
            for row in metrics(trace, w, SEEDS):
                row.update(intervention=intervention, condition=condition); interventions.append(row)
            np.savez_compressed(dest/f"acute_{condition}_{intervention}.npz", **trace)
    pd.DataFrame(interventions).to_csv(dest/"acute_metrics.csv", index=False)
    save(dest/"counts.json", dict(independent_bases=8, queries=len(queries), demand_episodes=len(episodes),
        acute_episodes=len(interventions), acute_additional_bases=0,
        fixed_activity="per-seed S/P averages from selected development trajectories; no test fitting",
        meaning="acute sensitivity plus matched retraining comparisons, not proof of unique mechanism"))


def interval(delta, confidence=.95, draws=6000):
    rng = np.random.default_rng(346901)
    s, b = delta.shape
    si, bi = rng.integers(s, size=(draws, s)), rng.integers(b, size=(draws, b))
    sampled = delta[si[:, :, None], bi[:, None, :]].mean((1, 2))
    return np.quantile(sampled, [(1-confidence)/2, (1+confidence)/2]).tolist()


def paired(frame, name, metric):
    return frame[frame.experiment == name].pivot(index="seed", columns="base_id", values=metric).loc[SEEDS].sort_index(axis=1).to_numpy(float)


def table(frame):
    lines = ["| "+" | ".join(frame.columns)+" |", "|"+"|".join(["---"]*len(frame.columns))+"|"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| "+" | ".join(str(v) for v in row)+" |")
    return "\n".join(lines)


def motor_readout(out, p):
    """Read stored motor/force trajectories; no parameter selection or new rollout."""
    dest = out/"confirmation"
    rows = []
    for condition in ("nominal", "slow", "slower", "heterogeneous", "fault", "recovery", "low_slow"):
        w = torch.load(dest/f"{condition}_worlds.pt", weights_only=False)
        morphology = QUADRUPED if p["legs"] == 4 else HEXAPOD
        phase = (w["phase0"].numpy()[None, :, None]+np.asarray(morphology.phase)[None, None, :]
                 +2*np.pi*w["frequency"].numpy()[None, :, None]*np.arange(225, 300)[:, None, None]*.02)
        stance = np.sin(phase) >= 0
        for name in p["experiments"]:
            with np.load(dest/f"{condition}_{name}.npz") as archive:
                z = {key: archive[key] for key in ("body", "q", "action", "activity", "error", "speed_error", "force")}
            for j, seed in enumerate(SEEDS):
                sl = slice(j*48, (j+1)*48)
                a, q = z["action"][225:, sl], z["q"][225:, sl]
                activity = z["activity"][225:, sl]
                row = dict(condition=condition, experiment=name, seed=seed,
                    short=float(activity[..., 0].mean()), extend=float(activity[..., 1].mean()),
                    command_range=float(np.ptp(a, axis=0).mean()), realized_range=float(np.ptp(q, axis=0).mean()),
                    servo_tracking_mae=float(np.abs(a-q).mean()),
                    achieved_speed=float(z["body"][225:, sl, 3].mean()),
                    speed_bias=float(z["speed_error"][225:, sl].mean()),
                    speed_temporal_std=float(z["body"][225:, sl, 3].std(0).mean()),
                    yaw_rate_rms=float(np.sqrt(np.square(z["body"][225:, sl, 5]).mean())),
                    lateral_speed_rms=float(np.sqrt(np.square(z["body"][225:, sl, 4]).mean())),
                    thrust_mean=float(z["force"][225:, sl, :, 0].sum(-1).mean()),
                    force_rms=float(np.sqrt(np.square(z["force"][225:, sl]).mean())),
                    fault_heading=float(np.abs(z["error"][140:220, sl]).mean()),
                    fault_speed=float(np.abs(z["speed_error"][140:220, sl]).mean()))
                for label, mask in (("stance", stance), ("swing", ~stance)):
                    row[f"short_{label}"] = float(activity[..., 0][mask].mean())
                    row[f"extend_{label}"] = float(activity[..., 1][mask].mean())
                    row[f"tracking_{label}"] = float(np.abs(a-q)[mask].mean())
                rows.append(row)
    pd.DataFrame(rows).to_csv(dest/"motor_readout.csv", index=False)


def report(out):
    p = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    dest = out/"confirmation"
    frame = pd.read_csv(dest/"metrics.csv")
    final = frame[frame.budget == p["updates"]].copy()
    cols = ["joint_pass", "speed_late", "heading_late", "achieved_late", "fault_pass", "fault_speed", "fault_heading",
            "speed_all", "heading_all", "work_J", "slip_J", "short_mean", "extend_mean", "command_range", "realized_range"]
    final.groupby(["condition", "experiment"])[cols].mean().to_csv(dest/"summary.csv")
    by_seed = final.groupby(["condition", "experiment", "seed"])[cols].mean().reset_index()
    by_seed.to_csv(dest/"by_seed.csv", index=False)
    frame.groupby(["condition", "experiment", "budget"])[cols].mean().to_csv(dest/"by_budget.csv")
    final.groupby(["condition", "experiment", "demand_speed"])[cols].mean().to_csv(dest/"by_demand.csv")
    comparisons = []
    pairs = [("covered_functional_state", "covered_generic_state", True)]
    if p["legs"] == 6:
        pairs += [("covered_roles", "nominal_roles", True), ("nominal_long", "nominal_roles", True),
                  ("covered_functional_memory", "covered_generic_memory", True),
                  ("covered_long", "covered_roles", False), ("covered_roles", "covered_generic", False),
                  ("covered_roles", "covered_ca", False), ("covered_roles", "covered_no_local", False),
                  ("covered_functional_memory", "covered_functional_state", False),
                  ("covered_generic_memory", "covered_generic_state", False),
                  ("large_functional_state", "covered_functional_state", False),
                  ("large_generic_state", "covered_generic_state", False)]
    else:
        pairs += [("covered_roles", "covered_ca", False), ("covered_roles", "covered_functional_state", False)]
    for condition in ("slow", "slower", "heterogeneous", "fault", "unseen_tasks"):
        part = final[final.condition == condition]
        for better, reference, main in pairs:
            for metric in ("speed_late", "heading_late", "joint_pass", "fault_speed", "fault_pass"):
                delta = paired(part, better, metric)-paired(part, reference, metric)
                # positive always means an improvement for the intervention.
                if "pass" not in metric:
                    delta = -delta
                confidence = .9875 if main and condition == "slow" and metric == "speed_late" and p["legs"] == 6 else .95
                low, high = interval(delta, confidence)
                comparisons.append(dict(intervention=better, reference=reference, condition=condition, metric=metric,
                    benefit=float(delta.mean()), low=low, high=high, confidence=confidence,
                    paired_seed_benefits=delta.mean(1).tolist(), primary=confidence == .9875))
    save(dest/"comparisons.json", comparisons)
    tolerances = []
    for tolerance in (.02, .03, .04):
        part = final.copy()
        part["passed"] = (part.heading_late <= .15) & (part.speed_late <= tolerance)
        for (condition, name), group in part.groupby(["condition", "experiment"]):
            tolerances.append(dict(condition=condition, experiment=name, tolerance=tolerance, pass_rate=float(group.passed.mean())))
    pd.DataFrame(tolerances).to_csv(dest/"tolerance_sensitivity.csv", index=False)
    failures = final[(final.heading_late > .15) | (final.speed_late > .03)].copy()
    failures["reason"] = np.where(failures.heading_late > .15,
        np.where(failures.speed_late > .03, "heading_and_speed", "heading"), "speed")
    failures.to_csv(dest/"failures.csv", index=False)
    curves = pd.concat([pd.read_csv(out/"models"/name/"history.csv") for name in p["experiments"]], ignore_index=True)
    curves.to_csv(dest/"training_curves.csv", index=False)
    first = []
    for (name, seed), group in curves.groupby(["experiment", "seed"]):
        reached = group[(group.joint_pass >= .90) & (group.speed_late <= .025)]
        first.append(dict(experiment=name, seed=seed, first_update=float(reached["update"].min()) if len(reached) else None,
                          reached=bool(len(reached)), endpoint="mixed-dev pass>=90% and speedMAE<=.025; censored if never"))
    pd.DataFrame(first).to_csv(dest/"development_learning_time.csv", index=False)
    rows = []
    for name in p["experiments"]:
        f = by_seed[(by_seed.condition == "slow") & (by_seed.experiment == name)]
        rows.append(dict(method=name, speed_MAE=f"{f.speed_late.mean():.5f}", heading_MAE=f"{f.heading_late.mean():.5f}",
            pass_percent=f"{100*f.joint_pass.mean():.1f}", seed_pass_range=f"{100*f.joint_pass.min():.1f}–{100*f.joint_pass.max():.1f}",
            worst_seed_speed=f"{f.speed_late.max():.5f}", achieved=f"{f.achieved_late.mean():.5f}"))
    primary = pd.DataFrame([dict(intervention=c["intervention"], reference=c["reference"],
        speed_MAE_benefit=f"{c['benefit']:.5f}", interval=f"[{c['low']:.5f}, {c['high']:.5f}]") for c in comparisons if c["primary"]])
    text = (f"# Stability study: actual independent simulation results\n\n{len(p['experiments'])} methods ×5 initialization/sampling seeds; "
            f"{p['updates']} updates each. Synthetic planar {p['legs']}-leg plant, not a balance/hardware experiment.\n\n"
            "## High demand .18 m/s, uniform tau .085 s\n\n"+table(pd.DataFrame(rows))+"\n\n")
    if len(primary):
        text += "## Four predefined continuous-error contrasts\n\nPositive benefit means lower speed MAE; 98.75% seed/base paired intervals.\n\n"+table(primary)+"\n\n"
    text += "All episode metrics, seed summaries, budget curves, failures, trajectories and sensitivity results are retained beside this report. Independent confirmation data were generated after freeze; no post-test training.\n"
    (dest/"result.md").write_text(text, encoding="utf-8")
    motor_readout(out, p)
    figures(out, frame, curves, by_seed)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def figures(out, frame, curves, by_seed):
    dest = out/"confirmation"
    names = [n for n in ("nominal_roles", "nominal_long", "covered_roles", "covered_long", "covered_ca",
                         "covered_functional_state", "covered_generic_state", "covered_functional_memory", "covered_generic_memory")
             if n in set(curves.experiment)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        mean = curves[curves.experiment == name].groupby("update")[["dev_objective", "speed_late"]].mean()
        axes[0].plot(mean.index, mean.dev_objective, label=name)
        axes[1].plot(mean.index, mean.speed_late, label=name)
    axes[0].set(xlabel="Optimizer updates per fit", ylabel="Mixed development objective", yscale="log")
    axes[1].set(xlabel="Optimizer updates per fit", ylabel="Mixed development speed MAE (m/s)")
    axes[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(dest/"learning_curves.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        part = by_seed[(by_seed.condition == "slow") & (by_seed.experiment == name)]
        axes[0].scatter([names.index(name)]*len(part), part.speed_late, s=25)
        axes[1].scatter([names.index(name)]*len(part), 100*part.joint_pass, s=25)
    for axis in axes:
        axis.set_xticks(range(len(names)), names, rotation=65, ha="right", fontsize=7)
    axes[0].set(ylabel="High/slow speed MAE per seed (m/s)")
    axes[1].set(ylabel="High/slow joint pass per seed (%)", ylim=(-3, 103))
    fig.tight_layout(); fig.savefig(dest/"seed_reliability.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        part = frame[(frame.condition == "slow") & (frame.experiment == name)].groupby("budget")
        mean = part.speed_late.mean()
        axes[0].plot(mean.index, mean, marker="o", label=name)
        conditions = ["nominal", "slow", "slower", "heterogeneous", "fault"]
        f = by_seed[by_seed.experiment == name].groupby("condition").speed_late.mean().reindex(conditions)
        axes[1].plot(range(len(conditions)), f, marker="o", label=name)
    axes[0].set(xlabel="Budget (best dev checkpoint within budget)", ylabel="Independent high/slow speed MAE (m/s)")
    axes[1].set_xticks(range(5), conditions, rotation=20)
    axes[1].set(ylabel="Independent speed MAE (m/s)")
    axes[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(dest/"budget_generalization.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    for col, condition in enumerate(("slow", "fault")):
        for name in [n for n in ("nominal_roles", "covered_roles", "covered_ca", "covered_functional_state") if n in names]:
            z = np.load(dest/f"{condition}_{name}.npz")
            t = np.arange(300)*.02
            axes[0, col].plot(t, z["body"][:, :, 3].mean(1), label=name)
            axes[1, col].plot(t, np.abs(z["error"]).mean(1), label=name)
            axes[2, col].plot(t, z["activity"][..., 1].mean((1, 2))-z["activity"][..., 0].mean((1, 2)), label=name)
        w = torch.load(dest/f"{condition}_worlds.pt", weights_only=False)
        axes[0, col].plot(t, w["speed"].numpy().mean(1), "k--", label="demand")
        axes[0, col].set(title=condition, ylabel="Actual forward speed (m/s)")
        axes[1, col].set(ylabel="Heading MAE (rad)")
        axes[2, col].set(xlabel="Time (s)", ylabel="Mean P minus S activity")
        axes[0, col].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(dest/"control_response.png", dpi=170); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "mechanism", "report"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"development": development, "mechanism": mechanism, "report": report}[args.stage](args.output)


if __name__ == "__main__":
    main()
