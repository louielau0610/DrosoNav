"""Frozen-policy demand interventions and read-only stage-one figures/report."""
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
from .primitive_core import Config, Plant, decode
from .coordination_core import BASE, worlds, subset, build, rollout, metrics
from .coordination_run import save


class AsCA(torch.nn.Module):
    """Exact ordinary functional-coordinate reexpression, with the same fitted weights."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def reset(self, n):
        self.model.reset(n)

    def forward(self, obs):
        self.model(obs)
        self.activity = self.model.activity
        center = -BASE*self.activity[..., 0]
        amplitude = BASE+center+.04*self.activity[..., 1]
        return center+amplitude*obs[1][..., 4]


def diagnostic(out):
    torch.set_num_threads(1)
    dest = out/"demand_diagnostic"
    dest.mkdir(exist_ok=False)
    frozen = json.loads((out/"comparison_frozen.json").read_text(encoding="utf-8"))
    w = subset(worlds(224801), [9, 12, 18, 21, 27, 30, 36, 39])
    w["speed"][:] = .12
    events = [int(np.flatnonzero(w["target"][:, j].numpy())[0])+10 for j in range(8)]
    torch.save(w, dest/"worlds.pt")
    rows, queries = [], []
    for entry in frozen["entries"]:
        model = build(entry["kind"], entry["seed"])
        model.load_state_dict(torch.load(out/"comparison"/entry["name"]/"selected.pt", weights_only=True))
        plant = Plant(w, Config()); model.reset(8)
        with torch.no_grad():
            for i in range(max(events)+1):
                g, local = plant.observe(i)
                selected = [j for j, event in enumerate(events) if event == i]
                if selected:
                    answers = []
                    for demand in (.06, .18):
                        candidate = copy.deepcopy(model)
                        altered = g.clone()
                        altered[:, 5] = demand/.2
                        altered[:, 6] = demand/.2-g[:, 2]
                        action = candidate((altered, local))
                        short, extend = candidate.activity.unbind(-1)
                        actions = [decode(BASE, torch.zeros_like(short), torch.zeros_like(extend), local[..., 4], Config()),
                                   decode(BASE, short, torch.zeros_like(extend), local[..., 4], Config()),
                                   decode(BASE, torch.zeros_like(short), extend, local[..., 4], Config()), action]
                        forces = []
                        for command in actions:
                            counterfactual = copy.deepcopy(plant)
                            counterfactual.step(command, i)
                            fx = counterfactual.force[..., 0].sum(1)
                            torque = ((counterfactual.x+plant.q)*counterfactual.force[..., 1]
                                      -counterfactual.y*counterfactual.force[..., 0]).sum(1)
                            forces.append(torch.stack([fx, torque], -1))
                        effect_s = .5*(forces[1]-forces[0]+forces[3]-forces[2])
                        effect_p = .5*(forces[2]-forces[0]+forces[3]-forces[1])
                        answers.append(action)
                        for j in selected:
                            sign = np.sign(float(g[j, 0]))
                            queries.append(dict(kind=entry["kind"], seed=entry["seed"], scenario_id=w["ids"][j],
                                demand=demand, mean_short=float(short[j].mean()), mean_extend=float(extend[j].mean()),
                                short_bias=float((short[j, :3].mean()-short[j, 3:].mean())*sign),
                                extend_bias=float((extend[j, 3:].mean()-extend[j, :3].mean())*sign),
                                short_force=float(effect_s[j, 0]), extend_force=float(effect_p[j, 0]),
                                short_torque=float(effect_s[j, 1]), extend_torque=float(effect_p[j, 1]),
                                action_norm=float(action[j].norm())))
                    for j in selected:
                        for row in queries[-2*len(selected):]:
                            if row["scenario_id"] == w["ids"][j]:
                                row["paired_action_change"] = float((answers[1][j]-answers[0][j]).norm())
                plant.step(model((g, local)), i)
            for demand in (.06, .18):
                paired = dict(w); paired["speed"] = w["speed"].clone()
                for j, event in enumerate(events):
                    paired["speed"][event:, j] = demand
                paired["tasks"] = [(task[0], demand, task[2]) for task in w["tasks"]]
                _, trace = rollout(model, paired, frozen["objective"], collect=True)
                for row in metrics(trace, paired):
                    row.update(kind=entry["kind"], seed=entry["seed"], demand=demand)
                    rows.append(row)
                np.savez_compressed(dest/f"{demand}_{entry['name']}.npz", **trace)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(queries).to_csv(dest/"matched_queries.csv", index=False)
    pd.DataFrame(rows).groupby(["kind", "demand"]).mean(numeric_only=True).to_csv(dest/"summary.csv")
    save(dest/"protocol.json", dict(seed=224801, independent_worlds=8, episodes=len(rows),
        queries=len(queries), weights_frozen=True, classification="exploratory after main protocol, before observing test results",
        matching="identical physical state and activity history within each fitted policy; prefixes may differ between policies",
        effects="symmetric one-step contact wrench decomposition relative to S=P=0; not global causal mediation"))
    print(pd.DataFrame(rows).groupby(["kind", "demand"])[["achieved_late", "heading_late", "speed_late"]].mean().to_string())


def equivalence(out):
    torch.set_num_threads(1)
    frozen = json.loads((out/"comparison_frozen.json").read_text(encoding="utf-8"))
    all_worlds = torch.load(out/"confirmation"/"id_worlds.pt", weights_only=False)
    index = next(j for j, task in enumerate(all_worlds["tasks"]) if task[0] != 0.)
    w = subset(all_worlds, [index])  # one prespecified replay is enough for this algebraic identity
    rows = []
    for entry in [e for e in frozen["entries"] if e["kind"] == "roles"][:1]:
        model = build("roles", entry["seed"])
        model.load_state_dict(torch.load(out/"comparison"/entry["name"]/"selected.pt", weights_only=True))
        with torch.no_grad():
            _, trace = rollout(AsCA(model), w, frozen["objective"], collect=True)
        original = np.load(out/"confirmation"/f"id_{entry['name']}.npz")
        rows.append(dict(seed=entry["seed"], worlds=len(w["ids"]),
            world_index=index,
            max_action_difference=float(np.abs(trace["action"]-original["action"][:, index:index+1]).max()),
            max_body_difference=float(np.abs(trace["body"]-original["body"][:, index:index+1]).max())))
    save(out/"functional_coordinate_replay.json", dict(rows=rows, independently_fitted=False,
        explanation="identical weights and functional inputs, ordinary C/A decoder; exact algebraic equivalence up to float rounding"))
    print(rows)


def report(out):
    dest = out/"confirmation"
    df = pd.read_csv(dest/"metrics.csv")
    entries = json.loads((out/"comparison_frozen.json").read_text(encoding="utf-8"))["entries"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for kind in dict.fromkeys(e["kind"] for e in entries):
        curves = [pd.read_csv(out/"comparison"/e["name"]/"history.csv").set_index("update").normalized_dev
                  for e in entries if e["kind"] == kind]
        curve = pd.concat(curves, axis=1).mean(axis=1)
        axes[0].plot(curve.index, curve.values, label=kind)
        points = df[(df.kind == kind) & (df["shift"] == "id")].groupby("demand_speed").achieved_late.mean()
        axes[1].plot(points.index, points.values, "o-", label=kind)
        rates = df[df.kind == kind].groupby("shift").joint_pass.mean()
        axes[2].plot(rates.index, rates.values, "o-", label=kind)
    axes[0].set(xlabel="Optimizer updates", ylabel="Normalized dev objective", yscale="log")
    axes[1].plot([.06, .18], [.06, .18], "k--")
    axes[1].set(xlabel="Requested speed (m/s)", ylabel="Late achieved speed (m/s)")
    axes[2].set(ylabel="Joint late-tolerance fraction", ylim=(0, 1))
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(dest/"coordination_results.png", dpi=170); plt.close(fig)
    df.groupby(["shift", "kind", "demand_speed"])[["joint_pass", "heading_late", "speed_late", "achieved_late", "work_J"]].mean().to_csv(dest/"by_speed.csv")
    df.groupby(["shift", "kind", "seed"])[["joint_pass", "heading_late", "speed_late", "work_J"]].mean().to_csv(dest/"by_seed.csv")
    df.groupby(["shift", "kind", "family"])[["joint_pass", "heading_late", "speed_late", "achieved_late"]].mean().to_csv(dest/"by_timing.csv")
    df.groupby(["shift", "kind", "angle", "demand_speed"])[["joint_pass", "heading_late", "speed_late", "achieved_late"]].mean().to_csv(dest/"by_target.csv")
    learning = []
    for entry in entries:
        history = pd.read_csv(out/"comparison"/entry["name"]/"history.csv")
        for row in history[history["update"].isin([60, 120, 240, 480, 960])].itertuples():
            learning.append(dict(kind=entry["kind"], seed=entry["seed"], update=row.update,
                                 normalized_dev=row.normalized_dev, joint_pass=row.joint_pass))
    pd.DataFrame(learning).to_csv(dest/"learning_budgets.csv", index=False)
    pilot = json.loads((out/"objective_frozen.json").read_text(encoding="utf-8"))
    pilot_rows = []
    for entry in pilot["entries"]:
        frame = pd.read_csv(out/"objective_development"/entry["name"]/"selected_dev.csv")
        pilot_rows.append(dict(kind=entry["kind"], objective=entry["objective"],
            normalized_dev=entry["normalized_dev"], joint_pass=frame.joint_pass.mean(),
            heading_late=frame.heading_late.mean(), speed_late=frame.speed_late.mean()))
    pd.DataFrame(pilot_rows).to_csv(out/"objective_development"/"summary.csv", index=False)
    comparisons = []
    for shift, part in df.groupby("shift"):
        for reference in ("generic", "ca", "central", "allocation"):
            for metric in ("joint_pass", "heading_late", "speed_late"):
                left = part[part.kind == "roles"].pivot(index="scenario_id", columns="seed", values=metric).to_numpy(dtype=float)
                right = part[part.kind == reference].pivot(index="scenario_id", columns="seed", values=metric).to_numpy(dtype=float)
                delta = left-right
                rng = np.random.default_rng(224901)
                draws = []
                for _ in range(2000):
                    draws.append(delta[np.ix_(rng.integers(len(delta), size=len(delta)), rng.integers(2, size=2))].mean())
                low, high = np.quantile(draws, [.025, .975])
                comparisons.append(dict(shift=shift, reference=reference, metric=metric,
                    delta_roles_minus_reference=float(delta.mean()), low=float(low), high=float(high),
                    meaning="descriptive two-fitted-seed/world resampling; no multiplicity correction"))
    pd.DataFrame(comparisons).to_csv(dest/"paired.csv", index=False)
    summary = df.groupby(["shift", "kind"])[["joint_pass", "heading_late", "speed_late", "work_J"]].mean().reset_index()
    table = ["| Shift | Method | Joint late fraction | Heading MAE rad | Speed MAE m/s | Work proxy J |",
             "|---|---|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        table.append(f"| {row.shift} | {row.kind} | {row.joint_pass:.4f} | {row.heading_late:.5f} | {row.speed_late:.5f} | {row.work_J:.4f} |")
    status = json.loads((out/"training_status.json").read_text(encoding="utf-8"))
    objective = json.loads((out/"objective_frozen.json").read_text(encoding="utf-8"))
    oracle = json.loads((out/"reachability"/"status.json").read_text(encoding="utf-8"))
    lines = ["# Coordination stage one: actual synthetic results", "", "2026-11-02. Reduced planar mechanics; not hardware or 3-D balance validation.", "",
        f"Reachability: {oracle['joint_pass']:.1%} of 15 sampled targets, {oracle['attempted_updates']} privileged trajectory updates. This is constructive sample evidence, not universal reachability.",
        f"Objective selected on new development data: {objective['objective']}; development means {objective['development_means']}.",
        f"Comparison: {len(entries)} retained model labels, {sum(e.get('executed_optimizer_updates', e['updates']) for e in entries)} actually executed updates, {len(df)} test episodes, {df.scenario_id.nunique()} independent worlds.",
        f"Neural-network development plateau rule satisfied: {status['budget_sufficient_for_plateau']}. Allocation remains a restricted 240-update reference. The pre-test budget amendment is documented in execution_amendments.md; this rule is not proof of global convergence.", "",
        "Primary endpoint: final 1.5 s heading MAE <= .15 rad AND speed MAE <= .03 m/s. Full episode metrics, achieved speed and work are retained.", "",
        *table, "", "![Learning, achieved speed and joint tolerances](coordination_results.png)", "",
        "See interpretation.md for scientific judgment. summary.csv/metrics.csv contain raw-unit results; by_speed.csv and by_seed.csv retain demand and fitted-seed variation; paired.csv is descriptive two-seed/world resampling, without multiplicity correction.", "",
        "The four-gain allocator starts identically in both seed labels: its two fits are deterministic replications, not independent randomized initializations. It uses a nominal linear force approximation and 12 projected-gradient iterations, not exact QP or MPC.", "",
        "Functional-coordinate replay reuses roles weights; it is not another fit. Demand interventions use 8 separate worlds and are not merged into the main independent test count.", ""]
    (dest/"result.md").write_text("\n".join(lines), encoding="utf-8")
    print(df.groupby(["shift", "kind"])[["joint_pass", "heading_late", "speed_late", "work_J"]].mean().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["diagnostic", "equivalence", "report"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    globals()[args.stage](args.output)
