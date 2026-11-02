"""Frozen-policy task-demand interventions. New diagnostic worlds; no optimization."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .primitive_core import Config, Plant, build, make_worlds, select_worlds, rollout
from .primitive_run import metrics, save


def probe(out):
    torch.set_num_threads(1)
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    c = Config(**frozen["config"])
    dest = out/"demand_diagnostic"
    dest.mkdir(exist_ok=False)
    diagnostic_seed = frozen["test_ood_seed"]+200
    w = select_worlds(make_worlds(diagnostic_seed, 8, config=c), list(range(8)))
    # All worlds retain their physical state/noise/heading task; only speed demand differs.
    w["speed"][:] = .14
    methods = ["recruit", "no_filter", "generic_local", "central", "fixed_mix", "no_short", "no_extend", "roles_only", "generic_roles"]
    entries = [e for e in frozen["models"] if e["kind"] in methods]
    save(dest/"protocol.json", dict(seed=diagnostic_seed, independent_worlds=8, methods=methods,
        frozen_models=True, training_updates=0, classification="post-test exploratory mechanism diagnostic",
        intervention="same observation/history: requested speed .18 versus .06 m/s",
        closed_loop="paired complete episodes with speed changed at heading event"))
    torch.save(w, dest/"base_worlds.pt")
    rows, probes = [], []
    for entry in entries:
        model = build(entry["kind"], entry["seed"], c)
        model.load_state_dict(torch.load(out/f"{entry['name']}_selected.pt", weights_only=True))
        # Identical prefix per pair; probe 0.2 s after the heading event.
        plant = Plant(w, c)
        model.reset(8)
        probe_steps = np.ceil((np.array(w["event"])+.2)/c.dt).astype(int)
        with torch.no_grad():
            for i in range(int(probe_steps.max())+1):
                g, local = plant.observe(i)
                selected = np.flatnonzero(probe_steps == i)
                if len(selected):
                    for demand, speed in [("cruise", .18), ("slow", .06)]:
                        variant = copy.deepcopy(model)
                        altered = g.clone()
                        altered[:, 5] = speed/.2
                        altered[:, 6] = speed/.2-g[:, 2]
                        targets = variant((altered, local))
                        base = (c.amplitude*torch.sigmoid(variant.base_logit).expand(8) if entry["kind"] in ("roles_only", "generic_roles") else
                            c.amplitude*torch.sigmoid(variant.common(torch.stack([
                            altered[:, 2], altered[:, 5], altered[:, 6], 1-altered[:, 1]], -1))).squeeze(-1))
                        for j in selected:
                            sign = 1 if float(g[j, 0]) >= 0 else -1
                            a = variant.activity[j].numpy()
                            short_bias = sign*(a[:3, 0].mean()-a[3:, 0].mean())
                            extend_bias = sign*(a[3:, 1].mean()-a[:3, 1].mean())
                            short_effect = float(2*base[j])*short_bias
                            extend_effect = 2*c.extension*extend_bias
                            probes.append(dict(kind=entry["kind"], seed=entry["seed"], scenario_id=w["ids"][j],
                                demand=demand, same_prefix_step=i, base_amplitude=float(base[j]),
                                short_bias=float(short_bias), extend_bias=float(extend_bias),
                                mean_short=float(a[:, 0].mean()), mean_extend=float(a[:, 1].mean()),
                                short_stride_effect=float(short_effect), extend_stride_effect=float(extend_effect),
                                short_fraction=float(abs(short_effect)/(abs(short_effect)+abs(extend_effect)+1e-8)),
                                target_norm=float(torch.linalg.vector_norm(targets[j]))))
                plant.step(model((g, local)), i)
        for demand, speed in [("cruise", .18), ("slow", .06)]:
            paired = dict(w)
            paired["speed"] = w["speed"].clone()
            for j, event in enumerate(w["event"]):
                paired["speed"][int(np.ceil(event/c.dt)):, j] = speed
            with torch.no_grad():
                _, trace = rollout(model, paired, c, collect=True)
            new_rows = metrics(trace, paired, entry["name"], entry["kind"], entry["seed"], c)
            for row in new_rows:
                row["demand"] = demand
            rows.extend(new_rows)
            np.savez_compressed(dest/f"{demand}_{entry['name']}.npz", **trace)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(probes).to_csv(dest/"matched_state_probes.csv", index=False)
    summary = pd.DataFrame(rows).groupby(["kind", "demand"])[["heading_MAE", "speed_MAE", "servo_work_J", "progress_m"]].mean()
    summary.to_csv(dest/"summary.csv")
    grouped = pd.DataFrame(probes).groupby(["kind", "demand"])[["base_amplitude", "short_bias", "extend_bias", "short_fraction"]].mean()
    grouped.to_csv(dest/"probe_summary.csv")
    save(dest/"counts.json", dict(closed_loop_episodes=len(rows), matched_state_queries=len(probes),
                                independent_base_worlds=8, optimizer_updates=0))
    print(grouped.to_string())
    print(summary.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    probe(p.parse_args().output)
