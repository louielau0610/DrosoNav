"""Matched-state decomposition of task-demand action changes; no closed-loop rerun."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .primitive_core import Config, Plant, build, decode, make_worlds, select_worlds


def attribute(out):
    torch.set_num_threads(1)
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    c = Config(**frozen["config"])
    w = select_worlds(make_worlds(frozen["test_ood_seed"]+200, 8, config=c), list(range(8)))
    w["speed"][:] = .14
    rows = []
    for entry in frozen["models"]:
        if entry["kind"] not in ("no_filter", "roles_only", "recruit"):
            continue
        model = build(entry["kind"], entry["seed"], c)
        model.load_state_dict(torch.load(out/f"{entry['name']}_selected.pt", weights_only=True))
        plant = Plant(w, c); model.reset(8)
        event = np.ceil((np.array(w["event"])+.2)/c.dt).astype(int)
        with torch.no_grad():
            for i in range(int(max(event))+1):
                g, local = plant.observe(i)
                selected = np.flatnonzero(event == i)
                if len(selected):
                    queries = []
                    for speed in (.18, .06):
                        candidate = copy.deepcopy(model)
                        altered = g.clone(); altered[:, 5] = speed/.2; altered[:, 6] = speed/.2-g[:, 2]
                        action = candidate((altered, local))
                        base = (c.amplitude*torch.sigmoid(candidate.base_logit).expand(8, 1) if entry["kind"] == "roles_only" else
                            c.amplitude*torch.sigmoid(candidate.common(torch.stack([altered[:, 2], altered[:, 5], altered[:, 6], 1-altered[:, 1]], -1))))
                        queries.append((action, base, candidate.activity))
                    high, low = queries
                    high_base_low_rates = decode(high[1], low[2][..., 0], low[2][..., 1], local[..., 4], c)
                    low_base_high_rates = decode(low[1], high[2][..., 0], high[2][..., 1], local[..., 4], c)
                    delta = low[0]-high[0]
                    delta_base = .5*(low[0]-high_base_low_rates+low_base_high_rates-high[0])
                    delta_rates = delta-delta_base
                    for j in selected:
                        norm = float(delta[j].square().sum())
                        rows.append(dict(kind=entry["kind"], seed=entry["seed"], scenario_id=w["ids"][j],
                            delta_base_amplitude=float(low[1][j, 0]-high[1][j, 0]),
                            delta_mean_short=float((low[2][j, :, 0]-high[2][j, :, 0]).mean()),
                            delta_mean_extend=float((low[2][j, :, 1]-high[2][j, :, 1]).mean()),
                            action_change_norm=float(delta[j].norm()),
                            base_projection=float((delta_base[j]*delta[j]).sum())/norm if norm > 1e-16 else None,
                            rate_projection=float((delta_rates[j]*delta[j]).sum())/norm if norm > 1e-16 else None))
                plant.step(model((g, local)), i)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"demand_attribution.csv", index=False)
    print(frame.groupby("kind").mean(numeric_only=True).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    attribute(parser.parse_args().output)
