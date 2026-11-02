"""Eight privileged four-leg feasibility samples, never an online comparator."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .coordination_core import TrajectoryOracle
from .replication_core import subset, metrics
from .stability_core import pool, rollout
from .stability_run import save


def feasibility(out, updates=120):
    torch.set_num_threads(1)
    dest = out/"feasibility"; dest.mkdir(exist_ok=False)
    base = pool(347001, legs=4)
    indices = [next(j for j, task in enumerate(base["tasks"]) if task == (a, .18, timing))
               for a in (-1., -.6, .6, 1.) for timing in (0, 2)]
    w = subset(base, indices)
    w["available"][:] = 1.; w["motor_tau"][:] = .085; w["speed"][:] = .18
    for j in range(4, 8):
        w["available"][130:, j, j-4] = 0.
    torch.save(w, dest/"worlds.pt")
    model = TrajectoryOracle(8)
    model.logits = torch.nn.Parameter(torch.zeros(31, 8, 4, 2))
    model.nseeds = 1
    optimizer = torch.optim.Adam(model.parameters(), lr=.08)
    best, history = float("inf"), []
    for step in range(updates+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            rollout(model, w, backward=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
        if step % 20 == 0:
            with torch.no_grad():
                score, trace = rollout(model, w, collect=True)
            f = pd.DataFrame(metrics(trace, w, [0]))
            history.append(dict(update=step, objective=float(score[0]), pass_rate=float(f.joint_pass.mean())))
            if score[0] < best:
                best = float(score[0]); torch.save(model.state_dict(), dest/"selected.pt")
            print(f"four-leg oracle {step}: pass={f.joint_pass.mean():.3f}", flush=True)
    model.load_state_dict(torch.load(dest/"selected.pt", weights_only=True))
    with torch.no_grad():
        _, trace = rollout(model, w, collect=True)
    f = pd.DataFrame(metrics(trace, w, [0]))
    f.to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(history).to_csv(dest/"history.csv", index=False)
    np.savez_compressed(dest/"trace.npz", **trace)
    save(dest/"status.json", dict(updates=updates, samples=8, all_demonstrated=bool(f.joint_pass.all()),
         privileged_future_actions=True, meaning="only these eight samples; not an online baseline or universal bound"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    feasibility(parser.parse_args().output)
