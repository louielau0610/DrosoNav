"""Post-test descriptive motor readout from saved traces; no new simulations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def readout(out):
    dest = out/"confirmation"
    metrics = pd.read_csv(dest/"metrics.csv")
    rows = []
    for kind in ("roles", "generic", "no_local", "ca", "functional_state"):
        for condition in ("speed0.18_tau0.045", "speed0.18_tau0.085", "matched_slow"):
            trace = np.load(dest/f"{condition}_{kind}.npz")
            for j, seed in enumerate(range(501, 506)):
                selected = slice(j*60, (j+1)*60)
                activity = trace["activity"][225:, selected]
                part = metrics[(metrics.kind == kind) & (metrics.condition == condition) & (metrics.seed == seed)]
                rows.append(dict(kind=kind, seed=seed, condition=condition,
                    short_mean=float(activity[..., 0].mean()), extend_mean=float(activity[..., 1].mean()),
                    command_range_m=float(np.ptp(trace["action"][225:, selected], axis=0).mean()),
                    realized_range_m=float(np.ptp(trace["q"][225:, selected], axis=0).mean()),
                    achieved_speed=float(trace["body"][225:, selected, 3].mean()),
                    joint_pass=float(part.joint_pass.mean())))
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/"posttest_motor_readout.csv", index=False)
    keys = ["short_mean", "extend_mean", "command_range_m", "realized_range_m", "achieved_speed", "joint_pass"]
    nominal = frame[frame.condition == "speed0.18_tau0.045"].set_index(["kind", "seed"])[keys]
    slow = frame[frame.condition == "speed0.18_tau0.085"].set_index(["kind", "seed"])[keys]
    (slow-nominal).to_csv(dest/"posttest_slow_minus_nominal_readout.csv")
    (dest/"posttest_readout_note.json").write_text(json.dumps(dict(
        classification="post-test descriptive readout, not a preregistered endpoint",
        simulations=0, optimizer_updates=0,
        interpretation="command/realized foot peak-to-peak range over final1.5s; correlation is not causal mediation"), indent=2), encoding="utf-8")
    print(frame[frame.kind == "roles"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    readout(parser.parse_args().output)
