"""Paired contact-fault penalties from saved metrics only; no new simulation."""
import argparse
import json
from pathlib import Path
import pandas as pd
from .stability_analysis import paired, interval


def readout(out):
    dest = out/"confirmation"
    p = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    f = pd.read_csv(dest/"metrics.csv")
    f = f[f.budget == p["updates"]]
    penalties, contrasts, vectors = [], [], {}
    metrics = ["fault_heading", "fault_speed", "fault_pass", "heading_late", "speed_late", "joint_pass"]
    for condition in ("fault", "recovery"):
        for name in p["experiments"]:
            for metric in metrics:
                baseline = paired(f[f.condition == "slow"], name, metric)
                delta = paired(f[f.condition == condition], name, metric)-baseline
                # Positive always means harm caused by the contact perturbation.
                if "pass" in metric:
                    delta = -delta
                vectors[condition, name, metric] = delta
                low, high = interval(delta)
                penalties.append(dict(condition=condition, experiment=name, metric=metric,
                    no_fault_baseline=float(baseline.mean()), fault_penalty=float(delta.mean()), low=low, high=high))
        for reference in [n for n in ("covered_ca", "covered_no_local", "covered_functional_state") if n in p["experiments"]]:
            for metric in metrics:
                benefit = vectors[condition, reference, metric]-vectors[condition, "covered_roles", metric]
                low, high = interval(benefit)
                contrasts.append(dict(condition=condition, intervention="covered_roles", reference=reference,
                    metric=metric, penalty_reduction=float(benefit.mean()), low=low, high=high))
    pd.DataFrame(penalties).to_csv(dest/"fault_penalties.csv", index=False)
    pd.DataFrame(contrasts).to_csv(dest/"fault_penalty_comparisons.csv", index=False)
    (dest/"fault_readout_note.json").write_text(json.dumps(dict(
        classification="paired descriptive readout; quadruped added after test, hexapod before test",
        new_simulations=0, training_updates=0,
        purpose="separate contact-induced harm from normal turn/speed settling in the same time window",
        interval="95% seed/base paired; descriptive"), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    readout(parser.parse_args().output)
