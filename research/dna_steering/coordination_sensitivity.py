"""Post-test exploratory tolerance sensitivity; reads saved metrics, no new rollouts."""
import argparse
from pathlib import Path
import pandas as pd


def sensitivity(out):
    dest = out/"confirmation"
    frame = pd.read_csv(dest/"metrics.csv")
    rows = []
    for (shift, kind), part in frame.groupby(["shift", "kind"]):
        if shift not in ("servo", "combined") or kind == "allocation":
            continue
        for tolerance in (.02, .03, .04):
            rows.append(dict(shift=shift, kind=kind, speed_tolerance=tolerance,
                joint_fraction=((part.heading_late <= .15) & (part.speed_late <= tolerance)).mean()))
    pd.DataFrame(rows).to_csv(dest/"exploratory_tolerance_sensitivity.csv", index=False)
    frame[frame["shift"] == "servo"].groupby("kind").speed_late.quantile([.5, .9, 1.]).to_csv(dest/"exploratory_servo_quantiles.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    sensitivity(parser.parse_args().output)
