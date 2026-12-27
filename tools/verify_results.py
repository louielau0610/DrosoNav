"""Audit the published blind300 CSV without importing the simulation stack."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTCOMES = {
    "safe_completed": "passed",
    "collision": "collisions",
    "timeout": "timeouts",
    "boundary": "boundary",
    "fallen": "fallen",
}


def verify(rows, summary):
    """Check balanced mirrors, per-seed coverage and aggregate results."""
    suite = summary["suites"]["blind300"]
    seeds = {str(seed) for seed in summary["training_seeds"]}
    layouts = {str(seed) for seed in suite["layout_seeds"]}
    expected = {(side, seed) for side in ("L", "R") for seed in seeds}
    observed = defaultdict(set)
    outcomes = Counter()
    per_seed = Counter()
    clearances = []

    for line, row in enumerate(rows, 2):
        layout = row["layout_seed"], row["layout_pair"]
        case, _, side = row["case"].rpartition("_")
        seed = row["training_seed"]
        key = side, seed
        if layout[0] not in layouts or case != layout[1] or key not in expected:
            raise ValueError(f"Line {line}: unexpected trial {layout}, {key}")
        if key in observed[layout]:
            raise ValueError(f"Line {line}: duplicate trial {layout}, {key}")
        observed[layout].add(key)

        flags = [row[field] for field in OUTCOMES]
        if flags.count("1") != 1 or any(flag not in {"0", "1"} for flag in flags):
            raise ValueError(f"Line {line}: expected exactly one terminal outcome")
        for field, name in OUTCOMES.items():
            outcomes[name] += int(row[field])
        per_seed[seed] += int(row["safe_completed"])
        clearances.append(float(row["min_clearance_m"]))

    if len(seeds) != 5 or len(observed) != 150 or {k[0] for k in observed} != layouts:
        raise ValueError("Expected five training seeds and 150 layouts across all layout seeds")
    for layout, trials in observed.items():
        if trials != expected:
            raise ValueError(f"Missing trials for {layout}: {sorted(expected - trials)}")
    outcomes["total"] = len(clearances)
    for key, value in outcomes.items():
        if value != suite[key]:
            raise ValueError(f"{key}: counted {value}, expected {suite[key]}")
    mean_mm = 1000 * math.fsum(clearances) / len(clearances)
    if not math.isclose(mean_mm, suite["mean_clearance_mm"], abs_tol=1e-6):
        raise ValueError(f"Mean clearance mismatch: {mean_mm} mm")
    return outcomes, per_seed, mean_mm


def main():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    with (RESULTS / "blind300.csv").open(newline="", encoding="utf-8") as source:
        outcomes, per_seed, mean_mm = verify(csv.DictReader(source), summary)
    passed, total = outcomes["passed"], outcomes["total"]
    print(f"Safe passages: {passed}/{total} ({passed / total:.1%})")
    print("Passes per training seed:", dict(sorted(per_seed.items())))
    print(f"Mean minimum clearance: {mean_mm:.2f} mm")
    print("Outcomes:", dict(outcomes))


if __name__ == "__main__":
    main()
