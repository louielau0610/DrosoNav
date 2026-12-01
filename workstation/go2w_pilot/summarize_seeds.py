"""Append paired offline results for the five final weights to the locked s101 scan."""

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(directory):
    primary = directory / "go2w_v22_sensitivity.json"
    scan = json.loads(primary.read_text(encoding="utf-8"))
    scans = {101: scan}
    for seed in (202, 303, 404, 505):
        path = directory / "offline_seeds" / f"s{seed}" / primary.name
        scans[seed] = json.loads(path.read_text(encoding="utf-8"))
    for seed, entry in scans.items():
        if (entry["training_seeds"] != [seed] or entry["total_episodes"] != 275 or
            entry["conditions"].keys() != scan["conditions"].keys()):
            raise ValueError(f"Incomplete or mismatched scan for s{seed}")
    pooled = {}
    for key in scan["conditions"]:
        conditions = [entry["conditions"][key] for entry in scans.values()]
        counts = Counter()
        for condition in conditions:
            counts.update(condition["outcomes"])
        pooled[key] = dict(n=sum(c["n"] for c in conditions), passed=sum(c["passed"] for c in conditions),
                           passed_by_seed={s: scans[s]["conditions"][key]["passed"] for s in scans}, outcomes=counts)
    scan["five_seed_offline"] = dict(training_seeds=list(scans), total_episodes=sum(c["n"] for c in pooled.values()),
                                     conditions=pooled, hardware_checkpoint=scan["checkpoint"])
    primary.write_text(json.dumps(scan, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
