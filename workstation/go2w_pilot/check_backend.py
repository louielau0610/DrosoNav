"""Replay every capture frame and compare every decision with the archived ARM eager output."""
import argparse
import json
from pathlib import Path

import numpy as np

from channel_competition.go2w_shadow import Go2WShadow, warm_policy


def compare(directory, checkpoint, runtime, backend, warmup_sample):
    if warmup_sample:
        warm_policy(warmup_sample, "field-flynav-core", 0, checkpoint, runtime, backend)
    with (directory / "proposals.jsonl").open() as saved:
        expected = {r["frame_stamp_s"]: r for r in map(json.loads, saved) if r["kind"] == "proposal"}
    maximum = np.zeros(2)
    count = 0
    durations = []
    with (directory / "capture.jsonl").open() as source:
        site = json.loads(next(source))["site"]
        shadow = Go2WShadow(site, "field-flynav-core", 0, checkpoint=checkpoint, runtime=runtime, backend=backend)
        shadow.navigator.trace_activity = ()
        for frame in map(json.loads, source):
            if frame["kind"] != "frame":
                continue
            count += 1
            row = shadow.frame(frame)
            if row is None:
                continue
            ref = expected.pop(row["stamp_s"])
            error = [abs(row[key] - ref[key]) for key in ("forward_mps", "yaw_rate_rps")]
            maximum = np.maximum(maximum, error)
            durations.append(row["decision_ms"])
    if expected or not durations:
        raise ValueError("Decision times differ from the archived ARM eager replay")
    return dict(session=directory.name, frames=count, matched_decisions=len(durations), max_abs_command_error=maximum.tolist(),
                decision_median_ms=float(np.median(durations)), passed=bool(np.all(maximum < 1e-5)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--runtime")
    parser.add_argument("--backend", default="onnxruntime")
    parser.add_argument("--warmup-sample", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    results = [compare(d, args.checkpoint, args.runtime, args.backend, args.warmup_sample) for d in args.directories]
    payload = dict(reference="recorded Orin PyTorch 2.5.1 eager, intent_seed=0", backend=args.backend, sessions=results)
    args.output.write_text(json.dumps(payload,indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))
    raise SystemExit(0 if all(r["passed"] for r in results) else 1)
