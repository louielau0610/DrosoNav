"""Compare deployed v37 inference with reference commands on the first hardware capture."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from channel_competition.go2w_shadow import Go2WShadow


def verify_region(reference, *, with_errors=False):
    clips = json.loads(reference.read_text(encoding="utf-8"))
    count = 0
    max_error = np.zeros(2)
    for clip in clips:
        shadow = Go2WShadow(clip["site"], "field-v37-region", clip["seed"])
        rows = [shadow.frame(frame) for frame in clip["frames"]]
        decisions = [[r["forward_mps"], r["yaw_rate_rps"]] for r in rows if r is not None]
        np.testing.assert_allclose(decisions, clip["commands"], atol=1e-4, rtol=0)
        max_error = np.maximum(max_error, np.abs(np.asarray(decisions) - clip["commands"]).max(axis=0))
        count += len(decisions)
    return (count, max_error.tolist()) if with_errors else count


def verify(directory):
    expected = json.loads((directory / "expected.json").read_text())
    rows, durations = [], []
    with (directory / "frames.jsonl").open() as source:
        site = json.loads(next(source))["site"]
        shadow = Go2WShadow(site, "field-v37", 0)
        for line in source:
            begin = perf_counter()
            row = shadow.frame(json.loads(line))
            if row:
                durations.append(1000 * (perf_counter() - begin))
                rows.append(
                    [row["stamp_s"], row["forward_mps"], row["yaw_rate_rps"], row["route"]["status"]]
                )
    if [(r[0], r[3]) for r in expected] != [(r[0], r[3]) for r in rows]:
        raise ValueError("Different decision times or route phases")
    actual = np.array([r[1:3] for r in rows])
    reference = np.array([r[1:3] for r in expected])
    np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=0)
    result = dict(
        profile=shadow.profile,
        architecture=shadow.navigator.model.architecture,
        box_motion=shadow.box_motion,
        decisions=len(rows),
        max_abs_forward_yaw_error=np.max(abs(actual - reference), axis=0).tolist(),
        p95_frame_compute_ms=float(np.percentile(durations, 95)),
    )
    reference = directory / "region_reference.json"
    if reference.is_file():
        result["region_clip_decisions"], result["region_max_abs_forward_yaw_error"] = verify_region(reference, with_errors=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory)))
