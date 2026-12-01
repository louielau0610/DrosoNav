"""Summarize all stationary capture frames, policy decisions and input continuity."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def dist(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), **dict(zip(("median", "p95", "p99", "max"), np.percentile(values,[50,95,99,100]).tolist())))


def summarize(directories):
    ready, decision, end_to_end, sessions = [], [], [], []
    for d in directories:
        capture, replay = records(d/"capture.jsonl"), records(d/"proposals.jsonl")
        frames = [r for r in capture if r["kind"] == "frame"]
        proposals = [r for r in replay if r["kind"] == "proposal"]
        by_stamp = {r["stamp_s"]: r for r in frames}
        excess = []
        for index, row in enumerate(proposals):
            frame = by_stamp[row["frame_stamp_s"]]
            age = 1000 * (row["stamp_s"]-frame["cloud_start_s"])
            if not 0 <= age <= 300:
                excess.append(dict(index=index, frame_stamp_s=frame["stamp_s"], end_to_end_ms=age))
            decision.append(row["decision_ms"])
            end_to_end.append(age)
        ready.extend(1000*(r["capture_ready_s"]-r["cloud_start_s"]) for r in frames)
        measured_s = proposals[-1]["cloud_start_s"]-proposals[0]["cloud_start_s"] if proposals else 0
        input_path = d/"input_summary.json"
        input_stats = json.loads(input_path.read_text()) if input_path.is_file() else None
        drops = Counter(r["reason"] for r in capture if r["kind"] == "drop")
        invalid = [r for r in replay if r["kind"] == "invalid_session"]
        log = (d/"shadow.log").read_text(encoding="utf-8").splitlines()
        eof = json.loads(log[-1]) if log and log[-1].startswith('{"frames":') else {}
        complete = eof == dict(frames=len(frames),proposals=len(proposals),drops=sum(drops.values()))
        missing = sum(g["inferred_missing"] for g in input_stats["scan_gaps"]) if input_stats else None
        gaps = np.diff([f["cloud_s"] for f in frames])
        session = dict(session=d.name,capture_frames=len(frames),proposals=len(proposals),
                       proposal_span_s=measured_s,drop_reasons=drops,invalid_sessions=invalid,
                       received_to_eof=complete,exceedances=excess,input=input_stats,
                       inferred_missing_scans=missing,cloud_interruptions_over_0_30_s=int(np.sum(gaps>.30)),
                       cloud_interruptions_over_0_40_s=int(np.sum(gaps>.40)),
                       max_valid_scan_interval_s=float(np.max(gaps)) if len(gaps) else None,
                       warmup_ticks=replay[0].get("warmup_ticks",0),backend=replay[0].get("runtime_backend"),
                       policy_affinity=replay[0].get("policy_affinity"),first_decision_ms=proposals[0]["decision_ms"] if proposals else None,
                       first_end_to_end_ms=proposals[0]["end_to_end_ms"] if proposals else None)
        invalid_clock = any(e["end_to_end_ms"] < 0 for e in excess)
        session["zero_faults"] = bool(input_stats and complete and not (invalid_clock or drops or invalid or missing or
                                    input_stats["drops_before_alignment"] or session["cloud_interruptions_over_0_40_s"]))
        sessions.append(session)
    return dict(capture_ready_age_ms=dist(ready),decision_ms=dist(decision),end_to_end_ms=dist(end_to_end),
                capture_drops=sum(sum(s["drop_reasons"].values()) for s in sessions),
                over_300_ms=sum(sum(e["end_to_end_ms"]>300 for e in s["exceedances"]) for s in sessions),
                sessions=sessions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("directories",nargs="+",type=Path)
    args = parser.parse_args()
    result = summarize(args.directories)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "sessions"}))
