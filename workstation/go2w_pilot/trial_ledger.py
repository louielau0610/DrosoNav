"""Record each explicitly authorized formal start and its operator-adjudicated outcome."""
import argparse
import json
from pathlib import Path
from time import time


OUTCOMES = ("safe_pass", "operator_takeover", "human_estop", "contact", "timeout", "sensor_drop", "outside_field")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record_new(path, payload):
    with path.open("x", encoding="utf-8") as dest:
        json.dump(payload, dest, indent=2, ensure_ascii=False, allow_nan=False)
        dest.write("\n")


def ledger(root):
    plan = read(root / "protocol.json")
    trials = []
    for group in plan["scenarios"]:
        for folder in sorted((root / group["scenario"]).glob("*/started.json")):
            item = read(folder)
            outcome = folder.with_name("outcome.json")
            trials.append(dict(**item, outcome=read(outcome) if outcome.exists() else None))
    trials.sort(key=lambda t: t["sequence"])
    return dict(total_started=len(trials), pending_adjudication=sum(t["outcome"] is None for t in trials),
                trials=trials)


def begin(root, trial_id, authorization):
    current = ledger(root)
    if current["pending_adjudication"]:
        raise ValueError("Finalize the preceding formal trial before the next start")
    planned = [(g["scenario"], t) for g in read(root/"protocol.json")["scenarios"] for t in g["trial_ids"]]
    if current["total_started"] >= len(planned):
        raise ValueError("All scheduled trials have started")
    scenario, expected = planned[current["total_started"]]
    if trial_id != expected or not authorization.strip():
        raise ValueError(f"Next formal trial is {expected}; supply the operator's individual authorization")
    folder = root/scenario/trial_id
    site = read(folder/"site.json")
    if site["trial_id"] != trial_id or site["scenario"] != scenario:
        raise ValueError("Site and trial ID differ")
    if not all((folder/name).stat().st_size for name in ("capture.jsonl","proposals.jsonl")):
        raise ValueError("Live capture and proposal logs must be open")
    record_new(folder/"started.json", dict(sequence=current["total_started"]+1, scenario=scenario, trial_id=trial_id,
               formal_start_host_s=time(), operator_authorization=authorization))


def finish(root, trial_id, outcome, reason, hardware_estop):
    trial = next((t for t in ledger(root)["trials"] if t["trial_id"] == trial_id), None)
    if not trial or not reason.strip():
        raise ValueError("Supply a formally started trial and its observed outcome or failure root cause")
    record_new(root/trial["scenario"]/trial_id/"outcome.json",
               dict(trial_id=trial_id, outcome=outcome, reason=reason, hardware_estop=hardware_estop,
                    adjudicated_host_s=time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("show")
    start = sub.add_parser("begin")
    start.add_argument("trial_id")
    start.add_argument("--authorization", required=True)
    end = sub.add_parser("outcome")
    end.add_argument("trial_id")
    end.add_argument("outcome", choices=OUTCOMES)
    end.add_argument("--reason", required=True)
    end.add_argument("--hardware-estop", choices=("pressed","not_pressed","unknown"), required=True)
    args = parser.parse_args()
    if args.action == "begin":
        begin(args.root, args.trial_id, args.authorization)
    elif args.action == "outcome":
        finish(args.root, args.trial_id, args.outcome, args.reason, args.hardware_estop)
    print(json.dumps(ledger(args.root), ensure_ascii=False, indent=2))
