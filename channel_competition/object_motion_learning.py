"""Small paired Go2 policy search for track-specific motion braking."""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_learning import read
from channel_competition.object_motion import FlyObjectMotionNetwork, FlyObjectTurnNetwork
from channel_competition.object_motion_replay import RUN, WINDOWS, replay
from channel_competition.restart_learning import compact
from channel_competition.restart_replay import INDEX, MODELS, REPORT
from channel_competition.retention_learning import PARENTS, courses, save_student, simulate
from common.experiment import save_json


def calibration(folder, approach_floor):
    index = read(INDEX)["cases"]
    with np.load(folder/"signals.npz") as archive:
        prefix = index["new_crossing"]["v21"]["prefix"]
        near = archive[prefix+"local_near"] > approach_floor
        low = float(archive[prefix+"local_contrast"][near].max())
        positive = []
        for case in ("recovered_26p2", "missed_22p2"):
            actor, onset = WINDOWS[case]
            record = index[case]["v21"]
            prefix = record["prefix"]
            t = archive[prefix+"times"]
            window = (t >= onset) & (t < onset+1.5)
            near = archive[prefix+"local_near"] > approach_floor
            target = archive[prefix+"slot_label"] == record["object_names"].index(actor)
            positive.extend(archive[prefix+"local_contrast"][window[:,None] & near & target])
    high = float(np.quantile(positive, .1))
    if low >= high:
        raise ValueError("Local onset on the training encounters overlaps the sustained-traffic calibration range")
    return [low, high]


def run_requests(folder, requests, workers):
    rows = simulate(folder, requests, workers, associate_detections=True)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["comparison_method"], []).append(compact(row))
    return grouped


def run_batch(folder, methods, cases, workers):
    requests = [(name,path,case,seed) for name,path in methods.items() for case,seed in cases]
    return run_requests(folder,requests,workers)


def selection(rows, gains):
    # The original rescued encounter and the v21-safe continuous crossing must both pass.
    eligible = [name for name in gains if rows[name][0]["safe"] and rows[name][2]["safe"]]
    if not eligible:
        return None
    return max(eligible, key=lambda name:(rows[name][1]["safe"], -abs(gains[name]), gains[name] < 0.))


@torch.no_grad()
def train(folder, workers):
    if not (folder/"signals.npz").exists():
        replay(folder)
    previous = model_from_checkpoint(torch.load(MODELS["v27"], map_location="cpu", weights_only=True))
    model = FlyObjectMotionNetwork(previous.p)
    model.load_state_dict(previous.state_dict(), strict=True)
    model.requires_grad_(False)
    bounds = calibration(folder, float(model.approach_floor))
    model.contrast_range.copy_(torch.tensor(bounds))
    report = read(REPORT)
    training = [report["brake_plan"]["training"][i] for i in (0,2)] + [report["recruitment_fit"]["known_regression"]]
    gains = {"release":-1., "half_release":-.5, "reinforce":.5}
    methods = {name:PARENTS[name] for name in ("v21","v15")}
    save_json(folder/"plan.json",dict(training=training, contrast_range=bounds, gains=gains,
        fit="Maximum local motion contrast during near approaches across the known continuous crossing, "
            "and 10th percentile on near states of the two known training restarts. Only v21 trajectories enter calibration.",
        selection="Require safety on 26.2 s and the regressed crossing. Prefer an additional 22.2 s pass, then the smaller gain magnitude.",
        check="Before fresh seeds check original 27 s, original continuous crossing, four-wall video and eight slanted walls. "
              "Keep parent-safe mixed checks and require safe static passes within 5% of matched v21 time.",
        confirmation="Use the five previously reserved streams only after the candidate passes the development check."))
    for name,gain in gains.items():
        model.motion_brake_change.fill_(gain)
        path = folder/(name+".pt")
        save_student(path,model,dict(parent=str(MODELS["v27"]),fit=bounds, gain=gain,
            method="Paired closed-loop motor gain search with fixed v21 synapses and track-specific histories"))
        methods[name] = path
    rows = run_batch(folder/"training",methods,training,workers)
    best = selection(rows,gains)
    if best is not None:
        copyfile(methods[best],folder/"selected.pt")
    save_json(folder/"selection.json",dict(selected=best,episodes=rows))
    print("Training",best,{k:[r["safe"] for r in v] for k,v in rows.items()},flush=True)


def check_cases():
    static,mixed = courses()
    by_name = {case["spec"]["name"]:case for case in static+mixed}
    return [(by_name["restart_5s3d_left"],None),(by_name["interleaved_5s3d_left"],None),
            (by_name["new_density"],112702),(by_name["slanted_8s_left"],None)]


def check_references(folder,workers):
    cases = check_cases()
    requests = [("v21",PARENTS["v21"],case,seed) for case,seed in cases]
    requests.extend(("v15",PARENTS["v15"],case,seed) for case,seed in cases[:2])
    rows = run_requests(folder/"check_references",requests,workers)
    save_json(folder/"check_references.json",rows)
    return rows


def check_candidate(folder,workers):
    selected = read(folder/"selection.json")["selected"]
    if selected is None:
        raise ValueError("No motor gain qualified in training")
    result = dict(selected=selected, episodes=run_batch(folder/"check",{"v29":folder/"selected.pt"},check_cases(),workers))
    save_json(folder/"check_candidate.json",result)
    return result


def check(folder,workers):
    checkpoint = read(folder/"check_candidate.json") if (folder/"check_candidate.json").exists() else check_candidate(folder,workers)
    selected = read(folder/"selection.json")["selected"]
    if checkpoint["selected"] != selected:
        raise ValueError("The recorded development run belongs to another fitted candidate")
    reference_file = folder/"check_references.json"
    rows = read(reference_file) if reference_file.exists() else check_references(folder,workers)
    rows.update(checkpoint["episodes"])
    historical = read(REPORT)["development_rows"]["v27"]
    reference_times = [next(r["time_s"] for r in historical if
                       (r["task"], r["seed"], r["intent_seed"]) == (p["task"], p["seed"], p["intent_seed"]))
                       for p in rows["v21"][2:]]
    ok = all(r["safe"] for r in rows["v29"]) and all(
        r["time_s"]<=1.05*min(p["time_s"], old) for r,p,old in zip(rows["v29"][2:],rows["v21"][2:],reference_times))
    save_json(folder/"check.json",dict(accepted=ok,selected=selected,episodes=rows,
        archived_static_v21_times_s=reference_times))
    print("Development",ok,{k:[(r["safe"],r["time_s"]) for r in v] for k,v in rows.items()},flush=True)


@torch.no_grad()
def steering(folder, workers):
    """Screen yaw coupling on the missed development restart before any reserved seed."""
    initial = read(folder / "selection.json")
    parent = initial["selected"]
    if parent is None or initial["episodes"][parent][1]["safe"]:
        raise ValueError("The follow-up requires a retained braking candidate that still misses the early restart")
    payload = torch.load(folder / (parent + ".pt"), map_location="cpu", weights_only=True)
    previous = model_from_checkpoint(payload)
    model = FlyObjectTurnNetwork(previous.p)
    state = model.state_dict()
    state.update(previous.state_dict())
    model.load_state_dict(state)
    cases = read(folder / "plan.json")["training"]
    gains = {"turn_half": .5, "turn_full": 1.}
    save_json(folder / "steering_plan.json", dict(parent=parent,gains=gains,
        reason="The target was detected on the early restart while longitudinal release alone still resulted in contact.",
        selection="Screen only the 22.2 s training stream. Each early success must also pass 26.2 s and the known continuous crossing. Prefer the smaller qualified yaw gain. Run the four development checks on the final choice."))
    paths = {}
    for name,gain in gains.items():
        model.onset_turn_gain.fill_(gain)
        paths[name] = folder / (name + ".pt")
        save_student(paths[name], model, dict(parent=parent, brake=payload["training"], yaw_gain=gain,
            method="Closed-loop search on a signed bearing input from the recruited track to the turn readout"))
    early = run_batch(folder / "steering_screen", paths, [cases[1]], workers)
    passed = {name:paths[name] for name,items in early.items() if items[0]["safe"]}
    guards = run_batch(folder / "steering_guards",passed,[cases[0],cases[2]],workers) if passed else {}
    qualified = [name for name,items in guards.items() if all(row["safe"] for row in items)]
    chosen = min(qualified, key=gains.get) if qualified else None
    save_json(folder / "steering.json", dict(selected=chosen, early=early,guards=guards))
    if chosen:
        initial.update(initial_brake_selection=parent, selected=chosen)
        initial["episodes"][chosen] = [guards[chosen][0], early[chosen][0], guards[chosen][1]]
        copyfile(paths[chosen], folder / "selected.pt")
        save_json(folder / "selection.json", initial)
    print("Steering",chosen,{k:v[0]["safe"] for k,v in early.items()},flush=True)


def confirm(folder,workers):
    if not read(folder/"check.json")["accepted"]:
        raise ValueError("The development check did not qualify a candidate")
    cases = read(REPORT)["recruitment_fit"]["confirmation"]
    methods = {"v21":PARENTS["v21"],"v15":PARENTS["v15"],"v29":folder/"selected.pt"}
    rows = run_batch(folder/"confirmation",methods,cases,workers)
    save_json(folder/"confirmation.json",rows)
    print("Confirmation",{k:sum(r["safe"] for r in v) for k,v in rows.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("replay","train","steering","check_references","check_candidate","check","confirm"))
    parser.add_argument("--output",type=Path,default=RUN)
    parser.add_argument("--workers",type=int,default=4)
    options = parser.parse_args()
    if options.stage=="replay":
        replay(options.output)
    else:
        {"train":train,"steering":steering,"check_references":check_references,"check_candidate":check_candidate,"check":check,
         "confirm":confirm}[options.stage](options.output,options.workers)
