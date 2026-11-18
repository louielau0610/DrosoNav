"""Summarize paired simulation outputs and the motor effect at each recorded decision."""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from channel_competition.encounter_learning import read
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.object_motion_replay import RUN, WINDOWS, calibrated_replay
from channel_competition.restart_replay import INDEX, MODELS, PACKET
from common.experiment import save_json


def first_difference(left, right, times):
    length = min(len(left), len(right))
    changed = np.flatnonzero(np.any(left[:length] != right[:length], axis=-1))
    return float(times[changed[0]]) if len(changed) else None


def archived_comparison(row, case):
    source = Path(row["source"])
    trace = read(source.with_name(source.stem + "_neural.json"))
    time = np.array([step["time_s"] for step in trace])
    command = np.array([step["command"] for step in trace], dtype=np.float32)
    recorded = read(INDEX)["cases"][case]["v21"]
    with np.load(PACKET) as packet:
        old = packet[recorded["prefix"] + "command"]
    return dict(archived_safe=recorded["safe"], anonymous_safe=row["safe"], common_decisions=min(len(old), len(command)),
                archived_decisions=len(old), anonymous_decisions=len(command),
                first_command_difference_s=first_difference(old, command, time))


def pair_paths(candidate, reference):
    with np.load(candidate["source"]) as new, np.load(reference["source"]) as old:
        return dict(task=candidate["task"], seed=candidate["seed"], intent_seed=candidate["intent_seed"],
                    command_series_identical=np.array_equal(new["command"], old["command"]),
                    pose_series_identical=np.array_equal(new["pose"], old["pose"]),
                    first_command_difference_s=first_difference(new["command"], old["command"], new["time"]))


def export_decisions(path, cases, checkpoint, verification_case="missed_22p2", extra_fields=()):
    arrays, index = {}, {}
    for name,row in cases.items():
        physical = Path(row["source"])
        steps = read(physical.with_name(physical.stem + "_neural.json"))
        episode = read(physical.with_suffix(".json"))
        prefix = name + "/"
        for field in ("time_s","observation","objects","command","object_motion_contrast","object_approach",
                      "object_response","motion_inhibition_change",*extra_fields):
            arrays[prefix + field] = np.asarray([step[field] for step in steps],
                                                dtype=np.float64 if field == "time_s" else np.float32)
        labels = np.full(arrays[prefix+"objects"].shape[:2], -1, dtype=np.int16)
        names = episode["object_names"]
        for i,step in enumerate(steps):
            for slot,label in enumerate(step["evaluation_object_names"]):
                if label is not None:
                    labels[i,slot] = names.index(label)
        arrays[prefix + "evaluation_slot_labels"] = labels
        with np.load(physical) as recording:
            ticks = np.searchsorted(recording["time"], arrays[prefix + "time_s"])
            arrays[prefix + "evaluation_pose_after_step"] = recording["pose"][ticks]
            arrays[prefix + "evaluation_centers_after_step"] = recording["object_centers"][ticks]
        index[name] = dict(prefix=prefix, task=row["task"], seed=row["seed"], intent_seed=row["intent_seed"],
                           safe=row["safe"], decisions=len(steps), object_names=names)
    np.savez_compressed(path, **arrays)
    info = index[verification_case]
    seed = info["seed"] + 100003 if info["intent_seed"] is None else info["intent_seed"]
    generator = torch.Generator().manual_seed(seed)
    model = model_from_checkpoint(checkpoint).eval()
    state = model.initial(1)
    prefix = info["prefix"]
    with torch.no_grad(), np.load(path) as saved:
        ticks = np.rint(saved[prefix+"time_s"] / .02).astype(int)
        intervals = np.r_[model.p.step_s, np.diff(ticks)*.02]
        replayed = []
        for ego,objects,dt in zip(saved[prefix+"observation"],saved[prefix+"objects"],intervals,strict=True):
            action,state,_ = model.step(torch.from_numpy(ego)[None],torch.from_numpy(objects)[None],state,
                                        dt=float(dt),generator=generator)
            replayed.append(action[0].numpy())
        np.testing.assert_array_equal(np.asarray(replayed),saved[prefix+"command"])
    return dict(file=path.as_posix(),cases=index, verified_early_restart_commands=len(replayed),
                fields="Policy fields at 10 Hz. The 13th object field is an anonymous track key. Separately named evaluation arrays contain simulator identities, body pose and object centers after the 20 ms physics step.")


def motor_effect(row, target, onset, parameters):
    """Remove the new motor modulation on the observed state, keeping the sampled intent."""
    source = Path(row["source"])
    trace = read(source.with_name(source.stem + "_neural.json"))
    times = np.array([s["time_s"] for s in trace])
    window = (times >= onset) & (times < onset + 1.5)
    response = np.zeros(len(times))
    for i, step in enumerate(trace):
        names = step["evaluation_object_names"]
        if target in names:
            response[i] = step["object_response"][names.index(target)]
    drive = np.array([s["sampled_motor_drive"] for s in trace])
    side = (drive < 0.).astype(int)
    n = np.arange(len(times))
    inhibition = np.array([s["sampled_motor_inhibition"] for s in trace])[n, side]
    change = np.array([s["motion_inhibition_change"] for s in trace])[n, side]
    limit = np.where(side == 0, parameters["forward_limit_mps"], parameters["reverse_limit_mps"])
    difference = limit * (np.tanh(drive * np.exp(-inhibition)) -
                          np.tanh(drive * np.exp(-(inhibition - change))))
    episode = read(source.with_suffix(".json"))
    active = times[window & (response > 0.)]
    after = times >= onset
    bounds = [float(difference[window].min()), float(difference[window].max())] if window.any() else None
    changed = np.flatnonzero(np.abs(difference) > 1e-7)
    first_sources = {}
    if len(changed):
        step = trace[changed[0]]
        first_sources = {name:float(activity) for name,activity in
                         zip(step["evaluation_object_names"],step["object_response"]) if activity > 0.}
    metrics = dict(target=target, onset_s=onset, first_target_response_in_window_s=float(active[0]) if len(active) else None,
                responding_decisions_in_window=len(active), decisions_in_window=int(window.sum()),
                peak_target_response=float(response[window].max()) if window.any() else None,
                max_abs_forward_change_same_state_mps=float(np.abs(difference[window]).max()) if window.any() else None,
                signed_forward_change_range_in_window_mps=bounds,
                peak_target_response_after_onset=float(response[after].max()) if after.any() else None,
                first_command_changing_decision_s=float(times[changed[0]]) if len(changed) else None,
                responding_objects_at_first_change=first_sources,
                target_first_tail_clear_s=episode["true_object_passages"][target]["first_tail_clear_s"])
    if "onset_turn_change" in trace[0] and window.any():
        amplitude = np.array([s["goal_amplitude"] for s in trace])
        turn = np.array([s["turn_intent"] for s in trace])
        delta = np.array([s["onset_turn_change"] for s in trace])
        yaw_change = parameters["turn_limit_rps"] * (np.tanh(amplitude * turn) - np.tanh(amplitude * (turn - delta)))
        metrics["signed_yaw_change_range_in_window_rps"] = [float(yaw_change[window].min()),float(yaw_change[window].max())]
    return metrics


def report(folder, output, model_output=None):
    torch.set_num_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    plan = read(folder / "plan.json")
    selected = read(folder / "selection.json")
    previous = torch.load(MODELS["v27"], map_location="cpu", weights_only=True)
    parent = torch.load(MODELS["v21"], map_location="cpu", weights_only=True)["model"]
    chosen = selected["selected"]
    example = torch.load(folder / ((chosen or "release") + ".pt"), map_location="cpu", weights_only=True)
    rows = selected["episodes"]
    training_cases = ("recovered_26p2", "missed_22p2", "new_crossing")
    pilot = []
    pilot_folder = folder / "axis_fragmentation_pilot"
    if pilot_folder.exists():
        for job in read(pilot_folder / "protocol.json"):
            case_dir = pilot_folder / Path(job["folder"]).name
            for path in case_dir.glob("*.json"):
                if path.stem.endswith("_neural"):
                    continue
                item = read(path)
                entry = dict(method=job["label"], task=item["task"], safe=item["safe_completed"],
                             time_s=item["elapsed_s"], source=path.with_suffix(".npz").as_posix())
                if job["label"] == "v21":
                    case = training_cases[int(case_dir.name[2:]) - 1]
                    entry["archive_comparison"] = archived_comparison(entry, case)
                pilot.append(entry)
    check = read(folder / "check.json") if (folder / "check.json").exists() else None
    confirmation = read(folder / "confirmation.json") if (folder / "confirmation.json").exists() else None
    steering = read(folder / "steering.json") if (folder / "steering.json").exists() else None
    paired_summary = {}
    if confirmation:
        for name,series in confirmation.items():
            paired_summary[name] = dict(passes=sum(r["safe"] for r in series),total=len(series),
                contacts=sum(r["collision"] for r in series),boundaries=sum(r["boundary"] for r in series),
                missed_environment_seeds=[r["seed"] for r in series if not r["safe"]])
    counts = dict(association_pilot=len(pilot), frozen_training_references=len(rows["v21"]) + len(rows["v15"]),
                  candidate_training=sum(len(rows[name]) for name in plan["gains"]),
                  steering_screen_and_guards=sum(len(series) for phase in ("early","guards")
                                                 for series in steering[phase].values()) if steering else 0,
                  development_check=sum(map(len,check["episodes"].values())) if check else 0,
                  confirmation=sum(map(len,confirmation.values())) if confirmation else 0)
    scored = calibrated_replay(folder, plan["contrast_range"], float(previous["model"]["approach_floor"]),
                               output.with_name(output.stem + "_signals.png"))
    match = {case:archived_comparison(row, case) for case,row in zip(training_cases,rows["v21"])}
    if check:
        match["original_27"] = archived_comparison(check["episodes"]["v21"][0], "original_27")
    effects = {name:{case:motor_effect(row, *WINDOWS[case], example["parameters"])
                    for case,row in zip(training_cases,rows[name])} for name in rows if name not in ("v21","v15")}
    if steering:
        for name,series in steering["early"].items():
            if name not in effects:
                effects[name] = {"missed_22p2":motor_effect(series[0], *WINDOWS["missed_22p2"], example["parameters"])}
    if check and chosen:
        effects[chosen]["original_27"] = motor_effect(check["episodes"]["v29"][0], *WINDOWS["original_27"],
                                                       example["parameters"])
    if confirmation and chosen:
        for row in confirmation["v29"]:
            spec = read(Path(row["source"]).with_suffix(".json"))["spec"]
            if spec["pattern"] == "restart_5s3d":
                target = next(obj for obj in spec["objects"] if obj["name"] == "restart_3")
                effects[chosen][f"confirmation_{row['seed']}"] = motor_effect(
                    row, target["name"], target["motion"]["times"][1], example["parameters"])
    checks = {k:torch.equal(v,example["model"][k]) for k,v in parent.items()}
    if chosen and model_output is not None:
        model_output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(folder / "selected.pt", model_output)
    pairs = {}
    for stage,group,version in (("training",rows,chosen),("development",check["episodes"] if check else None,"v29"),
                                ("confirmation",confirmation,"v29")):
        if group and version:
            pairs[stage] = [pair_paths(candidate,reference) for candidate,reference in
                            zip(group[version],group["v21"],strict=True)]
    archive = None
    if chosen:
        cases = dict(zip(training_cases,rows[chosen],strict=True))
        if check:
            cases["original_27"] = check["episodes"]["v29"][0]
        if confirmation:
            cases.update({f"confirmation_{row['seed']}":row for row in confirmation["v29"]})
        archive = export_decisions(output.with_name(output.stem+"_replay.npz"), cases, example)
    result = dict(audit="Claude audit excerpt supplied by the user. Inputs were four existing v21/v27 pairs.",
        environment="Simulated legged Go2, full neural motor authority. A pass requires complete obstacle clearance with no true contact, boundary violation or excessive tilt. Deadline 110 s.",
        association="Use the delayed box center and estimated pose at acquisition, one-to-one predicted track matching within 0.55 m. Velocity tracks expire after 1.2 s. A unique previous heading landmark may be recognized within 0.55 m using the measured center and radius. Simulator identities enter evaluation only.",
        pilot=pilot, pilot_disposition="Excluded from fitting and scoring. The first implementation also reset heading references when a velocity track expired. The pilot was stopped once that changed the original encounter." if pilot else None,
        unsaved_attempts="An initial logging error prevented the episode filename from being written. The number of completed physics integrations in that attempt and in interrupted pilot workers was not measured. These attempts are excluded from the counts." if (folder/"initial_logging_failure").exists() else None,
        frozen_archive=str(INDEX), replay=read(folder/"replay.json"), calibrated_replay=scored,
        fit_plan=plan, selected=chosen, archived_v21_command_comparison=match,
        brake_tie="Equal safety and equal gain magnitude favor the release sign inherited from v27, first in the listed search order.",
        checkpoint=model_output.as_posix() if chosen and model_output is not None else None,
        candidate_replay=archive,
        architecture=example["architecture"], roles="v21 is the frozen static reference, v15 the frozen mixed reference. The fitted policy is a separate simulation research candidate.",
        v21_parent_tensors=len(checks), equal_parent_tensors=sum(checks.values()),
        training=rows, steering=steering, steering_plan=read(folder/"steering_plan.json") if steering else None,
        same_state_motor_diagnostics=effects, development=check, confirmation=confirmation,
        confirmation_summary=paired_summary, early_restart_video=read(folder/"video/early_restart.json")
        if (folder/"video/early_restart.json").exists() else None,
        paired_candidate_and_v21_trajectories=pairs,
        previously_reserved_groups_used=len(confirmation["v29"]) if confirmation else 0,
        completed_record_counts=counts, total_completed_records=sum(counts.values()), new_gradient_updates=0)
    save_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=Path("channel_competition/evidence/object_motion_01.json"))
    parser.add_argument("--model-output", type=Path)
    args = parser.parse_args()
    report(args.folder, args.output, args.model_output)
