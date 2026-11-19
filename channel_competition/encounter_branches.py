"""Matched physical prefixes for the first crossing and the early restart."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from channel_competition import bio_simulation, classical_navigation
from channel_competition.bio_navigation import BioNavigator
from channel_competition.classical_navigation import ClassicalNavigator
from channel_competition.encounter_attribution import WEIGHTS, WallHandoff, compare_prefix
from channel_competition.encounter_learning import read
from channel_competition.retention_learning import EVIDENCE
from common.experiment import save_json
from common.go2.localization import DT


ROOT = Path("channel_competition/results/encounter_curriculum_01")


class RestartBranch(ClassicalNavigator):
    """Give an independent MPPI the same measured state and last applied command."""

    def __init__(self, course, method, seed, parameters, calibration, *, intent_seed, switch_s):
        super().__init__(course, "mppi", seed, parameters, calibration)
        self.prefix = BioNavigator(course, WEIGHTS["v29"], sampling_seed=seed, intent_seed=intent_seed)
        self.switch_step = round(switch_s / DT)
        self.handoff_s = None

    def command(self, pose, twist, variance, tracks, step):
        if step < self.switch_step:
            self.previous = self.prefix.command(pose, twist, variance, tracks, step)
            self.mode, self.switches = self.prefix.mode, self.prefix.switches
            if self.prefix.last_step == step:
                self.trace.append(dict(time_s=step*DT, controller="v29", command=self.previous.tolist()))
            return self.previous.copy()
        if self.handoff_s is None:
            self.sequence[:] = self.previous
            self.handoff_s = step * DT
        return super().command(pose, twist, variance, tracks, step)

    def budget(self):
        return dict(super().budget(), prefix="v29", handoff_s=self.handoff_s,
                    prefix_updates=sum(r.get("controller")=="v29" for r in self.trace),
                    planner_initial_sequence="Last executed command repeated")


class MotorBranch(RestartBranch):
    """Closed-loop causal intervention on one motor axis, for diagnosis only."""

    def __init__(self, *args, axis, **kwargs):
        super().__init__(*args, **kwargs)
        self.axis = axis

    def command(self, pose, twist, variance, tracks, step):
        if step < self.switch_step:
            return super().command(pose, twist, variance, tracks, step)
        if self.last_step is not None and (step-self.last_step)*DT < self.p.step_s-1e-8:
            return self.previous.copy()
        old_mode, switches = self.mode, self.switches
        self.prefix.previous = self.previous.copy()
        neural = self.prefix.command(pose,twist,variance,tracks,step)
        planner = super().command(pose,twist,variance,tracks,step)
        self.previous = neural.astype(float)
        index = ("forward","turn").index(self.axis)
        self.previous[index] = planner[index]
        v,w = self.previous
        self.mode = (4 if np.linalg.norm(pose[:2]-self.course.goal[:2]) < .35 else
                     5 if v < -.04 else 0 if abs(v)<.04 else 2 if w>.1 else 3 if w<-.1 else 1)
        self.switches = switches+int(self.mode!=old_mode)
        self.trace[-1].update(command=self.previous.tolist(),planner_command=planner.tolist(),
                              neural_command=neural.tolist(),planner_axis=self.axis)
        return self.previous.copy()

    def budget(self):
        return dict(super().budget(), planner_axis=self.axis, neural_updates=self.prefix.updates)


def first_contrast(trace, onset):
    return next(s["time_s"] for s in trace if s["time_s"]>=onset and "restart_3" in s["evaluation_object_names"]
                and s["object_motion_contrast"][s["evaluation_object_names"].index("restart_3")]>0.)


def branch_cases():
    archive = read(EVIDENCE/"encounter_attribution_01.json")
    motion = read(EVIDENCE/"object_motion_01.json")
    wall = {**archive["wall_117004"], **archive["intermediate_closed_loop"]}
    transfer = motion["training"]["v21"][2]
    trials = []
    for station in (4.4, 4.8):
        for first, after in (("v21", "v21_before_ppo"), ("v21_before_ppo", "v21")):
            trials.append(dict(first=first, after=after, station=station, reference=wall[first]["source"],
                               intent_seed=wall[first]["intent_seed"]))
    trials.append(dict(first="v21", after="v21_before_ppo", station=4.4, reference=transfer["source"],
                       intent_seed=transfer["intent_seed"]))
    early = motion["training"][motion["selected"]][1]
    source = Path(early["source"])
    trace = read(source.with_name(source.stem+"_neural.json"))
    record = read(source.with_suffix(".json"))
    wall_clear = record["true_object_passages"]["wall_4"]["first_tail_clear_s"]
    onset = next(o for o in record["spec"]["objects"] if o["name"]=="restart_3")["motion"]["times"][1]
    approach = next(s["time_s"] for s in trace if s["time_s"] >= wall_clear)
    detected = first_contrast(trace,onset)
    for name, time_s in (("after_wall_4", approach), ("positive_target_contrast", detected)):
        trials.append(dict(first="v29", after="mppi", switch_s=time_s, marker=name, reference=str(source),
                           intent_seed=early["intent_seed"]))
    return trials


def run_branch(job):
    target, trial = job
    target.mkdir()
    source = Path(trial["reference"])
    original = read(source.with_suffix(".json"))
    seed, spec = original["seed"], original["spec"]
    intent = trial["intent_seed"]
    plan = bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(trial.get("first_checkpoint") or WEIGHTS[trial["first"]]), sampling_mode="deployment", intent_seed=intent,
                align_start_after_warmup=True, associate_detections=True, remember_box_axes=True,
                stop_on_contact=True, deadline_s=110.)
    if trial["after"] == "mppi":
        plan.update(controller="restart_branch", baseline_parameters=read(EVIDENCE/"dynamic_mppi_01.json")["selected_parameters"])
        receiving = partial(MotorBranch, axis=trial["axis"]) if "axis" in trial else RestartBranch
        replacement = patch.object(classical_navigation, "ClassicalNavigator", partial(
            receiving, intent_seed=intent, switch_s=trial["switch_s"]))
    else:
        replacement = patch.object(bio_simulation, "BioNavigator", partial(
            WallHandoff, receiving=trial["after"], station_x_m=trial.get("station"),
            receiving_path=trial.get("checkpoint"), switch_time_s=trial.get("switch_s"),
            receiving_intent=trial.get("receiving_intent")))
    with replacement:
        row = bio_simulation.navigate((target, spec, seed, plan, None, False))
    time_s = row["controller_budget"]["handoff_s"]
    prefix = compare_prefix(row, {"source":source}, time_s)
    with np.load(row["source"]) as trajectory:
        after = np.flatnonzero(trajectory["time"] >= time_s)
        road = {}
        for x in trial.get("record_stations", (4.8, 5.4, 6.2)):
            indices = np.flatnonzero(trajectory["pose"][:,0] >= x)
            if len(indices):
                i = indices[0]
                road[str(x)] = dict(time_s=float(trajectory["time"][i]+DT), pose=trajectory["pose"][i].tolist())
        i = after[0]
        first_command = trajectory["command"][i].tolist()
    return dict(**trial, seed=seed, handoff_s=time_s, prefix=prefix, source=row["source"],
                safe=row["safe_completed"], time_s=row["elapsed_s"], contact=row["contact_events"][:1],
                boundary=row["footprint_boundary_violation"], tilt=row["tilt_violation"], stations=road,
                first_command=first_command, passages=row["true_object_passages"])


def run(folder, workers, axes=False, candidate=None):
    folder.mkdir(parents=True)
    if candidate is not None:
        trials = []
        for row in read(EVIDENCE/"encounter_attribution_01.json")["restarts"]:
            if row["onset_s"] == 22.2:
                source = Path(row["source"])
                trace = read(source.with_name(source.stem+"_neural.json"))
                trials.append(dict(first="v29", after="v30", checkpoint=str(candidate), reference=str(source),
                    switch_s=first_contrast(trace,row["onset_s"]), intent_seed=row["intent_seed"]))
    else:
        trials = branch_cases()
        if axes:
            trials = [dict(trials[-1],axis=axis) for axis in ("forward","turn")]
    save_json(folder/"plan.json",trials)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_branch, [(folder/f"b{i}",t) for i,t in enumerate(trials,1)]))
    save_json(folder/"branches.json",results)
    for r in results:
        print(r["seed"],r["first"],r["after"],r["handoff_s"],r["safe"],r["time_s"],flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"branches")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--axes",action="store_true",help="Isolate the planner forward or turn command at detection.")
    parser.add_argument("--candidate",type=Path,help="Hand the two archived early prefixes to this neural candidate.")
    parser.add_argument("--output",type=Path,help="Archive the matched results outside the raw run directory.")
    args = parser.parse_args()
    rows = run(args.folder,args.workers,args.axes,args.candidate)
    if args.output:
        save_json(args.output,dict(trials=rows,new_physical_episodes=len(rows),new_gradient_updates=0))
