"""Frozen-policy diagnostics for restart timing and the second-wall encounter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from channel_competition import bio_simulation
from channel_competition.bio_navigation import BioNavigator, model_from_checkpoint
from channel_competition.encounter_learning import read
from channel_competition.retention_learning import EVIDENCE, PARENTS
from common.experiment import save_json
from common.go2.localization import DT


RUN = Path("channel_competition/results/encounter_attribution_01")
MODEL_DIR = Path("channel_competition/models")
WEIGHTS = {**PARENTS, "v29": MODEL_DIR/"object_motion_01/v29.pt",
           "v30": MODEL_DIR/"crossing_pace_persistent_01/persistent_support.pt",
           "v19_trained":MODEL_DIR/"passage_learning_01/trained.pt",
           "v21_before_ppo":MODEL_DIR/"population_readout_01/bounded_initial.pt"}
STATION_X_M = 5.4


class WallHandoff(BioNavigator):
    """Warm the receiving actor on the executed prefix, including the real preceding commands."""

    def __init__(self, *args, receiving, station_x_m=STATION_X_M, receiving_path=None, switch_time_s=None,
                 receiving_intent=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.receiving_path = WEIGHTS[receiving] if receiving_path is None else receiving_path
        payload = torch.load(self.receiving_path, map_location="cpu", weights_only=True)
        self.receiver = model_from_checkpoint(payload).eval()
        self.receiver_state = self.receiver.initial(1)
        self.receiver_rng = torch.Generator().set_state(self.intent_generator.get_state())
        self.receiving = receiving
        self.receiving_intent = receiving_intent
        self.station_x_m = station_x_m
        self.switch_step = None if switch_time_s is None else round(switch_time_s / DT)
        self.receiver_training = payload.get("training", {})
        self.handoff_s = None

    @torch.no_grad()
    def command(self, pose, twist, variance, tracks, step):
        previous_step = self.last_step
        decision = previous_step is None or step - previous_step >= self.update_steps
        reached = pose[0] >= self.station_x_m if self.switch_step is None else step >= self.switch_step
        if decision and self.handoff_s is None and reached:
            self.model, self.state, self.intent_generator = self.receiver, self.receiver_state, self.receiver_rng
            if self.receiving_intent is not None:
                self.state[3].fill_(self.receiving_intent)
            self.checkpoint, self.training = str(self.receiving_path), self.receiver_training
            self.handoff_s = step * DT
        command = super().command(pose, twist, variance, tracks, step)
        if decision and self.handoff_s is None:
            record = self.trace[-1]
            dt = self.model.p.step_s if previous_step is None else (step - previous_step) * DT
            ego = torch.tensor(record["observation"], dtype=torch.float32)[None]
            boxes = torch.tensor(record["objects"], dtype=torch.float32)[None]
            if getattr(self.receiver, "requires_associated_tracks", False):
                if boxes.shape[-1] == 12:
                    keys = torch.zeros_like(boxes[..., :1])
                    keys[0, :len(self.slot_identities), 0] = keys.new_tensor(self.slot_identities)
                    boxes = torch.cat((boxes, keys), -1)
            else:
                boxes = boxes[..., :12].contiguous()
            _, self.receiver_state, _ = self.receiver.step(ego, boxes, self.receiver_state, dt,
                                                           generator=self.receiver_rng)
        return command

    def budget(self):
        return dict(super().budget(), handoff_s=self.handoff_s,
                    station_x_m=self.station_x_m if self.switch_step is None else None)


def run_trial(job):
    folder, case, seed, acting, receiving = job
    folder.mkdir(parents=True)
    plan = bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHTS[acting]), align_start_after_warmup=True,
                sampling_mode="deployment", deadline_s=110., stop_on_contact=True,
                associate_detections=True, remember_box_axes=True, intent_seed=seed)
    substitution = (patch.object(bio_simulation, "BioNavigator", partial(WallHandoff, receiving=receiving))
                    if receiving else nullcontext())
    with substitution:
        row = bio_simulation.navigate((folder, case["spec"], case["seed"], plan, None, False))
    return dict(source=row["source"], task=row["task"], seed=row["seed"], intent_seed=seed,
                acting=acting, receiving=receiving, handoff_s=row["controller_budget"].get("handoff_s"),
                safe=row["safe_completed"], time_s=row["elapsed_s"])


def compare_prefix(episode, reference, end):
    # Both inputs and commands at t precede the physics step logged under t.
    with np.load(episode["source"]) as a, np.load(reference["source"]) as b:
        left, right = a["time"] < end, b["time"] < end
        same_times = np.array_equal(a["time"][left], b["time"][right])
        actions = np.array_equal(a["command"][left], b["command"][right])
        poses = np.array_equal(a["pose"][left], b["pose"][right])
        if not (same_times and actions and poses):
            raise ValueError(f"The physical prefix diverged before {end:g} s")
        return dict(end_exclusive_s=end, identical_commands_and_poses=True, ticks=int(left.sum()))


def describe(episode, target):
    path = Path(episode["source"])
    detail = read(path.with_suffix(".json"))
    result = dict(source=path.as_posix(), seed=episode["seed"], intent_seed=episode["intent_seed"],
                  safe=episode["safe"], time_s=episode["time_s"], first_contact=detail["contact_events"][:1],
                  target_passage=detail["true_object_passages"][target])
    with np.load(path) as saved:
        time, poses = saved["time"] + DT, saved["pose"]
        if target == "wall_2":
            stations = {}
            indices = {}
            for x in (4.6,5.,STATION_X_M,6.2,6.4):
                reached = np.flatnonzero(poses[:,0] >= x)
                if len(reached):
                    i = reached[0]
                    indices[x] = i
                    stations[str(x)] = dict(time_s=float(time[i]), pose=poses[i].tolist(),
                                            command=saved["command"][i].tolist())
            result["first_center_passage"] = stations
            if 6.4 in indices:
                section = slice(indices[STATION_X_M],indices[6.4]+1)
                index = saved["object_names"].tolist().index(target)
                errors = np.linalg.norm(saved["track_centers"][section,index]-saved["object_centers"][section,index],axis=1)
                tracked = np.isfinite(errors)
                result["wall_track_x5p4_to_x6p4"] = dict(ticks=len(errors),present=int(tracked.sum()),
                    max_center_error_m=float(errors[tracked].max()) if tracked.any() else None)
                section = slice(indices[6.2],indices[6.4]+1)
                result["wall_turn_x6p2_to_x6p4"] = dict(mean_command_rps=float(saved["command"][section,1].mean()),
                    mean_actual_rps=float(saved["true_twist"][section,1].mean()))
        else:
            actor = next(obj for obj in detail["spec"]["objects"] if obj["name"] == target)
            onset = actor["motion"]["times"][1]
            i = int(np.argmin(abs(time - onset)))
            result["onset_s"] = onset
            if abs(time[i] - onset) < DT/2:
                result["body_pose_at_onset"] = poses[i].tolist()
                result["body_twist_at_onset"] = saved["true_twist"][i].tolist()
    return result


def run(folder, workers):
    prior = read(EVIDENCE / "object_motion_01.json")
    late, early = prior["fit_plan"]["training"][:2]
    wall, intent = next((case,i) for case,i in read(EVIDENCE / "restart_response_01.json")["recruitment_fit"]["confirmation"]
                        if case["seed"] == 117004)
    jobs = [(folder / "early_100122", dict(early[0], seed=late[0]["seed"]), late[1], "v29", None),
            (folder / "late_116001", dict(late[0], seed=early[0]["seed"]), early[1], "v29", None),
            (folder / "wall_v21_v15", wall, intent, "v21", "v15"),
            (folder / "wall_v15_v21", wall, intent, "v15", "v21")]
    folder.mkdir(parents=True)
    save_json(folder/"protocol.json", dict(jobs=[dict(case=c, intent_seed=s, first=a, after=b) for _,c,s,a,b in jobs],
        station_x_m=STATION_X_M, design="Two missing cells of the v29 stream by restart-time cross. "
        "Two reciprocal v15/v21 switches at the first decision with estimated x at least 5.4 m on stream 117004. "
        "Station chosen from the archived wall geometry and trajectories; all conditions are development diagnostics."))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        trials = list(pool.map(run_trial,jobs))
    save_json(folder/"trials.json",trials)
    return trials


def lineage(folder, workers):
    trial_folder = folder/"lineage"
    trial_folder.mkdir()
    wall_job = read(folder/"protocol.json")["jobs"][2]
    methods = ("v19_trained","v21_before_ppo")
    jobs = [(trial_folder/name,wall_job["case"],wall_job["intent_seed"],name,None) for name in methods]
    save_json(trial_folder/"protocol.json",dict(methods=list(methods),case=wall_job["case"],
        intent_seed=wall_job["intent_seed"],reason="On both recorded approaches the largest mean same-input "
        "turn change occurred between v19 and the untrained bounded readout. Check whether the complete "
        "closed-loop outcome follows that change or a different training stage."))
    with ProcessPoolExecutor(max_workers=min(len(jobs),workers)) as pool:
        rows = list(pool.map(run_trial,jobs))
    save_json(trial_folder/"trials.json",rows)


@torch.inference_mode()
def wall_readouts(row, native):
    """Compare training stages on one observed path. Only the archived native actions were executed."""
    path = Path(row["source"])
    trace = read(path.with_name(path.stem+"_neural.json"))
    times = np.array([s["time_s"] for s in trace])
    with np.load(path) as saved:
        xs = saved["pose"][:,0]
        entry, station, left, right = (np.flatnonzero(xs>=x)[0] for x in (4., STATION_X_M, 6.2, 6.4))
        approach = np.searchsorted(times,saved["time"][entry:station],side="right")-1
        decisions = np.searchsorted(times,saved["time"][left:right+1],side="right")-1
    last = decisions[-1]+1
    observations = torch.tensor([s["observation"] for s in trace[:last]],dtype=torch.float32)
    objects = torch.tensor([s["objects"] for s in trace[:last]],dtype=torch.float32)
    native_cmd = np.array([s["command"] for s in trace[:last]],dtype=np.float32)
    result, stage_changes = {}, {}
    previous_name, previous_commands = None, None
    for name in ("v15","v19_trained","v21_before_ppo","v21"):
        actor = model_from_checkpoint(torch.load(WEIGHTS[name],map_location="cpu",weights_only=True)).eval()
        state = actor.initial(1)
        rng = torch.Generator().manual_seed(row["intent_seed"])
        delta = np.r_[actor.p.step_s,np.diff(np.rint(times[:last]/DT))*DT]
        commands = []
        for ego,boxes,dt in zip(observations,objects,delta,strict=True):
            command,state,_ = actor.step(ego[None],boxes[None],state,dt=float(dt),generator=rng)
            commands.append(command[0].numpy())
        commands = np.asarray(commands)
        if name == native:
            np.testing.assert_array_equal(commands,native_cmd)
        result[name] = dict(mean_forward_mps=float(commands[decisions,0].mean()),
                            mean_turn_rps=float(commands[decisions,1].mean()))
        if previous_commands is not None:
            change = abs(commands[approach] - previous_commands[approach]).mean(axis=0)
            stage_changes[previous_name+"_to_"+name] = dict(mean_abs_forward_mps=float(change[0]),
                                                           mean_abs_turn_rps=float(change[1]))
        previous_name, previous_commands = name, commands
    return dict(physical_window_x_m=[6.2,6.4],prefix_decisions=int(last),mean_commands=result,
                mean_abs_stage_change_between_first_x4_and_x5p4=stage_changes)


def plot_wall(walls, intermediate, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from common.go2.geometry import rectangle

    episode = read(Path(walls["v15"]["source"]).with_suffix(".json"))
    wall = next(o for o in episode["spec"]["objects"] if o["name"]=="wall_2")
    corners = rectangle(np.asarray(wall["center"]),np.asarray(wall["half_size"]),wall["yaw"])
    policies = {**walls,**intermediate}
    colors = {"v15":"#007569","v19_trained":"#786246","v21_before_ppo":"#426dad","v21":"#b54820",
              "v15_then_v21":"#007569","v21_then_v15":"#b54820"}
    labels = {"v19_trained":"v19","v21_before_ppo":"v21 before PPO","v21":"v21 after PPO"}
    figure, axes = plt.subplots(1,2,figsize=(9.4,5.5),width_ratios=(.92,1.15),layout="constrained")
    for ax, keys, title in zip(axes,[("v15",*intermediate,"v21"),("v15_then_v21","v21_then_v15")],
                              ["Frozen policies","After switching at x = 5.4 m"]):
        ax.add_patch(Polygon(corners,facecolor="#ded8cf",edgecolor="#766c60"))
        ax.axvline(STATION_X_M,color="#91a3ad",lw=1,ls=":")
        for key in keys:
            row, color = policies[key], colors[key]
            with np.load(row["source"]) as saved:
                pose, time = saved["pose"], saved["time"] + DT
            left = np.flatnonzero(pose[:,0]>=4.)[0]
            beyond = np.flatnonzero(pose[:,0]>=7.)
            segment = pose[left:(beyond[0]+1 if len(beyond) else len(pose))]
            ax.plot(segment[:,0],segment[:,1],lw=1.8,color=color,ls="--" if key=="v19_trained" else "-",
                    label=labels.get(key,key.replace("_then_"," → ")))
            if "6.4" in row["first_center_passage"]:
                position = row["first_center_passage"]["6.4"]["pose"]
                ax.quiver(*position[:2],np.cos(position[2]),np.sin(position[2]),angles="xy",scale_units="xy",
                          scale=4,color=color,width=.006,zorder=4)
            if row.get("handoff_s") is not None:
                i = np.argmin(abs(time-row["handoff_s"]))
                ax.plot(*pose[i,:2],marker="o",color=color,markerfacecolor="white",ms=6)
            if row["first_contact"] and "wall_2" in row["first_contact"][0]["pair"]:
                ax.plot(*pose[-1,:2],marker="x",color=color,ms=8,mew=2)
        ax.set(xlim=(4.15,6.95),ylim=((-1.55,2.85) if ax is axes[0] else (.88,2.84)),
               aspect="equal",xlabel="World x (m)",title=title)
        ax.text(wall["center"][0],1.45,"Wall 2",ha="center",va="center",rotation=90,color="#554d45")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2,frameon=False,fontsize=9)
    axes[0].set_ylabel("World y (m)")
    figure.suptitle("Body center and heading in the mixed crossing, seed 117004")
    figure.savefig(output,dpi=160)
    plt.close(figure)


def report(folder, output):
    torch.set_num_threads(1)
    prior = read(EVIDENCE / "object_motion_01.json")
    early_a,late_b,from_v21,from_v15 = read(folder/"trials.json")
    late_a,early_b = prior["training"][prior["selected"]][:2]
    restarts = [describe(row,"restart_3") for row in (early_a,late_a,early_b,late_b)]
    walls, readouts = {}, {}
    for version,switched in (("v21",from_v21),("v15",from_v15)):
        baseline = next(row for row in prior["confirmation"][version] if row["seed"]==117004)
        walls[version] = describe(baseline,"wall_2")
        readouts[version] = wall_readouts(baseline,version)
        row = describe(switched,"wall_2")
        row["handoff_s"] = switched["handoff_s"]
        row["prefix_check"] = compare_prefix(switched,baseline,switched["handoff_s"])
        walls[version+"_then_"+switched["receiving"]] = row
    prefixes = [compare_prefix(early_a,late_a,22.2),compare_prefix(late_b,early_b,22.2)]
    intermediate = {}
    lineage_data = folder/"lineage/trials.json"
    if lineage_data.exists():
        intermediate = {r["acting"]:describe(r,"wall_2") for r in read(lineage_data)}
    v19_state = torch.load(WEIGHTS["v19_trained"],map_location="cpu",weights_only=True)["model"]
    before_ppo = torch.load(WEIGHTS["v21_before_ppo"],map_location="cpu",weights_only=True)["model"]
    # This is a retrospective description of exposure, separate from the new timing interventions.
    old_restarts = {}
    for name, record in prior["same_state_motor_diagnostics"][prior["selected"]].items():
        if record["target"] == "restart_3":
            old_restarts[name] = dict(first_response_s=record["first_target_response_in_window_s"],
                peak_response_after_onset=record["peak_target_response_after_onset"],
                target_passage_s=record["target_first_tail_clear_s"])
    figure = output.with_name(output.stem+"_wall.png")
    plot_wall(walls,intermediate,figure)
    save_json(output,dict(restarts=restarts, restart_prefixes=prefixes, wall_117004=walls,wall_figure=figure.as_posix(),
        wall_readouts_on_recorded_prefixes=readouts, previous_v29_restart_exposure=old_restarts,
        intermediate_closed_loop=intermediate, shared_v19_tensors=len(v19_state),
        equal_v19_tensors_in_initial_v21=sum(torch.equal(v,before_ppo[k]) for k,v in v19_state.items()),
        added_v21_tensors=sorted(set(before_ppo)-set(v19_state)),
        new_physical_episodes=4+len(intermediate), reused_physical_episodes=4, new_gradient_updates=0,
        protocol=read(folder/"protocol.json"),
        lineage_protocol=read(folder/"lineage/protocol.json") if intermediate else None,
        scope="The environment and intention seeds are paired streams. "
        "Crossing the two timings within each stream isolates the third mover's schedule. "
        "In the wall experiment time and encountered traffic are part of the incoming trajectory. "
        "The receiver retains its own observation-conditioned recurrent state and RNG."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run","lineage","report"))
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=EVIDENCE/"encounter_attribution_01.json")
    args = parser.parse_args()
    if args.stage == "run":
        run(args.folder,args.workers)
    elif args.stage == "lineage":
        lineage(args.folder,args.workers)
    else:
        report(args.folder,args.output)
