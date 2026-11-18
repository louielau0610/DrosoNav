"""Calibrate and physically select a track-specific longitudinal response from frozen v29."""
import argparse
from pathlib import Path
from shutil import copy2

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_attribution import WEIGHTS
from channel_competition.encounter_branches import ROOT
from channel_competition.encounter_curriculum import CORE, GUARDS, evaluate, references
from channel_competition.encounter_learning import read
from channel_competition.object_motion import (
    FlyCommandPaceNetwork, FlyCrossingPaceNetwork, FlyNearCrossingPaceNetwork, FlyPersistentPaceNetwork)
from channel_competition.object_motion_report import export_decisions
from channel_competition.retention_learning import EVIDENCE, save_student
from common.experiment import save_json
from common.go2.localization import DT


def identical_trajectory(left, right):
    with np.load(left["source"]) as a, np.load(right["source"]) as b:
        return all(np.array_equal(a[key], b[key]) for key in ("time","command","pose"))


def compare_archived_actions():
    previous = read(EVIDENCE/"object_motion_01.json")
    native = (previous["training"][previous["selected"]]+previous["development"]["episodes"]["v29"]
              +previous["confirmation"]["v29"])
    paths = {(r["task"],r["seed"]):r["source"] for r in native}
    for row in read(EVIDENCE/"encounter_attribution_01.json")["restarts"]:
        src = Path(row["source"])
        paths[(read(src.with_suffix(".json"))["task"],row["seed"])] = str(src)
    for name in ("crossing_pace_01","crossing_pace_near_01","crossing_pace_command_01","crossing_pace_persistent_01"):
        path = EVIDENCE/f"{name}.json"
        evidence = read(path)
        comparisons = {}
        for stage in ("screen","guards"):
            for method,rows in evidence[stage].items():
                group = comparisons.setdefault(method,{})
                for case,row in rows.items():
                    reference = paths[row["task"],row["seed"]]
                    with np.load(reference) as a,np.load(row["source"]) as b:
                        n = min(len(a["time"]),len(b["time"]))
                        np.testing.assert_array_equal(a["time"][:n],b["time"][:n])
                        differences = np.flatnonzero((a["command"][:n]!=b["command"][:n]).any(1))
                        i = int(differences[0]) if len(differences) else n
                        same_prefix_pose = bool(np.array_equal(a["pose"][:i],b["pose"][:i]))
                        record = dict(identical_entire_trajectory=bool(i==len(a["time"])==len(b["time"]) and same_prefix_pose),
                            equal_prefix_ticks=i,identical_prefix_poses=same_prefix_pose,
                            first_action_difference_s=float(b["time"][i]) if i<n else None)
                        if i<n:
                            record.update(v29_command=a["command"][i].tolist(),candidate_command=b["command"][i].tolist())
                    group[case] = record
        evidence["paired_v29_prefixes"] = comparisons
        if name=="crossing_pace_persistent_01":
            torch.set_num_threads(1)
            selected = evidence["screen"][evidence["selection"]["selected"]]
            examples = {k:selected[k] for k in ("early_116001","early_100122")}
            examples.update(new_early=evidence["fresh"]["v30"]["early_restart"],
                            new_crossing=evidence["fresh"]["v30"]["crossing_wall"])
            weights = torch.load(evidence["selected_checkpoint"],map_location="cpu",weights_only=True)
            evidence["decision_replay"] = export_decisions(EVIDENCE/"crossing_pace_persistent_01_replay.npz",
                examples,weights,verification_case="early_116001",extra_fields=("pace_native_forward","crossing_evidence",
                "crossing_shortfall_m","crossing_need","crossing_recruitment","crossing_forward_support"))
        save_json(path,evidence)


def plot_reaction(output):
    import matplotlib.pyplot as plt

    probes = read(EVIDENCE/"encounter_curriculum_01.json")["branches"]
    axes = {r["axis"]:r for r in probes if "axis" in r}
    baseline = axes["forward"]
    switch = baseline["handoff_s"]
    candidate = read(EVIDENCE/"crossing_pace_persistent_01.json")["screen"]["persistent_support"]["early_116001"]
    fig,(speed,gap) = plt.subplots(2,1,sharex=True,figsize=(7.5,5.5),layout="constrained")
    for label,path,color in (("v29",baseline["reference"],"tab:gray"),
                             ("MPPI forward only",axes["forward"]["source"],"tab:blue"),
                             ("MPPI turn only",axes["turn"]["source"],"tab:orange"),
                             ("v30 with track memory",candidate["source"],"seagreen")):
        with np.load(path) as a:
            time = a["time"]
            target = a["object_names"].tolist().index("restart_3")
            distance = np.linalg.norm(a["pose"][:,:2]-a["object_centers"][:,target],axis=1)
            window = time>=22.2
            speed.step(time[window],a["command"][window,0],where="post",color=color,label=label,lw=1.6)
            gap.plot(time[window]+DT,distance[window],color=color,lw=1.8)
            end_distance = distance[-1]
        events = read(Path(path).with_suffix(".json"))["contact_events"]
        if events:
            gap.plot(events[0]["physics_time_s"],end_distance,marker="x",color=color,ms=9,mew=2)
    for ax in (speed,gap):
        ax.axvline(switch,color="black",ls=":",lw=1)
        ax.grid(alpha=.18)
    speed.legend(ncol=4,frameon=False,loc="upper center",fontsize=8)
    speed.set(ylabel="Forward command (m/s)",ylim=(-.11,1.12))
    gap.set(xlim=(22.25,25.3),xlabel="Simulation time (s)",ylabel="Center distance to mover (m)")
    fig.suptitle("Early restart, seed 116001\nIdentical v29 prefix until 22.64 s   ·   × actual contact",fontsize=13)
    fig.savefig(output,dpi=155)
    plt.close(fig)


def render_selected(folder):
    from common.go2.clearance_audit import audit
    from common.go2.comparison_video import compose
    from common.go2.simulation_video import render

    name = read(folder/"selection.json")["selected"]
    candidate = read(folder/"screen.json")[name]["early_116001"]
    target = folder/"video"
    target.mkdir(exist_ok=True)
    source = Path(candidate["source"])
    gap, video = target/"v30_gap",target/"v30.mp4"
    audit(source,gap)
    render(source,video,"v30",gap.with_suffix(".npz"))
    parent = next(p for p in read(Path("channel_competition/results/object_motion_01/video/panels.json"))
                  if p["name"]=="v29")
    panels = [parent,dict(name="v30",label="v30 逐对象保持前进响应",source=str(source),
                          audit=str(gap.with_suffix(".npz")),video=str(video))]
    save_json(target/"panels.json",panels)
    compose(target/"panels.json",target/"early_restart.mp4",Path("C:/Windows/Fonts/msyh.ttc"),
        title="22.2 秒重启时的前进响应",subtitle="种子 116001　同足式 Go2　同一仿真时钟",
        footer="已见开发回合。相同启动时刻的另一条种子仍发生碰撞。")


@torch.no_grad()
def run(folder, workers, mode="onset"):
    folder.mkdir(parents=True)
    torch.set_num_threads(1)
    paired = read(EVIDENCE/"encounter_attribution_01.json")
    branch = next(r for r in read(folder.parent/"branches/branches.json") if r.get("marker")=="positive_target_contrast")
    source = Path(branch["reference"])
    trace = read(source.with_name(source.stem+"_neural.json"))
    first = next(s for s in trace if s["time_s"] == branch["handoff_s"])
    target_slot = first["evaluation_object_names"].index("restart_3")
    parent = model_from_checkpoint(torch.load(WEIGHTS["v29"],map_location="cpu",weights_only=True))
    network = {"onset":FlyCrossingPaceNetwork,"near":FlyNearCrossingPaceNetwork,
               "command":FlyCommandPaceNetwork,"persistent":FlyPersistentPaceNetwork}[mode]
    model = network(parent.p)
    model.load_state_dict({**model.state_dict(),**parent.state_dict()})
    objects = torch.tensor(first["objects"])[None]
    scale = model.crossing_evidence(objects)[0,target_slot]
    if scale <= 0.:
        raise ValueError("The matched branching state has no positive crossing cue.")
    model.crossing_scale.copy_(scale)
    cases = read(folder.parent/"plan.json")["cases"]
    early,seed = cases["early_restart"]
    other = next(r for r in paired["restarts"] if r["seed"]!=early["seed"] and r["onset_s"]==22.2)
    screen_cases = dict(early_116001=(early,seed),early_100122=(dict(early,seed=other["seed"]),other["intent_seed"]))
    active = read(EVIDENCE/"restart_response_01.json")["recruitment_fit"]["confirmation"]
    guard_cases = {k:cases[k] for k in (*CORE[:2],*GUARDS)}
    guard_cases["reactive_right"] = next(pair for pair in active if pair[0]["seed"]==117002)
    guard_cases["crossing_wall"] = cases["crossing_wall"]
    if mode!="onset":
        screen_cases["safe_crossing"] = guard_cases.pop("safe_crossing")
    fresh_cases = {key:(dict(cases[key][0],seed=118201+i),118301+i)
                   for i,key in enumerate(("four_walls","early_restart","crossing_wall"))}
    plan = dict(parent=str(WEIGHTS["v29"]), calibration_source=str(source), calibration_time_s=first["time_s"],
        crossing_scale=float(scale), gain_levels={"release":1.,"support":2.} if mode=="onset" else {mode+"_support":2.},
        activation={"onset":"per-object onset", "near":"v29 per-object approach and onset",
                    "command":"v29 approach and onset with crossing shortfall at native forward speed",
                    "persistent":"Retain the largest observed native-speed shortfall while the same track recruits a crossing response"}[mode],
        screen=screen_cases, guards=guard_cases,
        fresh=fresh_cases, selection="Prefer more early successes with the 116001 causal branch required. "
        "Require both original static trajectories, all previously safe guard passages, and prefer smaller gain on ties.",
        fitting="One sensory scale from the archived first positive target contrast. Two gains compared in closed-loop. "
        "The planner contributed no deployment weights, training targets or controller commands to these candidates.")
    save_json(folder/"plan.json",plan)
    models = {}
    for name,gain in plan["gain_levels"].items():
        model.pace_gain.fill_(gain)
        models[name] = folder/f"{name}.pt"
        save_student(models[name],model,dict(parent=str(WEIGHTS["v29"]),crossing_scale=float(scale),
                     pace_gain=gain,method="Closed-loop parameter search",
                     inherited_tensors=len(parent.state_dict()),gradient_updates=0))
    screen = evaluate(folder,"screen",models,screen_cases,workers)
    eligible = {name:models[name] for name,rows in screen.items() if rows["early_116001"]["safe"]
                and ("safe_crossing" not in rows or rows["safe_crossing"]["safe"])}
    save_json(folder/"screen.json",screen)
    guards = evaluate(folder,"guards",eligible,guard_cases,workers) if eligible else {}
    refs = references({k:cases[k] for k in (*CORE,*GUARDS)})["v29"]
    qualified = []
    static_match = {}
    for name,rows in guards.items():
        static_match[name] = {key:identical_trajectory(rows[key],refs[key]) for key in CORE[:2]}
        if all(static_match[name].values()) and all(r["safe"] for k,r in rows.items() if k!="crossing_wall"):
            qualified.append(name)
    choice = max(qualified,key=lambda name:(sum(r["safe"] for r in screen[name].values()),
                 guards[name]["crossing_wall"]["safe"],-plan["gain_levels"][name])) if qualified else None
    experiment = "crossing_pace_01" if mode=="onset" else f"crossing_pace_{mode}_01"
    output = Path("channel_competition/models")/experiment
    output.mkdir(parents=True,exist_ok=True)
    for name,path in models.items():
        copy2(path,output/path.name)
    selection = dict(eligible=list(eligible), qualified=qualified, selected=choice, static_exact=static_match)
    save_json(folder/"selection.json",selection)
    fresh = {}
    if choice:
        methods = {name:WEIGHTS[name] for name in ("v15","v21","v29")}
        methods["v30"] = models[choice]
        fresh = evaluate(folder,"fresh",methods,fresh_cases,workers)
    evidence = dict(plan=plan,screen=screen,guards=guards,selection=selection,fresh=fresh,
        checkpoints={k:(output/p.name).as_posix() for k,p in models.items()},
        selected_checkpoint=(output/models[choice].name).as_posix() if choice else None,
        new_gradient_updates=0, new_physical_episodes=dict(screen=sum(map(len,screen.values())),
            guards=sum(map(len,guards.values())),fresh=sum(map(len,fresh.values()))))
    save_json(EVIDENCE/f"{experiment}.json",evidence)
    print("Pace selection",selection,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--require-approach",action="store_true",
                        help="Use the original v29 approach activity as well as positive onset.")
    parser.add_argument("--command-conditioned",action="store_true",
                        help="Also require a predicted shortfall at the current forward command.")
    parser.add_argument("--retain-need",action="store_true",help="Hold shortfall evidence for the duration of each active crossing.")
    parser.add_argument("--plot",action="store_true",help="Draw the four recorded responses from the matched prefix.")
    parser.add_argument("--video",action="store_true",help="Render the selected early restart and the archived v29 counterpart.")
    parser.add_argument("--prefix-report",action="store_true",help="Compare each completed development run against archived v29.")
    args=parser.parse_args()
    mode = ("persistent" if args.retain_need else "command" if args.command_conditioned
            else "near" if args.require_approach else "onset")
    folder = args.folder or ROOT/("pace" if mode=="onset" else f"pace_{mode}")
    if args.prefix_report:
        compare_archived_actions()
    elif args.video:
        render_selected(folder)
    elif args.plot:
        plot_reaction(EVIDENCE/"crossing_pace_01_reaction.png")
    else:
        run(folder,args.workers,mode)
