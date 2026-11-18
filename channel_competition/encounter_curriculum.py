"""Matched static and mixed physical PPO from the bounded pre-training actor."""
import argparse
from pathlib import Path
from shutil import copy2

import numpy as np

from channel_competition.encounter_attribution import WEIGHTS
from channel_competition.encounter_branches import ROOT
from channel_competition.encounter_learning import read
from channel_competition.object_motion_learning import check_cases, run_batch
from channel_competition.physical_learning import train
from channel_competition.retention_learning import EVIDENCE
from common.experiment import save_json
from common.go2.localization import DT


ARMS = ("static", "mixed")
CORE = ("four_walls", "eight_walls", "early_restart", "crossing_wall")
GUARDS = ("late_restart", "safe_crossing", "original_restart")
OUTPUT = Path("channel_competition/models/encounter_curriculum_01")


def prepare(folder):
    recorded = read(EVIDENCE/"object_motion_01.json")
    late, early, crossing = recorded["fit_plan"]["training"]
    confirmation = read(EVIDENCE/"restart_response_01.json")["recruitment_fit"]["confirmation"]
    wall = next(pair for pair in confirmation if pair[0]["seed"] == 117004)
    original, _, four, eight = check_cases()
    cases = dict(zip(CORE+GUARDS, (four,eight,early,wall,late,crossing,original), strict=True))
    static = {c["spec"]["name"]:c for c in read(EVIDENCE/"population_readout_01_cases.json")["training"]}
    common = [four[0], eight[0]]
    courses = dict(static=common+[static["new_density_mirror"],static["slanted_8s_right"]],
                   mixed=common+[early[0], wall[0]])
    folder.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        save_json(folder/f"{arm}_courses.json", courses[arm])
    # All training collections draw fresh environment and intent streams.
    save_json(folder/"plan.json",dict(cases=cases, training_courses=courses, initial=str(WEIGHTS["v21_before_ppo"]),
        seed=118101, collections=2, episodes_per_collection=4, proposal_epochs=3, critic_steps=24,
        learning_rate_scale=.2, sensing="Timestamped anonymous detections with remembered box axes in both arms",
        intervention="Replace two of four static courses by early restart and interleaved crossing. "
        "Keep the shared static courses at the same indices, with identical shuffles and random streams.",
        comparison="Compare both saved updates of both arms on the same two static and two mixed development cases.",
        selection="Rank joint safe completions after retaining both static tasks. Break ties by static time. "
        "Measure the other three known mixed cases for each candidate that passes both static tasks and gains "
        "a core mixed success over v29. Only freeze a candidate retaining all three guards.",
        confirmation="If a candidate qualifies, compare it to frozen v15, v21 and v29 on three new paired streams "
        "for four walls, early restart and interleaved crossing. These are new seeds of known layouts.",
        deadline_train_s=90., deadline_evaluation_s=110.))


def learn(folder, arm, workers):
    plan = read(folder/"plan.json")
    train(folder/arm, WEIGHTS["v21_before_ppo"], updates=plan["collections"], batch=plan["episodes_per_collection"],
          workers=workers, seed=plan["seed"], balanced=True, training_cases=folder/f"{arm}_courses.json",
          heading_cue="object_axis", align_start=True, deadline=plan["deadline_train_s"],
          rate_scale=plan["learning_rate_scale"], credit_mode="episode", critic_steps=plan["critic_steps"],
          critic_prefit_first=True, ppo_epochs=plan["proposal_epochs"], associate_detections=True)


def checkpoints(folder):
    return {f"{arm}_{n}":folder/arm/path for arm in ARMS for n,path in
            ((1,"collection_02.pt"), (2,"controller.pt"))}


def references(cases):
    prior = read(EVIDENCE/"object_motion_01.json")
    refs = {}
    for method in ("v15","v21","v29"):
        trained = prior["selected"] if method=="v29" else method
        rows = prior["training"][trained]+prior["development"]["episodes"][method]+prior["confirmation"][method]
        indexed = {(r["task"],r["seed"],r["intent_seed"]):r for r in rows}
        refs[method] = {key:indexed[(c["spec"]["name"],c["seed"],intent)] for key,(c,intent) in cases.items()
                        if (c["spec"]["name"],c["seed"],intent) in indexed}
    return refs


def measured(row):
    record = read(Path(row["source"]).with_suffix(".json"))
    result = dict(row)
    target = next((obj for obj in record["spec"]["objects"] if obj["name"]=="restart_3"),None)
    if target is not None:
        onset = target["motion"]["times"][1]
        passage = record["true_object_passages"]["restart_3"]["first_tail_clear_s"]
        with np.load(row["source"]) as a:
            time = a["time"]+DT
            selected = (time >= onset) & (time <= (row["time_s"] if passage is None else passage))
            idx = a["object_names"].tolist().index("restart_3")
            distances = np.linalg.norm(a["pose"][selected,:2]-a["object_centers"][selected,idx],axis=1)
        result["restart"] = dict(onset_s=onset, first_tail_clear_s=passage,
            passed_before_onset=passage is not None and passage < onset,
            min_center_distance_after_onset_before_tail_m=float(distances.min()) if len(distances) else None)
    return result


def evaluate(folder, stage, models, cases, workers):
    rows = run_batch(folder/stage, models, list(cases.values()), workers=workers)
    return {name:{key:measured(row) for key,row in zip(cases,values,strict=True)} for name,values in rows.items()}


def static_score(rows):
    static = [rows[key] for key in CORE[:2]]
    return (sum(r["safe"] for r in static), -sum(r["time_s"] if r["safe"] else 110. for r in static))


def joint_score(rows):
    count, time_score = static_score(rows)
    return (count == 2, sum(rows[k]["safe"] for k in CORE), time_score)


def compare(folder, workers):
    cases = read(folder/"plan.json")["cases"]
    models = checkpoints(folder)
    core = evaluate(folder, "core", models, {k:cases[k] for k in CORE}, workers)
    save_json(folder/"core.json",core)
    old_wall = read(EVIDENCE/"encounter_attribution_01.json")["intermediate_closed_loop"]["v21_before_ppo"]
    initial = evaluate(folder, "initial_core", {"initial":WEIGHTS["v21_before_ppo"]},
                       {k:cases[k] for k in CORE if k!="crossing_wall"}, workers)["initial"]
    initial["crossing_wall"] = old_wall
    save_json(folder/"initial_core.json",initial)
    refs = references(cases)
    eligible = {key:models[key] for key,rows in core.items()
                if static_score(rows)[0]==2 and joint_score(rows)>joint_score(refs["v29"])
                and any(rows[k]["safe"] and not refs["v29"][k]["safe"] for k in CORE[2:])}
    guards = evaluate(folder, "guards", eligible, {k:cases[k] for k in GUARDS}, workers) if eligible else {}
    save_json(folder/"guards.json",guards)
    qualified = [name for name,rows in guards.items() if all(row["safe"] for row in rows.values())]
    choice = max(qualified, key=lambda name:joint_score(core[name])) if qualified else None
    selection = dict(static_only_choice=max(core,key=lambda n:static_score(core[n])),
        joint_core_choice=max(core,key=lambda n:joint_score(core[n])), guard_eligible=list(eligible),
        qualified=qualified, selected=choice)
    if choice:
        copy2(models[choice], folder/"selected.pt")
    save_json(folder/"selection.json",selection)
    print(selection,flush=True)


def confirm(folder,workers):
    if read(folder/"selection.json")["selected"] is None:
        return {}
    cases = read(folder/"plan.json")["cases"]
    fresh = {key:(dict(cases[key][0],seed=118201+i),118301+i) for i,key in
             enumerate(("four_walls","early_restart","crossing_wall"))}
    models = {key:WEIGHTS[key] for key in ("v15","v21","v29")}
    models["candidate"] = folder/"selected.pt"
    save_json(folder/"fresh_plan.json",fresh)
    result = evaluate(folder,"fresh",models,fresh,workers)
    save_json(folder/"fresh.json",result)
    return result


def finalize(folder):
    plan = read(folder/"plan.json")
    core, guards, selection = (read(folder/f"{n}.json") for n in ("core","guards","selection"))
    fresh = read(folder/"fresh.json") if selection["selected"] else {}
    training = {arm:dict(costs=read(folder/arm/"completion.json"), history=read(folder/arm/"learning.json"))
                for arm in ARMS}
    for arm,entry in training.items():
        entry["episodes"] = [measured(dict(task=r["task"], seed=r["seed"], source=r["source"],
            sampling_mode=r["controller_budget"]["sampling_mode"], safe=r["safe_completed"], time_s=r["elapsed_s"],
            collision=r["collision"], boundary=r["footprint_boundary_violation"], tilt=r["tilt_violation"]))
            for batch in sorted((folder/arm).glob("update_*/episodes.json")) for r in read(batch)]
    models = checkpoints(folder)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for key,source in models.items():
        copy2(source,OUTPUT/f"{key}.pt")
    refs = {n:{k:measured(r) for k,r in group.items()} for n,group in references(plan["cases"]).items()}
    refs["initial"] = read(folder/"initial_core.json")
    branches = read(folder/"branches/branches.json")+read(folder/"axes/branches.json")
    for branch in branches:
        if branch["after"] == "mppi":
            with np.load(branch["reference"]) as original:
                index = np.flatnonzero(original["time"] >= branch["handoff_s"])[0]
                branch["original_first_command"] = original["command"][index].tolist()
    save_json(EVIDENCE/"encounter_curriculum_01.json",dict(plan=plan, branches=branches, training=training,
        core=core, guards=guards, selection=selection, fresh=fresh, references=refs,
        checkpoints={name:(OUTPUT/f"{name}.pt").as_posix() for name in models},
        selected_checkpoint=(OUTPUT/f"{selection['selected']}.pt").as_posix() if selection["selected"] else None,
        reused_initial_core=1,
        new_physical_episodes=dict(branches=len(branches),training=sum(v["costs"]["physical_episodes"] for v in training.values()),
            core=sum(map(len,core.values())),initial_core=3,
            guards=sum(map(len,guards.values())),fresh=sum(map(len,fresh.values())))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","static","mixed","compare","confirm","finalize"))
    parser.add_argument("--folder",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.folder)
    elif args.stage in ARMS:
        learn(args.folder,args.stage,args.workers)
    elif args.stage == "compare":
        compare(args.folder,args.workers)
    elif args.stage == "confirm":
        confirm(args.folder,args.workers)
    else:
        finalize(args.folder)
