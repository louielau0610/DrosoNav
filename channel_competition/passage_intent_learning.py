"""Causal intent exchanges and selective learning at the entrance to a narrow passage."""
import argparse
import math
from copy import deepcopy
from pathlib import Path
from shutil import copy2

import torch

from channel_competition.crossing_choice_learning import development, switch_trials
from channel_competition.encounter_curriculum import evaluate
from channel_competition.encounter_attribution import WEIGHTS
from channel_competition.encounter_learning import read
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.passage_intent import FlyPassageIntentNetwork, FlySurfacePassageIntentNetwork
from channel_competition.passage_response_learning import decisions
from channel_competition.retention_learning import EVIDENCE, save_student
from common.experiment import save_json


RUN = Path("channel_competition/results/passage_intent_01")
ARCHIVE = EVIDENCE / "crossing_choice_01.json"
PARENT = Path("channel_competition/models/crossing_choice_01/turn.pt")
KEYS = ("restart_left", "restart_118202")


def cases(archive):
    plan = archive["confirmation_plan"]
    return {**development(), **plan["mixed"],
            **{"new_"+key:value for key,value in plan["static"].items()}}


def parents(folder, workers, archive):
    original = dict(restart_left=archive["confirm_mixed"]["v33"]["restart_left"],
                    restart_118202=archive["selection"]["episodes"]["restart_118202"])
    for row in original.values():
        row["source"] = row["source"].replace("\\", "/")
    missing = {key:cases(archive)[key] for key,row in original.items()
               if not Path(row["source"]).is_file()}
    if missing:
        rebuilt = evaluate(folder, "parents", {"v33":PARENT}, missing, workers)["v33"]
        for key,row in rebuilt.items():
            if (row["safe"],row["time_s"]) != (original[key]["safe"],original[key]["time_s"]):
                raise ValueError(f"Regenerated v33 episode differs for {key}")
        original.update(rebuilt)
    return original


def exchanges(folder, workers):
    archive = read(ARCHIVE)
    rows = parents(folder, workers, archive)
    trials = []
    traces = {key:decisions(row) for key,row in rows.items()}
    for cut in (20.44, 21.54, 22.94):
        for acting,donor in zip(KEYS,reversed(KEYS)):
            row = rows[acting]
            def held(key):
                return next(s["intent"][0] for s in reversed(traces[key]) if s["time_s"] < cut-1e-6)
            trials.append(dict(first="v33", first_checkpoint=PARENT.as_posix(), after="v33", checkpoint=PARENT.as_posix(),
                reference=row["source"], intent_seed=row["intent_seed"], switch_s=cut,
                original_intent=held(acting), receiving_intent=held(donor), condition=acting, donor=donor,
                record_stations=[13.4, 14.2, 14.9, 15.3]))
    return switch_trials(folder,trials,workers,"exchange")


def fit(folder):
    """Fit the retained magnitude to successful same-prefix interventions before the restart."""
    results = read(folder/"exchange.json")
    examples = [r for r in results if r["condition"] == "restart_left" and r["safe"] and r["handoff_s"] < 22.2]
    if not examples:
        raise ValueError("No successful early exchange supplied a target.")
    parent = model_from_checkpoint(torch.load(PARENT, map_location="cpu", weights_only=True))
    model = FlyPassageIntentNetwork(parent.p)
    model.load_state_dict({**model.state_dict(), **parent.state_dict()})
    model.requires_grad_(False)
    model.raw_held_limit.requires_grad_(True)
    held = torch.tensor([[r["original_intent"]] for r in examples])
    targets = torch.tensor([[r["receiving_intent"]] for r in examples])
    optimizer = torch.optim.LBFGS([model.raw_held_limit], line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        output = model.retained_intent(held, torch.ones(len(held),2))
        loss = (output-targets).square().mean()
        loss.backward()
        return loss

    optimizer.step(objective)
    fit_info = dict(parent=PARENT.as_posix(), examples=[dict(time_s=r["handoff_s"], seed=r["seed"],
        original=r["original_intent"], successful=r["receiving_intent"]) for r in examples],
        limit=float(torch.nn.functional.softplus(model.raw_held_limit).detach()),
        optimizer="L-BFGS, squared retained intent error at full activity", trainable_parameters=1,
        iterations=optimizer.state[model.raw_held_limit]["n_iter"],
        gradient_evaluations=optimizer.state[model.raw_held_limit]["func_evals"])
    save_json(folder/"fit.json", fit_info)
    for label in ("flanks","global"):
        model.global_contraction.fill_(float(label=="global"))
        save_student(folder/(label+".pt"), model, dict(**fit_info, condition=label))


def fit_surface(folder):
    """Discriminate the intervened restart states from activations in the two regressed static rollouts."""
    parent = torch.load(folder/"flanks.pt",map_location="cpu",weights_only=True)
    model = FlySurfacePassageIntentNetwork(model_from_checkpoint(parent).p)
    model.load_state_dict({**model.state_dict(), **parent["model"]})
    model.requires_grad_(False)
    model.section_limit_m.requires_grad_(True)
    early = [r for r in read(folder/"exchange.json") if r["condition"]=="restart_left" and r["safe"]]
    cuts = [r["handoff_s"] for r in early]
    failures = read(folder/"flanks_full.json")["episodes"]
    groups = {}
    for key,row in (("restart_left",dict(source=early[0]["reference"])),
                    ("four_walls_118201",failures["four_walls_118201"]),("new_four_walls",failures["new_four_walls"])):
        trace = decisions(row)
        gaps, times = [], []
        for prev,step in zip(trace,trace[1:]):
            t = step["time_s"]
            if key=="restart_left":
                if min(abs(t-cut) for cut in cuts)>1e-6:
                    continue
            elif abs(step["held_intent_change"][0]) <= .05:
                continue
            with torch.no_grad():
                boxes = torch.tensor([step["objects"]])
                y, pairs, center, angle = model.flank_pairs(boxes,torch.tensor([step["motion_reliability"]]))
                mask = (y * prev["intent"][0] > 0.)[:,:,None]
                strongest = (pairs*mask).flatten().argmax()
                gaps.append(model.section_gaps(boxes,center,angle).flatten()[strongest].item())
            times.append(t)
        groups[key] = dict(times=times, gaps_m=gaps)
    width = torch.nn.functional.softplus(model.raw_body_extent)[1].detach()
    optimizer = torch.optim.LBFGS([model.section_limit_m],line_search_fn="strong_wolfe")
    def objective():
        optimizer.zero_grad()
        losses = []
        for key,group in groups.items():
            logits = (model.section_limit_m-torch.tensor(group["gaps_m"])) / (width/3.)
            target = float(key=="restart_left")
            losses.append((.5 if target else .25)*torch.nn.functional.binary_cross_entropy_with_logits(
                          logits,torch.full_like(logits,target)))
        loss = sum(losses)
        loss.backward()
        return loss
    optimizer.step(objective)
    record = dict(parent="flanks", section_limit_m=model.section_limit_m.item(), groups=groups,
        optimizer="Balanced logistic loss on normal-projected gaps. Width = learned body half-width / 3.",
        iterations=optimizer.state[model.section_limit_m]["n_iter"],
        gradient_evaluations=optimizer.state[model.section_limit_m]["func_evals"])
    save_json(folder/"surface_fit.json",record)
    save_student(folder/"surface.pt",model,dict(parent=parent["training"], section_limit_m=record["section_limit_m"]))


def evaluate_stage(folder, label, models, panel, workers):
    rows = evaluate(folder,label,models,panel,workers)
    save_json(folder/(label+".json"), rows)
    return rows


def screen(folder, workers):
    known = cases(read(ARCHIVE))
    keys = (*KEYS, "restart_100122", "crossing_a", "crossing_left", "four_walls")
    evaluate_stage(folder, "screen", {k:folder/(k+".pt") for k in ("flanks","global")},
                   {k:known[k] for k in keys},workers)


def global_static(folder, workers):
    known = cases(read(ARCHIVE))
    evaluate_stage(folder,"global_static",{"global":folder/"global.pt"},
                   {k:known[k] for k in ("four_walls_118201","new_four_walls")},workers)


def guards(folder, workers, model):
    archive = read(ARCHIVE)
    known = cases(archive)
    subset = read(folder/"screen.json").get(model,{})
    if model=="global":
        subset = {**subset, **read(folder/"global_static.json")["global"]}
    extra = evaluate_stage(folder,"guards_"+model,{model:folder/(model+".pt")},
                           {k:v for k,v in known.items() if k not in subset},workers)
    rows = {**subset, **extra[model]}
    parent = {**archive["selection"]["episodes"], **archive["confirm_mixed"]["v33"],
              **{"new_"+k:v for k,v in archive["confirm_static"]["v33"].items()}}
    save_json(folder/(model+"_full.json"), dict(episodes=rows, parent_count=sum(r["safe"] for r in parent.values()),
        passed=sum(r["safe"] for r in rows.values()), rescued=[k for k in rows if rows[k]["safe"] and not parent[k]["safe"]],
        lost=[k for k in rows if not rows[k]["safe"] and parent[k]["safe"]]))


def matched(folder, workers, model):
    rows = read(folder/"exchange.json")
    trials = []
    for row in rows:
        if row["switch_s"] == 20.44 or (row["condition"] == "restart_left" and row["switch_s"] == 21.54):
            trials.append(dict(first="v33", first_checkpoint=PARENT.as_posix(), after=model,
                checkpoint=(folder/(model+".pt")).as_posix(), reference=row["reference"],
                intent_seed=row["intent_seed"], switch_s=row["switch_s"], condition=row["condition"],
                record_stations=row["record_stations"]))
    switch_trials(folder,trials,workers,"matched_"+model)


def freeze(folder, model):
    archive = read(ARCHIVE)
    guard = read(folder/(model+"_full.json"))
    if guard["lost"] or not guard["rescued"]:
        raise ValueError("The candidate has not retained v33's successes while rescuing 120203.")
    output = Path("channel_competition/models/passage_intent_01") if folder.resolve()==RUN.resolve() else folder/"models"
    output.mkdir(exist_ok=True)
    frozen = output/(model+".pt")
    copy2(folder/(model+".pt"), frozen)
    for label in ("global","flanks"):
        copy2(folder/(label+".pt"),output/(label+".pt"))
    mixed, static = {}, {}
    plan = archive["confirmation_plan"]
    for i,side in enumerate(("left","right")):
        base = deepcopy(plan["mixed"]["restart_"+side][0])
        base["seed"] = 123501+i
        mixed["restart_"+side] = [base,123601+i]
        changed = deepcopy(base)
        wall = next(o for o in changed["spec"]["objects"] if o["name"]=="wall_5")
        # Move the inner tip by the observed 0.16 m approach offset. Keep the outer tip fixed.
        wall["center"][1] -= math.copysign(.08,wall["center"][1])
        wall["half_size"][1] += .08
        changed["spec"]["name"] += "_inner_tip_16cm"
        mixed["longer_wall_"+side] = [changed,123601+i]
        cross = deepcopy(plan["mixed"]["crossing_"+side][0])
        mixed["crossing_"+side] = [dict(cross,seed=123503+i),123603+i]
    for i,(key,(original,_)) in enumerate(plan["static"].items()):
        static[key] = [dict(original,seed=123505+i),123605+i]
    save_json(folder/"freeze.json",dict(selected=model, checkpoint=frozen.as_posix(), mixed=mixed, static=static,
        rule="Full safe passage first. Four new mixed stream pairs (paired fifth-wall extension in each restart), "
             "two separate static streams. Same intent and environment streams across methods.",
        selection="Prefer sensory-conditioned contraction on a tied core screen, require all previous successes."))


def confirm(folder, workers):
    plan = read(folder/"freeze.json")
    models = {"v33":PARENT,"v34":Path(plan["checkpoint"])}
    evaluate_stage(folder,"confirm_mixed",{**models,"v15":WEIGHTS["v15"]},plan["mixed"],workers)
    evaluate_stage(folder,"confirm_static",{**models,"v21":WEIGHTS["v21"]},plan["static"],workers)


def compare_global(folder, workers):
    plan = read(folder/"freeze.json")
    panel = {**plan["mixed"],**plan["static"]}
    evaluate_stage(folder,"compare_global",{"global":folder/"global.pt"},panel,workers)


def transfers(folder, workers):
    plan = read(folder/"freeze.json")
    static = read(folder/"confirm_static.json")["v34"]["four_walls"]
    passage = read(Path(static["source"]).with_suffix(".json"))["true_object_passages"]["wall_1"]
    trials = [dict(first="surface",first_checkpoint=plan["checkpoint"],after="global",
        checkpoint=(folder/"global.pt").as_posix(),reference=static["source"],intent_seed=static["intent_seed"],
        switch_s=cut, record_stations=[3.,4.3,6.2],condition="four_walls")
        for cut in (passage["first_tail_clear_s"],static["time_s"]/2.)]
    cross = read(folder/"global_full.json")["episodes"]["new_phase_right"]
    trials.append(dict(first="global",first_checkpoint=(folder/"global.pt").as_posix(),after="surface",
        checkpoint=plan["checkpoint"],reference=cross["source"],intent_seed=cross["intent_seed"],
        station=13., record_stations=[13.,14.2,15.3],condition="new_phase_right"))
    switch_trials(folder,trials,workers,"transfer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("exchange","fit","screen","guards","matched","surface","freeze","confirm",
                                         "global-static","compare-global","transfer"))
    parser.add_argument("--model", default="flanks")
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.stage=="fit":
        fit(args.folder)
    elif args.stage=="surface":
        fit_surface(args.folder)
    elif args.stage=="freeze":
        freeze(args.folder, args.model)
    elif args.stage in ("guards","matched"):
        {"guards":guards,"matched":matched}[args.stage](args.folder, args.workers, args.model)
    else:
        {"exchange":exchanges, "screen":screen, "confirm":confirm,
         "global-static":global_static,"compare-global":compare_global,"transfer":transfers}[args.stage](args.folder, args.workers)
