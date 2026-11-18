"""Matched Go2 experiments between a wall exit and the next transverse encounter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from shutil import copy2

import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.crossing_choice import FlyCrossingChoiceNetwork
from channel_competition.encounter_attribution import WEIGHTS
from channel_competition.encounter_branches import run_branch
from channel_competition.encounter_curriculum import evaluate
from channel_competition.encounter_learning import read
from channel_competition.five_method_comparison import crossing
from channel_competition.object_motion_report import pair_paths
from channel_competition.passage_response_learning import decisions
from channel_competition.restart_learning import restart_case
from channel_competition.retention_learning import EVIDENCE, save_student
from common.experiment import save_json
from common.go2.response import load_response


RUN = Path("channel_competition/results/crossing_choice_01")
PREVIOUS = EVIDENCE/"passage_response_01.json"
SOURCE_MODELS = Path("channel_competition/models/passage_response_01")
PARENTS = dict(v30=WEIGHTS["v30"], v31=SOURCE_MODELS/"opponent_fit.pt", v32=SOURCE_MODELS/"contact_direction.pt",
               margin=SOURCE_MODELS/"margin_direction.pt")
STATIONS = (11.6, 12.6, 13., 13.4, 14.2)


def development():
    old = read(PREVIOUS)
    pace = read(EVIDENCE/"crossing_pace_persistent_01.json")["plan"]
    return dict(old["gain_screen_protocol"]["cases"], **pace["guards"], safe_crossing=pace["screen"]["safe_crossing"],
                four_walls_118201=pace["fresh"]["four_walls"], **old["confirmation_before_unblinding"]["cases"])


def prior(folder):
    archive = read(PREVIOUS)
    index = folder/"parent_sources.json"
    if index.exists():
        paths = read(index)

        def relocate(item):
            if isinstance(item, dict):
                if "source" in item:
                    item["source"] = paths.get(item["source"], item["source"])
                for value in item.values():
                    relocate(value)
            elif isinstance(item, list):
                for value in item:
                    relocate(value)
        relocate(archive)
    return archive


def parents(folder, workers):
    """Rebuild only missing older neural trajectories on a checkout without the raw results."""
    archive = read(PREVIOUS)
    cases = development()
    hard = archive["directional_wall_readout"]["candidate"]
    wall = archive["uncertainty_screen"]
    need = {"v30":{"crossing_a":archive["confirmation"]["v30"]["crossing_a"]},
            "v31":{**{k:archive["selection"]["candidate"][k] for k in ("four_walls","eight_walls","four_walls_118201")},
                   "crossing_a":archive["confirmation"]["v31"]["crossing_a"]},
            "v32":{k:hard[k] for k in ("crossing_a","crossing_advanced","restart_100122","restart_118202")},
            "margin":dict(crossing_a=wall["wall_119203"], crossing_advanced=wall["crossing_advanced"],
                          crossing_wall=wall["wall_117004"])}
    paths = {}
    for label,group in need.items():
        missing = {}
        for key,row in group.items():
            path = Path(row["source"].replace("\\","/"))
            if path.exists():
                paths[row["source"]] = path.as_posix()
            else:
                missing[key] = cases[key]
        if missing:
            recreated = evaluate(folder, "parent_"+label, {label:PARENTS[label]}, missing, workers)[label]
            for key,row in recreated.items():
                expected = group[key]
                if (row["safe"],row["time_s"]) != (expected["safe"],expected["time_s"]):
                    raise ValueError(f"The regenerated {label} record for {key} differs from the archived outcome.")
                paths[expected["source"]] = row["source"]
    save_json(folder/"parent_sources.json", paths)


def switch_trials(folder, trials, workers, stage):
    save_json(folder/(stage+"_plan.json"), trials)
    jobs = [(folder/f"{stage}{i:02d}", trial) for i,trial in enumerate(trials, 1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_branch, jobs))
    save_json(folder/(stage+".json"), rows)
    return rows


def handoff(before, after, row, station, checkpoint):
    return dict(first=before, first_checkpoint=str(PARENTS[before]), after=after, checkpoint=str(checkpoint),
                reference=row["source"], intent_seed=row["intent_seed"], station=station, record_stations=STATIONS)


def switches(folder, workers):
    previous = prior(folder)
    trials = []
    safe = previous["confirmation"]["v30"]["crossing_a"]
    failed = previous["directional_wall_readout"]["candidate"]
    for station in (11.6, 13.0):
        trials.append(handoff("v30","v32",safe,station,PARENTS["v32"]))
        trials.append(handoff("v32","v30",failed["crossing_a"],station,PARENTS["v30"]))
    trials.append(handoff("v32","v30",failed["crossing_advanced"],13.0,PARENTS["v30"]))
    switch_trials(folder, trials, workers, "switch")


@torch.no_grad()
def pathways(folder, workers):
    previous = prior(folder)["directional_wall_readout"]["candidate"]
    anchors = ("crossing_a", "crossing_advanced")
    trials = []
    for mode in ("native_travel", "native_turn", "both_native"):
        model = model_from_checkpoint(torch.load(PARENTS["v32"], map_location="cpu", weights_only=True))
        if mode in ("native_travel", "both_native"):
            model.passage_drive_gain.zero_()
            model.passage_opponent_gain.zero_()
        if mode in ("native_turn", "both_native"):
            model.passage_turn_gain.zero_()
        path = folder/(mode+".pt")
        save_student(path, model, dict(parent=str(PARENTS["v32"]), diagnostic=mode))
        for key in anchors:
            trials.append(handoff("v32", mode, previous[key], 13.0, path))
    switch_trials(folder, trials, workers, "axes")


def train_choice(folder):
    torch.set_num_threads(1)
    previous = prior(folder)
    axes = read(folder/"axes.json")
    wait = [s for s in axes if s["after"] == "both_native"]
    if not all(s["safe"] for s in wait):
        raise ValueError("Withdrawing both extra responses did not give a safe training alternative.")
    hard = previous["directional_wall_readout"]["candidate"]
    examples = [(k, hard[k], "crossing_3", arm["handoff_s"], 1.) for k,arm in zip(
        ("crossing_a", "crossing_advanced"), wait, strict=True)]
    examples += [(k, hard[k], "restart_3", 22.2, 0.) for k in ("restart_100122", "restart_118202")]
    parent = torch.load(SOURCE_MODELS/"margin_direction.pt", map_location="cpu", weights_only=True)
    model = FlyCrossingChoiceNetwork(model_from_checkpoint(parent).p)
    model.load_state_dict({**model.state_dict(), **parent["model"]})
    response = load_response()
    model.response_lag_s.fill_(response["step_s"] / (1.-response["body_response"][0][0]))
    model.requires_grad_(False)
    trainable = [model.choice_weight.requires_grad_(True), model.choice_bias.requires_grad_(True)]
    groups, samples = [], {}
    for key, row, target, start, label in examples:
        local = [(s, s["evaluation_object_names"].index(target)) for s in decisions(row)
                 if s["time_s"] >= start and target in s["evaluation_object_names"]]
        first = next(s["time_s"] for s,i in local if s["passage_activity"][i] > .05)
        near = [(s,i) for s,i in local if first-.201 <= s["time_s"] <= first+.301 and s["motion_reliability"][i] >= .5]
        with torch.no_grad():
            boxes = torch.tensor([[s["objects"][i]] for s,i in near])
            velocity = torch.tensor([s["observation"][4]*.75 for s,_ in near])
            margins, _, _ = model.timing(model.passage_geometry(boxes), velocity)
        groups.append((margins[:,0],label))
        samples[key] = dict(source=row["source"], target=target, withdraw=bool(label),
            first_recruited_s=first, time_s=[s["time_s"] for s,i in near], margins_m=margins[:,0].tolist())
    optimizer = torch.optim.LBFGS(trainable, max_iter=45, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        losses = []
        for margins, label in groups:
            logits = model.choice_logits(margins)
            losses.append(F.binary_cross_entropy_with_logits(logits, torch.full_like(logits,label)))
        loss = torch.stack(losses).mean() + .015*model.choice_weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    for record,(margins,_) in zip(samples.values(),groups,strict=True):
        record["fitted_logits"] = model.choice_logits(margins).detach().tolist()
    fit = dict(parent=str(SOURCE_MODELS/"margin_direction.pt"), weight=model.choice_weight.detach().tolist(),
        bias=float(model.choice_bias.detach()), stop_lag_s=float(model.response_lag_s), samples=samples,
        optimizer="L-BFGS, equally weighted encounters, logistic loss plus 0.015 squared slope penalty",
        iterations=optimizer.state[trainable[0]]["n_iter"], gradient_evaluations=optimizer.state[trainable[0]]["func_evals"],
        labels="Encounter-level supervision from successful neural branches and previously rescued restarts. "
               "Two decision ticks before through three after the first 0.05 response; track reliability >= 0.5.")
    save_json(folder/"fit.json", fit)
    for label, gates in (("turn", [0.,1.]), ("both", [1.,1.])):
        model.withdrawal.copy_(torch.tensor(gates))
        save_student(folder/(label+".pt"), model, dict(parent=fit["parent"], trained_parameters=3,
            gain=fit["weight"], bias=fit["bias"], iterations=fit["iterations"], withdrawal=gates))


def screen(folder, workers):
    keys = ("crossing_a", "crossing_advanced", "crossing_wall", "restart_100122", "restart_118202", "crossing_118203")
    cases = development()
    models = {label:folder/(label+".pt") for label in ("turn","both")}
    rows = evaluate(folder, "screen", models, {k:cases[k] for k in keys}, workers)
    save_json(folder/"screen.json", rows)


def guards(folder, workers):
    panel = read(folder/"screen.json")
    cases = development()
    old = prior(folder)
    reference = {**old["selection"]["candidate"], **old["confirmation"]["v31"]}
    # Both axes were diagnosed individually. When passage counts tie, first try changing
    # only turn modulation, with the complete inherited travel response still available.
    ranked = sorted(panel, key=lambda k:(sum(r["safe"] for r in panel[k].values()), k=="turn"), reverse=True)
    for label in ranked:
        remaining = {k:c for k,c in cases.items() if k not in panel[label]}
        extra = evaluate(folder, "guards_"+label, {label:folder/(label+".pt")}, remaining, workers)[label]
        rows = dict(panel[label], **extra)
        lost = [k for k in rows if reference[k]["safe"] and not rows[k]["safe"]]
        rescued = [k for k in rows if not reference[k]["safe"] and rows[k]["safe"]]
        static = {k:pair_paths(rows[k], reference[k]) for k in ("four_walls","eight_walls","four_walls_118201")}
        result = dict(label=label, episodes=rows, added_physics=list(remaining), lost=lost, rescued=rescued, static=static)
        save_json(folder/(label+"_guards.json"), result)
        if rescued and not lost:
            save_json(folder/"selection.json", dict(selected=label, checkpoint=str(folder/(label+".pt")),
                tie_break="Fewer modified motor pathways for equal screening passage counts.", **result))
            return
    save_json(folder/"selection.json", dict(selected=None))


def matched(folder, workers):
    label = read(folder/"selection.json")["selected"]
    if label is None:
        raise ValueError("No improvement qualified for the matched intervention.")
    old = prior(folder)["uncertainty_screen"]
    trials = [handoff("margin", label, old[key], 13.0, folder/(label+".pt"))
              for key in ("wall_119203", "crossing_advanced", "wall_117004")]
    switch_trials(folder, trials, workers, "matched")


def freeze(folder):
    selection = read(folder/"selection.json")
    if selection["selected"] is None:
        raise ValueError("No candidate qualified on the paired development conditions.")
    output = Path("channel_competition/models/crossing_choice_01") if folder.resolve()==RUN.resolve() else folder/"models"
    output.mkdir(exist_ok=True)
    for label in read(folder/"screen.json"):
        copy2(folder/(label+".pt"), output/(label+".pt"))
    frozen = output/(selection["selected"]+".pt")
    archived = read(EVIDENCE/"complex_repair_01_cases.json")
    layouts = {case["spec"]["name"]:case for case in archived}
    cases = {}
    for i,(side, sign) in enumerate((("left",-1), ("right",1))):
        interleaved = layouts["interleaved_5s3d_"+side]
        base = dict(interleaved, seed=120201+i)
        cases["crossing_"+side] = (base, 120301+i)
        altered = deepcopy(base)
        actor = next(o for o in altered["spec"]["objects"] if o["name"] == "crossing_3")
        phase = 13. + (1.25 if side=="left" else -1.25)
        actor.update(crossing("crossing_3", actor["center"][0], .5, phase, 1, sign))
        altered["spec"]["name"] += "_third_phase_"+str(phase).replace(".","p")
        cases["new_phase_"+side] = (altered, 120301+i)
        restart = restart_case(layouts["restart_5s3d_"+side], 22.2, 120203+i)
        cases["restart_"+side] = (restart,120303+i)
    static = read(EVIDENCE/"intent_feedback_01_cases.json")["focus"]
    four = development()["four_walls"][0]
    mirror = next(c for c in static if c["spec"]["name"]=="slanted_8s_right")
    static_cases = dict(four_walls=(dict(four, seed=120205),120305), eight_walls_right=(dict(mirror, seed=120206),120306))
    save_json(folder/"confirmation_plan.json", dict(checkpoint=frozen.as_posix(), mixed=cases, static=static_cases,
        design="Four fresh mixed stream pairs: original left/right crossing, the same streams with only the third "
               "actor shifted +1.25/-1.25 s in its cycle, and early restart on each side. Two fresh static streams. "
               "Score full event-free passage, then time for shared successes. Freeze before running any of these."))


def confirm(folder, workers):
    plan = read(folder/"confirmation_plan.json")
    checkpoint = Path(plan["checkpoint"])
    mixed = evaluate(folder, "confirm_mixed", dict(v15=WEIGHTS["v15"], v31=PARENTS["v31"], v33=checkpoint),
                     plan["mixed"], workers)
    save_json(folder/"confirm_mixed.json", mixed)
    static = evaluate(folder, "confirm_static", dict(v21=WEIGHTS["v21"], v33=checkpoint), plan["static"], workers)
    save_json(folder/"confirm_static.json", static)


@torch.no_grad()
def wall_exit(folder, workers):
    selected = read(folder/"confirmation_plan.json")["checkpoint"]
    cases = {"new_left":read(folder/"confirm_mixed.json")["v33"]["restart_left"],
             "retained_left":read(folder/"selection.json")["episodes"]["restart_118202"]}
    trials = []
    for label in ("native_turn", "native_travel"):
        network = model_from_checkpoint(torch.load(selected, map_location="cpu", weights_only=True))
        if label=="native_turn":
            network.passage_turn_gain.zero_()
        else:
            network.passage_drive_gain.zero_()
            network.passage_opponent_gain.zero_()
        path = folder/("exit_"+label+".pt")
        save_student(path, network, dict(parent=selected, diagnostic=label))
        for key,row in cases.items():
            if key=="retained_left" and label=="native_travel":
                continue
            cut = next(s["time_s"] for s in decisions(row) if s["time_s"]>=22.2 and "restart_3" in s["evaluation_object_names"]
                       and s["passage_activity"][s["evaluation_object_names"].index("restart_3")]>.05)
            trials.append(dict(first="v33", first_checkpoint=selected, after=label, checkpoint=str(path), reference=row["source"],
                intent_seed=row["intent_seed"], switch_s=cut, record_stations=(14.2,14.9,15.3,15.8), condition=key))
    switch_trials(folder, trials, workers, "exit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parents", "switch", "axes", "train", "screen", "guards", "matched", "freeze", "confirm", "exit"))
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.stage in ("train", "freeze"):
        {"train":train_choice, "freeze":freeze}[args.stage](args.folder)
    else:
        {"parents":parents, "switch":switches, "axes":pathways, "screen":screen, "guards":guards,
         "matched":matched, "confirm":confirm, "exit":wall_exit}[args.stage](args.folder, args.workers)
