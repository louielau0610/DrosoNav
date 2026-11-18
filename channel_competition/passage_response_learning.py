"""Diagnose and fit the neural response to encounters on the archived v30 conditions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_attribution import WEIGHTS
from channel_competition.encounter_branches import run_branch
from channel_competition.encounter_curriculum import evaluate
from channel_competition.encounter_learning import read
from channel_competition.five_method_comparison import crossing
from channel_competition.object_motion import (
    FlyConfidentContactNetwork, FlyDirectionalContactNetwork, FlyOpponentPassageNetwork, FlyPassageResponseNetwork)
from channel_competition.object_motion_report import pair_paths
from channel_competition.restart_learning import restart_case
from channel_competition.retention_learning import EVIDENCE, save_student
from common.experiment import save_json


RUN = Path("channel_competition/results/passage_response_01")
PARENT_EVIDENCE = EVIDENCE/"crossing_pace_persistent_01.json"
MODELS = Path("channel_competition/models/passage_response_01")


def model_files(folder):
    return MODELS if folder.resolve() == RUN.resolve() else folder/"models"


def release(folder):
    archive = read(PARENT_EVIDENCE)
    index = folder/"parent_sources.json"
    if index.exists():
        sources = read(index)
        for stage, name in (("screen","persistent_support"), ("guards","persistent_support"), ("fresh","v30"), ("fresh","v15")):
            for row in archive[stage][name].values():
                row["source"] = sources.get(row["source"], row["source"])
    return archive


def restore_parents(folder, workers):
    """A clean checkout can regenerate just the older physical records used for paired prefixes."""
    archive = read(PARENT_EVIDENCE)
    sources = {}
    for stage, name, method in (("screen","persistent_support","v30"), ("guards","persistent_support","v30"),
                                ("fresh","v30","v30"), ("fresh","v15","v15")):
        rows = archive[stage][name]
        keys = ["crossing_wall"] if method=="v15" else list(rows)
        missing = {k:archive["plan"][stage][k] for k in keys if not Path(rows[k]["source"]).exists()}
        if missing:
            rebuilt = evaluate(folder, "parent_"+stage+"_"+method, {method:WEIGHTS[method]}, missing, workers)[method]
            for k, row in rebuilt.items():
                if (row["safe"], row["time_s"]) != (rows[k]["safe"], rows[k]["time_s"]):
                    raise ValueError(f"The regenerated {method} reference on {k} differs from its archived outcome.")
                sources[rows[k]["source"]] = row["source"]
    save_json(folder/"parent_sources.json", sources)


def switches(folder, workers):
    archive = release(folder)
    jobs = []
    for station in (7.4, 9.4):
        for first, after in (("v15", "v30"), ("v30", "v15")):
            native = archive["fresh"][first]["crossing_wall"]
            trial = dict(first=first, after=after, station=station, reference=native["source"],
                         intent_seed=native["intent_seed"])
            jobs.append((folder/f"s{len(jobs)+1}", trial))
    save_json(folder/"switch_plan.json", [trial for _,trial in jobs])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_branch, jobs))
    save_json(folder/"switches.json", rows)
    for row in rows:
        print(row["first"], row["after"], row["station"], row["safe"], row["time_s"], flush=True)


@torch.no_grad()
def screen(folder, workers):
    archive = read(PARENT_EVIDENCE)
    plan = archive["plan"]
    cases = dict(restart_100122=plan["screen"]["early_100122"], restart_118202=plan["fresh"]["early_restart"],
                 crossing_118203=plan["fresh"]["crossing_wall"], restart_116001=plan["screen"]["early_116001"])
    levels = {"travel": (1., 0.), "turn": (0., 1.), "coupled": (1., 1.)}
    save_json(folder/"screen_plan.json", dict(cases=cases, gains=levels, parent=str(WEIGHTS["v30"]),
        selection="Test travel and orientation alone and together on three failed streams and the known restart rescue. "
                  "Require the prior safe restarts, crossing and static passes before selecting a replacement."))
    parent = model_from_checkpoint(torch.load(WEIGHTS["v30"], map_location="cpu", weights_only=True))
    model = FlyPassageResponseNetwork(parent.p)
    model.load_state_dict({**model.state_dict(), **parent.state_dict()})
    models = {}
    output = model_files(folder)
    output.mkdir(exist_ok=True)
    for label, (drive, turn) in levels.items():
        model.passage_drive_gain.fill_(drive)
        model.passage_turn_gain.fill_(turn)
        models[label] = output/f"{label}.pt"
        save_student(models[label], model, dict(parent=str(WEIGHTS["v30"]), gradient_updates=0,
            method="Paired physical fitting of two track-clearance response gains", drive=drive, turn=turn))
    rows = evaluate(folder, "screen", models, cases, workers)
    save_json(folder/"screen.json", rows)


def decisions(row):
    source = Path(row["source"])
    return read(source.with_name(source.stem + "_neural.json"))


def fit(folder, workers):
    """Fit one conflict-specific synapse on the failed neural trace using successful network commands."""
    torch.set_num_threads(1)
    paired = read(folder/"screen.json")["coupled"]
    output = model_files(folder)
    parent = model_from_checkpoint(torch.load(output/"coupled.pt", map_location="cpu", weights_only=True))
    model = FlyOpponentPassageNetwork(parent.p)
    model.load_state_dict({**model.state_dict(), **parent.state_dict()})
    model.requires_grad_(False)
    gain = model.passage_opponent_gain.requires_grad_(True)
    # Below half recruitment, the other pathways still dominate. Use the same criterion
    # on both the successful demonstrations and the failed approach used for fitting.
    good = {key:[s["command"][0] for s in decisions(paired[key])
                 if max(s["passage_activity"]) >= .5 and s["pace_native_forward"] > 0.]
            for key in ("restart_116001", "restart_118202")}
    target = float(np.median(np.concatenate(list(good.values()))))
    steps = [s for s in decisions(paired["restart_100122"]) if max(s["passage_activity"]) >= .5]
    activity = torch.tensor([s["passage_activity"] for s in steps])
    amount = (activity / activity.sum(-1, keepdim=True).clamp_min(1.)).sum(-1)
    travel = torch.tensor([s["travel_intent"] for s in steps])
    native = travel - parent.passage_drive_gain * F.softplus(parent.raw_advance) * amount
    mask = native.detach() < 0.
    native, amount = native[mask].detach(), amount[mask]
    selected = [s for s, take in zip(steps, mask.tolist(), strict=True) if take]
    turn = torch.tensor([s["turn_intent"] for s in selected])
    names = ("goal_amplitude", "velocity_feedback", "motor_base_inhibition")
    motor_fields = {k:torch.tensor([s[k] for s in selected]) for k in names}

    def commands():
        latent = torch.stack((model.passage_travel(native, amount), turn), -1)
        return model.motor_command(latent, dict(motor_fields))[:, 0]

    original = torch.tensor([s["command"][0] for s in selected])
    torch.testing.assert_close(commands().detach(), original, atol=1e-6, rtol=0.)
    optimizer = torch.optim.LBFGS([gain], max_iter=35, line_search_fn="strong_wolfe")

    def loss_step():
        optimizer.zero_grad()
        loss = (commands()-target).square().mean()
        loss.backward()
        return loss

    optimizer.step(loss_step)
    record = dict(parent=str(output/"coupled.pt"), method="One-synapse fit on fixed neural decision records",
        trainable="passage_opponent_gain", fitted_gain=float(gain.detach()),
        iterations=optimizer.state[gain]["n_iter"], forward_backward_evaluations=optimizer.state[gain]["func_evals"],
        target_mps=target, positive_demonstration_counts={k:len(v) for k,v in good.items()},
        source=paired["restart_100122"]["source"], times_s=[s["time_s"] for s in selected],
        measured_command_mps=original.tolist(), fitted_same_observations_mps=commands().detach().tolist())
    path = output/"opponent_fit.pt"
    save_student(path, model, record)
    save_json(folder/"fit.json", record)
    cases = read(folder/"screen_plan.json")["cases"]
    rows = evaluate(folder, "fit_screen", {"opponent_fit":path}, cases, workers)
    save_json(folder/"fit_screen.json", rows)


def guards(folder, workers, label):
    plan = read(PARENT_EVIDENCE)["plan"]
    cases = dict(plan["guards"], safe_crossing=plan["screen"]["safe_crossing"], four_walls_118201=plan["fresh"]["four_walls"])
    rows = evaluate(folder, "guards_"+label, {label:model_files(folder)/f"{label}.pt"}, cases, workers)
    save_json(folder/f"guards_{label}.json", rows)


def matched(folder, workers, label):
    case = release(folder)["fresh"]["v30"]["crossing_wall"]
    jobs = []
    for station in (dict(station=9.4), dict(switch_s=29.54)):
        trial = dict(first="v30", after=label, checkpoint=str(model_files(folder)/f"{label}.pt"),
                     reference=case["source"], intent_seed=case["intent_seed"], **station)
        jobs.append((folder/f"{label}_handoff{len(jobs)+1}", trial))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_branch, jobs))
    save_json(folder/f"matched_{label}.json", rows)


def parent_cases(folder):
    previous = release(folder)
    screen = previous["screen"]["persistent_support"]
    fresh = previous["fresh"]["v30"]
    return dict(previous["guards"]["persistent_support"], restart_100122=screen["early_100122"],
                restart_118202=fresh["early_restart"], crossing_118203=fresh["crossing_wall"],
                restart_116001=screen["early_116001"], safe_crossing=screen["safe_crossing"],
                four_walls_118201=fresh["four_walls"])


def freeze(folder):
    label = "opponent_fit"
    tuned = {**read(folder/"fit_screen.json")[label], **read(folder/"guards_opponent_fit.json")[label]}
    parent = parent_cases(folder)
    comparisons = {k:pair_paths(v, parent[k]) for k,v in tuned.items()}
    lost = [k for k,v in tuned.items() if parent[k]["safe"] and not v["safe"]]
    rescued = [k for k,v in tuned.items() if not parent[k]["safe"] and v["safe"]]
    if lost or not rescued:
        raise ValueError(f"Candidate lost {lost} or added no safe passage: {rescued}")
    selection = dict(selected=label, checkpoint=str(model_files(folder)/(label+".pt")), rescued=rescued, lost=lost,
                     parent=parent, candidate=tuned, trajectories=comparisons)
    save_json(folder/"selection.json", selection)
    # The second seed of each family is repeated for the phase change so noise streams stay paired.
    original = read(PARENT_EVIDENCE)["plan"]
    early, interleaved = original["fresh"]["early_restart"][0], original["fresh"]["crossing_wall"][0]
    cases = {}
    for i,(name,case) in enumerate((("restart_a",early),("restart_b",early),("crossing_a",interleaved),("crossing_b",interleaved))):
        cases[name] = (dict(case, seed=119201+i), 119301+i)
    cases["restart_21p6"] = (restart_case(original["guards"]["original_restart"][0], 21.6, 119202), 119302)
    phase = deepcopy(cases["crossing_b"][0])
    second = next(obj for obj in phase["spec"]["objects"] if obj["name"] == "crossing_2")
    second.update(crossing("crossing_2", second["center"][0], .55, 9.75, -1, phase["spec"]["mirror"]))
    phase["spec"]["name"] += "_phase_9p75"
    cases["crossing_advanced"] = (phase, 119304)
    save_json(folder/"confirmation_plan.json", dict(checkpoint=selection["checkpoint"], cases=cases,
        familiar=["restart_a","restart_b","crossing_a","crossing_b"],
        changed_timing=["restart_21p6","crossing_advanced"],
        design="Two new stream pairs per familiar left layout. Repeat the second stream pair per family with "
               "only the third restart 0.6 s earlier or the second moving obstacle 0.75 s further along its cycle."))


def confirm(folder, workers):
    protocol = read(folder/"confirmation_plan.json")
    models = dict(v15=WEIGHTS["v15"], v30=WEIGHTS["v30"], v31=Path(protocol["checkpoint"]))
    rows = evaluate(folder, "confirmation", models, protocol["cases"], workers)
    save_json(folder/"confirmation.json", rows)


def contact_screen(folder, workers, confident=False):
    plan = read(PARENT_EVIDENCE)["plan"]
    fresh = read(folder/"confirmation_plan.json")["cases"]
    cases = dict(wall_117004=plan["guards"]["crossing_wall"], wall_119203=fresh["crossing_a"],
                 restart_100122=plan["screen"]["early_100122"], crossing_118203=plan["fresh"]["crossing_wall"])
    prefix = "margin" if confident else "contact"
    if confident:
        cases.update(crossing_advanced=fresh["crossing_advanced"], four_walls_118201=plan["fresh"]["four_walls"])
    output = model_files(folder)
    parent = model_from_checkpoint(torch.load(output/"opponent_fit.pt", map_location="cpu", weights_only=True))
    model = (FlyConfidentContactNetwork if confident else FlyDirectionalContactNetwork)(parent.p)
    model.load_state_dict(parent.state_dict(), strict=True)
    path = output/(prefix+"_direction.pt")
    save_student(path, model, dict(parent=str(output/"opponent_fit.pt"), gradient_updates=0,
        method="Restore inward versus outward bearings inside a tracked box's body-sized receptive margin.",
        use_margin_uncertainty=confident))
    save_json(folder/(prefix+"_plan.json"), dict(cases=cases, parent=str(output/"opponent_fit.pt"),
        rule="Require both inherited safe cases and an added wall pass before extending this challenger. "
             "119203 was used after the first frozen v31 comparison and is now development data for v32."))
    rows = evaluate(folder, prefix+"_screen", {"v32":path}, cases, workers)
    save_json(folder/(prefix+"_screen.json"), rows)


@torch.no_grad()
def contact_guards(folder, workers, confident=False):
    torch.set_num_threads(1)
    prefix = "margin" if confident else "contact"
    plan = read(PARENT_EVIDENCE)["plan"]
    cases = dict(read(folder/"screen_plan.json")["cases"], **plan["guards"], safe_crossing=plan["screen"]["safe_crossing"],
                 four_walls_118201=plan["fresh"]["four_walls"], **read(folder/"confirmation_plan.json")["cases"])
    before = dict(read(folder/"selection.json")["candidate"], **read(folder/"confirmation.json")["v31"])
    aliases = {"wall_117004":"crossing_wall", "wall_119203":"crossing_a"}
    after = {aliases.get(k,k):v for k,v in read(folder/(prefix+"_screen.json"))["v32"].items()}
    if not (after["crossing_wall"]["safe"] and after["restart_100122"]["safe"] and after["crossing_118203"]["safe"]):
        raise ValueError("The direction-preserving field did not pass the wall screen.")
    output = model_files(folder)
    parent = model_from_checkpoint(torch.load(output/"opponent_fit.pt", map_location="cpu", weights_only=True))
    path = output/(prefix+"_direction.pt")
    candidate = model_from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
    reused, changed_ticks, pending = [], {}, {}
    for key, row in before.items():
        steps = decisions(row)
        ego = torch.tensor([s["observation"] for s in steps])
        boxes = torch.tensor([s["objects"] for s in steps])[..., :12].contiguous()
        old, new = parent.body_field(ego, boxes), candidate.body_field(ego, boxes)
        changed = (old != new).flatten(1).any(-1)
        changed_ticks[key] = dict(decisions=len(steps), field_changed=int(changed.sum()),
            first_s=steps[int(changed.nonzero()[0,0])]["time_s"] if changed.any() else None)
        if key in after:
            continue
        if changed.any():
            pending[key] = cases[key]
        else:
            # This field is the sole program difference. All other parameters, state
            # transitions and random draws are identical on this entire recorded path.
            after[key] = dict(row)
            reused.append(key)
    if pending:
        after.update(evaluate(folder, prefix+"_guards", {"v32":path}, pending, workers)["v32"])
    lost = [k for k in before if before[k]["safe"] and not after[k]["safe"]]
    rescued = [k for k in before if not before[k]["safe"] and after[k]["safe"]]
    save_json(folder/(prefix+"_selection.json"), dict(candidate=after, reused_v31_regressions=reused,
        new_guard_episodes=list(pending), field_comparison=changed_ticks, lost=lost, rescued=rescued,
        selected=path.stem if rescued and not lost else None))


def video(folder):
    from common.go2.clearance_audit import audit
    from common.go2.comparison_video import compose
    from common.go2.simulation_video import render

    selection = read(folder/"selection.json")
    target = folder/"video"
    target.mkdir(exist_ok=True)
    panels = []
    for version, label, rows in (("v30", "v30", selection["parent"]), ("v31", "v31", selection["candidate"])):
        source = Path(rows["restart_100122"]["source"])
        gap = target/(version+"_gap")
        audit(source, gap)
        path = target/(version+".mp4")
        render(source, path, label, gap.with_suffix(".npz"))
        panels.append(dict(name=version, label=label, source=str(source), audit=str(gap.with_suffix(".npz")), video=str(path)))
    manifest = target/"panels.json"
    save_json(manifest, panels)
    compose(manifest, target/"restart_100122.mp4", Path("C:/Windows/Fonts/msyh.ttc"),
            title="同一条早重启轨迹上的两种反应", subtitle="种子 100122　22.2 秒启动　同一足式 Go2 和仿真时钟",
            footer="本例用于开发与标定。全区通过要求无实际接触、越界或过度倾斜。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parents", "switches", "screen", "fit", "guards", "matched", "freeze", "confirm",
                                          "contact", "contact-guards", "margin", "margin-guards", "video"))
    parser.add_argument("--candidate", choices=("coupled", "opponent_fit"), default="opponent_fit")
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.stage in ("guards", "matched"):
        {"guards": guards, "matched": matched}[args.stage](args.folder, args.workers, args.candidate)
    elif args.stage in ("freeze", "video"):
        {"freeze":freeze, "video":video}[args.stage](args.folder)
    elif args.stage in ("margin", "margin-guards"):
        {"margin":contact_screen, "margin-guards":contact_guards}[args.stage](args.folder, args.workers, True)
    else:
        {"parents":restore_parents, "switches": switches, "screen": screen, "fit": fit, "confirm": confirm,
         "contact": contact_screen, "contact-guards":contact_guards}[args.stage](args.folder, args.workers)
