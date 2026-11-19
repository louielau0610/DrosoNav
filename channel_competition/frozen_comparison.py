"""Compare fixed navigation policies using the v37 confirmation protocol."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from common.experiment import save_json
from channel_competition import bio_navigation, bio_simulation, object_motion
from channel_competition.encounter_learning import read
from channel_competition.five_method_comparison import episode_diagnostics

ROOT = Path("channel_competition")
DEFAULT_RUN = ROOT/"results/frozen_comparison_01"
RUN = Path(os.environ.get("MALECNS_FROZEN_OUTPUT",DEFAULT_RUN))
ARCHIVE = ROOT/"evidence/passage_recovery_01.json"
PARAMETERS = ROOT/"models/dynamic_mppi_parameters.json"
MODELS = dict(v37=ROOT/"models/passage_recovery_01/brief.pt",
              zero=ROOT/"models/passage_recovery_01/zero.pt",
              speed08=ROOT/"models/motion_direction_speed08_candidate.pt")
WALL_CASES = ("target_four","four_a","four_b","far")
MOTION_CASES = ("restart","long_wall","cross_a","target_early","target_late")
PLANNERS = ("mppi","dwa")


def reference(archive,panel,method,key):
    old = {"target_four":"last_four_c","target_early":"restart_100122","target_late":"late_restart"}
    if method=="zero":
        entry = archive["zero_panel"]["fresh"][key]
    elif key in old:
        entry = archive["selection_panel"][old[key]]
    else:
        entry = archive["fresh_episodes"][method][key]
    raw = Path(entry["source"].replace("\\","/"))
    if not raw.is_file():
        raw = Path(run_one(("restored",method,key,panel[key]))["source"])
    row = read(raw.with_suffix(".json"))
    case,intent = panel[key]
    actual = (row["seed"],row["spec"],row["safe_completed"],row["elapsed_s"],entry["intent_seed"],
              row["heading_cue"],row["anonymous_detection_association"],row["align_start_after_warmup"],
              row["stop_on_contact"],row["success_mode"],row["controller_budget"]["architecture"])
    expected = (case["seed"],case["spec"],entry["safe"],entry["time_s"],intent,
                "object_axis",True,True,True,"obstacle_clearance","fly_circuit_v37")
    if actual!=expected:
        raise ValueError(f"Archived protocol or outcome differs for {method}/{key}")
    row["source"] = str(raw)
    return row


def conditions(archive):
    panel = dict(archive["freeze"]["conditions"])
    for label,source in (("target_four","last_four_c"),("target_early","restart_100122"),("target_late","late_restart")):
        item = archive["selection_panel"][source]
        row = read(Path(item["source"]).with_suffix(".json")) if Path(item["source"]).is_file() else None
        if row is None:
            from channel_competition.passage_recovery_learning import known, ARCHIVE as prior
            panel[label] = known(read(prior))[0][source]
        else:
            panel[label] = [dict(seed=row["seed"],spec=row["spec"]),item["intent_seed"]]
    return panel


def extensions(panel):
    panel = deepcopy(panel)
    new = {}
    for i in range(2):
        case = deepcopy(panel["four_a"][0])
        spec = case["spec"]
        spec["objects"][1]["center"][0] += .65
        spec["objects"][2]["center"][0] += .25
        spec["name"] += "_wider_first_pair"
        case["seed"] = 132101+i
        new["spacing_"+str(i)] = [case,132201+i]
    for i in range(2):
        case = deepcopy(panel["restart"][0])
        case["seed"] = 132111
        actor = next(o for o in case["spec"]["objects"] if o["name"]=="restart_3")
        shift = (-1.6,1.6)[i]
        # Translate the entire release and subsequent motion, preserving segment speeds.
        actor["motion"]["times"][1:] = [t+shift for t in actor["motion"]["times"][1:]]
        case["spec"]["name"] += ("_earlier","_later")[i]
        new["onset_"+str(i)] = [case,132211]
    return new


def measurements(row):
    motion = episode_diagnostics(row)
    with np.load(row["source"]) as trajectory:
        turn = trajectory["command"][:,-1]
        signed = np.sign(turn[np.abs(turn)>.1])
        path = np.linalg.norm(np.diff(trajectory["pose"][:,:2],axis=0),axis=1).sum()
    return dict(safe=row["safe_completed"],time_s=row["elapsed_s"],contact=row["contact_events"],
                boundary=row["footprint_boundary_violation"],tilt=row["tilt_violation"],path_m=float(path),
                turns=int(np.count_nonzero(np.diff(signed))),reentries=sum(v["reentries"] for v in row["true_object_passages"].values()),
                passages=row["true_object_passages"],low_progress_s=motion["low_forward_progress_s"],
                low_displacement_s=motion["low_displacement_s"],speed_mps=motion["mean_actual_translation_mps"],
                seed=row["seed"],source=Path(row["source"]).as_posix(),worker_s=row["wall_seconds"])


def pooled_background(keys,moving,sources,previous,dt,approach_floor,contrast_range):
    # Keep approach and actuation object-specific. Share only the preceding motion baseline.
    state,local_contrast,_ = ORIGINAL(keys,moving,sources,previous,dt,approach_floor,contrast_range)
    old_keys,_,background = previous
    matches = object_motion.same_tracks(keys,old_keys)
    aligned = (matches.to(moving.dtype)*background[:,None,:]).sum(-1)
    donor = torch.minimum(aligned,moving).amax(-1,keepdim=True)
    contrast = torch.minimum(local_contrast,moving-donor)
    near = object_motion.smooth_fraction(state[1],approach_floor,2.*approach_floor)
    response = near*object_motion.smooth_fraction(contrast,*contrast_range)*(keys>0)
    return state,contrast,response


ORIGINAL = object_motion.object_history


def intent_variant(payload,method):
    model = LOAD_MODEL(payload)
    if method=="early_off":
        model.early_mix.zero_()
    else:
        model.carry_early.fill_(1.)
    return model


LOAD_MODEL = bio_navigation.model_from_checkpoint


def run_one(job):
    stage,method,key,entry = job
    case,intent = entry
    folder = RUN/stage/method/key
    folder.mkdir(parents=True,exist_ok=True)
    result = folder/"metrics.json"
    if result.exists():
        return read(result)
    torch.set_num_threads(1)
    plan = bio_simulation.protocol("object_axis")
    plan.update(stop_on_contact=True,deadline_s=110.,sampling_mode="deployment",associate_detections=True,
                remember_box_axes=True,align_start_after_warmup=True,intent_seed=intent)
    controller = "mppi" if method=="budget_mppi" else method if method in PLANNERS else "neural"
    plan.update(controller=controller,
                baseline_parameters=read(PARAMETERS),response_calibration=str(ROOT/"models/response.json"),
                bio_checkpoint=str(MODELS.get(method,MODELS["v37"])))
    if method=="budget_mppi":
        plan["baseline_parameters"]["mppi_samples"] = read(RUN/"timing.json")["samples"]
    with ExitStack() as stack:
        if stage in ("budget","deadline"):
            from channel_competition.classical_navigation import ClassicalNavigator
            from channel_competition.frozen_timing import quantiles
            navigator = bio_navigation.BioNavigator if controller=="neural" else ClassicalNavigator
            command = navigator.command
            chain_ms = []
            limit = read(RUN/"timing.json")["chain_budget_ms"]
            applied = np.zeros(2)
            sensor_ms = 0.
            def frontend(pose,twist,variance,tracks,step,elapsed):
                nonlocal sensor_ms
                sensor_ms = elapsed
            def measured_command(self,pose,twist,variance,tracks,step):
                nonlocal applied
                tick = perf_counter_ns()
                action = command(self,pose,twist,variance,tracks,step)
                if self.last_step==step:
                    elapsed = sensor_ms+(perf_counter_ns()-tick)*1e-6
                    chain_ms.append(elapsed)
                    if stage=="deadline" and elapsed>limit:
                        self.trace[-1]["late_proposal"] = action.tolist()
                        self.trace[-1]["command"] = applied.tolist()
                        self.previous = applied.copy()
                    else:
                        applied = action.copy()
                return applied.copy()
            plan["decision_probe"] = frontend
            stack.enter_context(patch.object(navigator,"command",measured_command))
        if method=="shared":
            stack.enter_context(patch.object(object_motion,"object_history",pooled_background))
        if method in ("early_off","early_carried"):
            stack.enter_context(patch.object(bio_navigation,"model_from_checkpoint",
                                            lambda payload:intent_variant(payload,method)))
        row = bio_simulation.navigate((folder,case["spec"],case["seed"],plan,None,False))
    metrics = measurements(row)
    if stage in ("budget","deadline"):
        times = np.array(chain_ms[10:])
        metrics.update(chain=quantiles(times),fraction_over_budget=float(np.mean(times>limit)),updates=len(chain_ms))
        metrics["late_updates_including_start"] = int(np.sum(np.array(chain_ms)>limit))
    save_json(result, metrics)
    return metrics


def run(stage,workers):
    archive = read(ARCHIVE)
    panel = conditions(archive)
    frozen = list(archive["freeze"]["conditions"])
    if stage=="baseline":
        pairs = [(method,key) for method in (*PLANNERS,"speed08") for key in frozen]
    elif stage=="mechanisms":
        pairs = [(method,key) for method in ("early_off","early_carried") for key in WALL_CASES]
        pairs += [("shared",key) for key in MOTION_CASES]
    elif stage=="wall_neighbors":
        original = panel["target_four"]
        panel = {}
        for key,offset in (("near",-.12),("far",.12)):
            condition = deepcopy(original)
            spec = condition[0]["spec"]
            next(o for o in spec["objects"] if o["name"]=="wall_1")["center"][0] += offset
            spec["name"] += "_first_"+key
            panel[key] = condition
        pairs = [(m,k) for m in ("v37","early_off","early_carried") for k in panel]
    elif stage=="extension":
        panel = extensions(panel)
        pairs = [(method,key) for method in ("v37","mppi","dwa") for key in panel]
    elif stage in ("budget","deadline"):
        workers = 1
        pairs = [(m,k) for k in ("four_b","far","cross_a","restart","long_wall") for m in ("v37","budget_mppi")]
    else:
        raise ValueError(stage)
    RUN.mkdir(exist_ok=True,parents=True)
    jobs = [(stage,m,k,panel[k]) for m,k in pairs]
    save_json(RUN/(stage+"_plan.json"),dict(conditions={k:panel[k] for _,k in pairs},pairs=pairs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_one,jobs))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["baseline","mechanisms","extension","budget","deadline","wall_neighbors"])
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    run(args.stage,args.workers)

