"""Learn and evaluate when to recruit the previously trained contraction at a wall end."""
import argparse
from copy import deepcopy
from pathlib import Path
from shutil import copy2
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.object_motion import same_tracks
from channel_competition.object_motion_report import pair_paths
from channel_competition.passage_response_learning import decisions
from channel_competition.retention_learning import PARENTS, save_student
from channel_competition.wall_entry import FlyProgressWallEntryNetwork, FlyStableWallEntryNetwork, FlyWallEntryNetwork
from channel_competition.wall_retention_learning import BASE, EVIDENCE, SOURCE, evaluate_stage, known, read
from channel_competition.wall_retention_report import paired, summary
from common.experiment import save_json


ARCHIVE = EVIDENCE/"wall_retention_01.json"
RUN = Path("channel_competition/results/wall_entry_01")
MODELS = Path("channel_competition/models/wall_entry_01")
SAMPLES = EVIDENCE/"wall_entry_01_windows.npz"
PARENT = Path("channel_competition/models/wall_retention_01/imagined.pt")
LABELS = ("instant","history")
SCREEN = ("fresh_four_walls","prev_four_a","prev_four_b","prev_short_wall","prev_long_mover",
          "new_phase_right","restart_left","four_walls_118201")


def panel(old):
    cases, _ = known(read(SOURCE))
    cases.update({"prev_"+k:v for k,v in old["conditions"]["conditions"].items()})
    refs = {}
    for label, name in (("v34","v34"),("v35","imagined")):
        refs[label] = {**old["known_episodes"][name], **{"prev_"+k:v for k,v in old["fresh_episodes"][name].items()}}
    return cases,refs


def pack():
    old = read(ARCHIVE)
    arrays = {}
    for row in old["early"]+old["post_confirmation_diagnosis"]:
        if row["first"]!="surface" or row["switch_s"]!=9.04 or not row["safe"]:
            continue
        trace = [s for s in decisions(row) if s["time_s"]<15.1]
        key = str(row["seed"])
        for field in ("time_s","observation","objects"):
            arrays[key+"/"+field] = np.asarray([s[field] for s in trace],dtype=np.float32)
    # Calibrate weak and strong legacy activity at the first different command
    # on the already seen geometry and ordinary four-wall pairs.
    _, refs = panel(old)
    levels = {}
    for key in ("prev_short_wall","prev_long_mover","fresh_four_walls","prev_four_a","prev_four_b"):
        new, base = refs["v35"][key],refs["v34"][key]
        t = pair_paths(new,base)["first_command_difference_s"]
        step = min(decisions(new),key=lambda s:abs(s["time_s"]-t))
        levels[key] = step["wall_retention_activity"]
    low = max(levels[k] for k in ("prev_short_wall","prev_long_mover"))
    high = min(levels[k] for k in ("fresh_four_walls","prev_four_a","prev_four_b"))
    if low >= high:
        raise ValueError("Archived weak/strong paired first changes overlap")
    arrays["weak_range"] = np.array([low,high],np.float32)
    arrays["level_names"] = np.array(list(levels))
    arrays["first_change_activity"] = np.array(list(levels.values()))
    np.savez_compressed(SAMPLES,**arrays)


def student(history):
    parent = model_from_checkpoint(torch.load(PARENT,map_location="cpu",weights_only=True))
    net = FlyWallEntryNetwork(parent.p)
    net.load_state_dict({**net.state_dict(),**parent.state_dict()})
    net.requires_grad_(False)
    for name,p in net.named_parameters():
        if name.startswith("entry_") and (history or name!="entry_log_tau"):
            p.requires_grad_(True)
    net.use_history.fill_(float(history))
    return net


def replay(net,local,matched):
    exposure = net.exposure(local)
    memory = torch.zeros_like(exposure[0])
    outputs = []
    for i, activity in enumerate(exposure):
        prev = (matched[i]*memory[:,None,:]).sum(-1)
        memory,logits = net.integrate(local[i,...,1],activity,prev,net.p.step_s)
        outputs.append(logits)
    return torch.stack(outputs)


def fit(folder):
    torch.set_num_threads(1)
    if not SAMPLES.exists():
        pack()
    keys = ("123505","125501","125502")
    data = {}
    with np.load(SAMPLES) as datafile:
        ego,objects,times = [torch.from_numpy(np.stack([datafile[k+"/"+field] for k in keys],axis=1))
                             for field in ("observation","objects","time_s")]
        limits = torch.from_numpy(datafile["weak_range"])
        data["activity_at_first_difference"] = dict(zip(datafile["level_names"].tolist(),
                                              datafile["first_change_activity"].tolist(),strict=True))
    for label in LABELS:
        net = student(label=="history")
        net.weak_range.copy_(limits)
        with torch.no_grad():
            local = net.local_geometry(ego.flatten(0,1),objects.flatten(0,1)).reshape(*times.shape,-1,net.local_fields)
            ids = local[...,0]
            old = torch.cat((torch.zeros_like(ids[:1]),ids[:-1]))
            trans = same_tracks(ids.flatten(0,1),old.flatten(0,1)).reshape(*ids.shape,ids.shape[-1]).float()
        # These are the two actions of a successful handoff demonstration.
        # The transition interval is unlabelled; early contraction can also succeed.
        negative = (times>=1.) & (times<=8.54)
        positive = times>=9.54
        def loss(logits,cols):
            z = logits[:,cols]
            return .5*(F.softplus(z[negative[:,cols]]).mean()+F.softplus(-z[positive[:,cols]]).mean())
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.035)
        start = perf_counter()
        for update in range(120):
            logits = replay(net,local[:,:2],trans[:,:2])
            objective = loss(logits,slice(0,2))
            if update==0:
                initial = objective.item()
            opt.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],5.)
            opt.step()
        with torch.no_grad():
            logits = replay(net,local,trans)
            onsets = {}
            for i,key in enumerate(keys):
                active = (logits[:,i]>=.5).nonzero().flatten()
                onsets[key] = times[active[0],i].item() if len(active) else None
            detail = dict(parent=PARENT.as_posix(),mode=label,train_streams=list(keys[:2]),holdout_stream=keys[2],
                wall_s=perf_counter()-start,updates=120,initial_loss=initial,train_loss=loss(logits,slice(0,2)).item(),
                holdout_loss=loss(logits,slice(2,3)).item(),first_full_permission_s=onsets,
                weak_range=limits.tolist(),trained={k:p.tolist() for k,p in net.named_parameters() if p.requires_grad})
        data[label] = detail
        save_student(folder/(label+".pt"),net,detail)
    save_json(folder/"fit.json",data)


def screen(folder,workers):
    cases,_ = panel(read(ARCHIVE))
    return evaluate_stage(folder,"screen",{k:folder/(k+".pt") for k in LABELS},{k:cases[k] for k in SCREEN},workers)


def stable(folder,workers):
    torch.set_num_threads(1)
    data_path = EVIDENCE/"wall_entry_01_context.npz"
    keys = ("four_a","short_wall","four_b","long_mover")
    if not data_path.exists():
        rows = read(ARCHIVE)["fresh_episodes"]["v34"]
        arrays = {}
        for key in keys:
            trace = [s for s in decisions(rows[key]) if s["time_s"]<=9.04+1e-5]
            arrays[key+"/objects"] = np.array([s["objects"] for s in trace],np.float32)
            arrays[key+"/motion"] = np.array([s["motion_reliability"] for s in trace],np.float32)
        np.savez_compressed(data_path,**arrays)
    with np.load(data_path) as saved:
        boxes,rel = [torch.from_numpy(np.stack([saved[k+"/"+f] for k in keys],axis=1)) for f in ("objects","motion")]
    ids = boxes[...,12]
    old = torch.cat((torch.zeros_like(ids[:1]),ids[:-1]))
    matches = same_tracks(ids.flatten(0,1),old.flatten(0,1)).reshape(*ids.shape,ids.shape[-1]).float()
    span = (boxes[...,8]-boxes[...,9]).abs()
    parent = model_from_checkpoint(torch.load(folder/"history.pt",map_location="cpu",weights_only=True))
    net = FlyStableWallEntryNetwork(parent.p)
    net.load_state_dict({**net.state_dict(),**parent.state_dict()})
    net.requires_grad_(False)
    params = [net.motion_log_tau,net.motion_midpoint,net.motion_log_gain]
    for param in params:
        param.requires_grad_(True)
    opt = torch.optim.Adam(params,lr=.035)
    target = torch.tensor([1.,0.,1.,0.])
    def errors():
        average = torch.zeros_like(ids[0])
        logits = []
        for i in range(len(boxes)):
            z,average = net.filtered_motion_context(boxes[i,...,7],span[i],rel[i],matches[i],average,net.p.step_s)
            logits.append(z)
        z = torch.stack(logits)[10:]
        return F.binary_cross_entropy_with_logits(z,target.expand_as(z),reduction="none").mean(0)
    then = perf_counter()
    for i in range(85):
        losses = errors()
        # Both contrasting shapes and the known leakage on four_b inform this correction.
        loss = losses.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        info = dict(parent="history",added_updates=85,total_inherited_round_updates=205,train=keys,
            seconds=perf_counter()-then,losses=errors().tolist(),tau_s=F.softplus(params[0]).item(),
            midpoint=params[1].item(),gain=params[2].exp().item(),data=data_path.as_posix())
    save_student(folder/"stable.pt",net,info)
    save_json(folder/"stable_fit.json",info)


def stable_screen(folder,workers):
    cases,_ = panel(read(ARCHIVE))
    evaluate_stage(folder,"screen_stable",{"stable":folder/"stable.pt"},{k:cases[k] for k in SCREEN},workers)


def choose(folder,workers):
    old = read(ARCHIVE)
    cases,refs = panel(old)
    rows = {**read(folder/"screen.json"),**read(folder/"screen_stable.json")}
    def rank(key):
        data = rows[key]
        # Safe completion comes first. Use paired completion time only among ties.
        return (sum(r["safe"] for r in data.values()),sum(r["safe"] and refs["v34"][k]["safe"] for k,r in data.items()),
                -sum(r["time_s"] for r in data.values() if r["safe"]))
    choice = max(rows,key=rank)
    other = {k:v for k,v in cases.items() if k not in rows[choice]}
    guards = evaluate_stage(folder,"guards",{choice:folder/(choice+".pt")},other,workers)
    full = {**rows[choice],**guards[choice]}
    output = MODELS if folder.resolve()==RUN.resolve() else folder/"models"
    output.mkdir(parents=True,exist_ok=True)
    for label in rows:
        copy2(folder/(label+".pt"),output/(label+".pt"))
    save_json(folder/"chosen.json",dict(choice=choice,checkpoint=(output/(choice+".pt")).as_posix(),
        episodes=full,summary=summary(full),compared={k:paired(v,full) for k,v in refs.items()}))


def progress(folder,workers):
    from channel_competition.wall_entry_progress import run
    cases,refs = panel(read(ARCHIVE))
    run(folder,workers,cases,refs,evaluate_stage,read)


def initial(folder,workers):
    choice = read(folder/"final_choice.json")["choice"]
    net = student(choice!="instant")
    if choice in ("stable","progress"):
        base = net
        cls = FlyStableWallEntryNetwork if choice=="stable" else FlyProgressWallEntryNetwork
        net = cls(base.p)
        net.load_state_dict({**net.state_dict(),**base.state_dict()})
    with np.load(SAMPLES) as saved:
        net.weak_range.copy_(torch.from_numpy(saved["weak_range"]))
    checkpoint = folder/"zero_update.pt"
    save_student(checkpoint,net,dict(parent=PARENT.as_posix(),updates=0,weak_range=net.weak_range.tolist()))
    cases,_ = panel(read(ARCHIVE))
    keys = ("fresh_four_walls","prev_four_a","prev_four_b","four_walls_118201")
    evaluate_stage(folder,"initial",{"zero":checkpoint},{k:cases[k] for k in keys},workers)


def confirm(folder,workers):
    old = read(ARCHIVE)
    choice = read(folder/"final_choice.json")
    previous = old["conditions"]["conditions"]
    cases = {}
    for i,(k,template) in enumerate((("four_a","four_a"),("four_b","four_a"),("four_c","four_a"),
            ("eight","eight"),("restart","restart"),("long_wall","long_wall"),("cross","cross"))):
        spec,_ = previous[template]
        cases[k] = [dict(spec,seed=127701+i),127801+i]
    for k,source in (("short_wall","four_a"),("long_mover","cross")):
        case,_ = previous[k]
        cases[k] = [dict(case,seed=cases[source][0]["seed"]),cases[source][1]]
    for key,shift in (("near_entry",-.8),("far_entry",1.2)):
        case,intent = deepcopy(cases["four_b"])
        spec = case["spec"]
        for obj in spec["objects"]:
            obj["center"][0] += shift
        spec["goal"][0] += shift
        spec["length"] += shift
        spec["limits"][1] += shift
        spec["name"] += "_"+key
        cases[key] = [case,intent]
    standard,_ = previous["restart"]
    extended,intent = cases["long_wall"]
    cases["standard_exit"] = [dict(standard,seed=extended["seed"]),intent]
    methods = {"v34":BASE,"v35":PARENT,"v36":Path(choice["checkpoint"])}
    save_json(folder/"frozen_plan.json",dict(choice=choice["choice"],conditions=cases,
        models={k:p.as_posix() for k,p in methods.items()},
        family_references=dict(static=PARENTS["v21"].as_posix(),mixed=PARENTS["v15"].as_posix()),
        groups=dict(streams=list(cases)[:7],paired_geometry=["short_wall","long_mover"],
                    paired_entry_distance=["near_entry","far_entry"],paired_exit_control=["standard_exit"])))
    evaluate_stage(folder,"confirmation",methods,cases,workers)


def references(folder,workers):
    frozen = read(folder/"frozen_plan.json")
    for family,label in (("static","v21"),("mixed","v15")):
        panel = {k:v for k,v in frozen["conditions"].items() if v[0]["spec"]["family"]==family}
        evaluate_stage(folder,"reference_"+family,{label:Path(frozen["family_references"][family])},panel,workers)


def report(folder):
    from channel_competition.wall_entry_replay import archive
    torch.set_num_threads(1)
    cases,refs = panel(read(ARCHIVE))
    chosen = read(folder/"final_choice.json")
    all_rows = {**refs,"v36":chosen["episodes"]}
    fresh = read(folder/"confirmation.json")
    plan = read(folder/"frozen_plan.json")
    screens = {**read(folder/"screen.json"),**read(folder/"screen_stable.json")}
    adjustment = read(folder/"progress_fit.json")
    measured_progress = len(adjustment["screen"])+len(adjustment["guards"])
    fresh_groups = {g:{m:summary({k:rows[k] for k in names}) for m,rows in fresh.items()}
                     for g,names in plan["groups"].items()}
    zero = read(folder/"initial.json")["zero"]
    family_refs = {**read(folder/"reference_static.json"),**read(folder/"reference_mixed.json")}
    counts = dict(screen=sum(map(len,screens.values())),guards=len(cases)-len(SCREEN),
                  confirmation=sum(map(len,fresh.values())),zero_update=len(zero),
                  family_references=sum(map(len,family_refs.values())),progress=measured_progress)
    leakage = {}
    for name in ("instant","history","stable"):
        r = screens[name]["prev_four_b"]
        base = refs["v34"]["prev_four_b"]
        if Path(base["source"]).is_file():
            t = pair_paths(r,base)["first_command_difference_s"]
            if t is not None:
                step = min(decisions(r),key=lambda s:abs(s["time_s"]-t))
                leakage[name] = dict(time_s=t,permission=step["wall_entry_permission"],
                    applied_activity=step["wall_retention_activity"],safe=r["safe"],time_to_end_s=r["time_s"])
    failures = {}
    for k,r in fresh["v36"].items():
        if not r["safe"]:
            raw = read(Path(r["source"]).with_suffix(".json"))
            failures[k] = dict(passages=raw["true_object_passages"],contact=r["contact"])
    exit_pair = {}
    for method,rows in {**fresh,"v15":family_refs["v15"]}.items():
        standard,extended = rows["standard_exit"],rows["long_wall"]
        exit_pair[method] = dict(standard_safe=standard["safe"],extended_safe=extended["safe"],
            standard_s=standard["time_s"],extended_s=extended["time_s"],extended_contact=extended["contact"],
            first_command_difference_s=pair_paths(extended,standard)["first_command_difference_s"])
    result = dict(fit=read(folder/"fit.json"),stable_fit=read(folder/"stable_fit.json"),
        progress_adjustment=adjustment,stable_full=read(folder/"chosen.json"),
        selection=chosen["choice"],checkpoint=chosen["checkpoint"],
        screen=screens,known_episodes=all_rows,known={m:summary(rows) for m,rows in all_rows.items()},
        known_paired=chosen["compared"],fresh_episodes=fresh,fresh=fresh_groups,
        fresh_paired={m:paired(fresh[m],fresh["v36"]) for m in refs},freeze=plan,
        first_command_change_125502=leakage,fresh_failure_details=failures,exit_pair=exit_pair,zero_update=zero,
        family_reference_episodes=family_refs,
        family_comparisons={m:{**{m:summary(rows)},**{k:summary({c:a[c] for c in rows}) for k,a in fresh.items()}}
                            for m,rows in family_refs.items()},
        episode_counts=counts,new_physical_sim_episodes=sum(counts.values()),training_data=SAMPLES.as_posix(),mppi_episodes=0)
    target = EVIDENCE if folder.resolve()==RUN.resolve() else folder
    result.update(archive(target,result))
    save_json(target/"wall_entry_01.json",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","screen","stable","stable-screen","choose","progress","confirm","references","initial","report"))
    parser.add_argument("--folder",type=Path,default=RUN)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    if args.stage in ("fit","report"):
        {"fit":fit,"report":report}[args.stage](args.folder)
    else:
        {"screen":screen,"stable":stable,"stable-screen":stable_screen,"choose":choose,
         "progress":progress,"confirm":confirm,"references":references,"initial":initial}[args.stage](args.folder,args.workers)
