"""Train one navigation circuit on the mixed and static strengths of three earlier policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from common.experiment import save_json
from common.go2.completion import obstacle_tail_clearances
from common.go2.localization import DT
from common.go2.world import DynamicCourse
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.encounter_learning import read
from channel_competition.fly_navigation import FlyMotionConsolidationNetwork, FlyPassageFeedbackNetwork, FlyProgressRevisionNetwork
from channel_competition.intent_feedback import inherit
from channel_competition.physical_learning import train, training_optimizer


EVIDENCE = Path("channel_competition/evidence")
MODELS = Path("channel_competition/models")
ROOT = Path("channel_competition/results/retention_01")
PARENTS = {"v15": MODELS/"complex_repair_candidate.pt",
           "v21": MODELS/"population_readout_01/bounded.pt",
           "v22": MODELS/"intent_feedback_01/trained.pt"}


def courses():
    static = read(EVIDENCE/"intent_feedback_01_cases.json")["focus"]
    mixed = [c for c in read(EVIDENCE/"complex_repair_01_cases.json") if
             c["spec"]["pattern"] in ("long_5s3d", "interleaved_5s3d", "restart_5s3d")]
    return static, mixed


def simulate(folder, requests, workers, *, associate_detections=False):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = []
    for i, (label, checkpoint, case, seed) in enumerate(requests, 1):
        target = folder/f"ep{i:02d}"
        target.mkdir()
        plan = protocol("object_axis")
        if associate_detections:
            plan.update(associate_detections=True, remember_box_axes=True,
                        inputs="Delayed XY, gyro and timestamped anonymous box measurements")
        plan.update(bio_checkpoint=str(checkpoint.resolve()), align_start_after_warmup=True,
                    sampling_mode="deployment", deadline_s=110., stop_on_contact=True, intent_seed=seed)
        jobs.append((target, case, plan, label))
    save_json(folder/"protocol.json", [dict(folder=str(p),case=c,plan=s,label=l) for p,c,s,l in jobs])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_job, jobs))
    for row, job in zip(rows, jobs):
        row["intent_seed"] = job[2]["intent_seed"]
    save_json(folder/"episodes.json", rows)
    return rows


def collect_teachers(folder, workers):
    static, mixed = courses()
    requests = []
    for i, case in enumerate(mixed):
        requests.append(("v15", PARENTS["v15"], dict(case, seed=1130010+i), 1130110+i))
    for i, case in enumerate(static):
        teachers = ("v21", "v22") if case["spec"]["name"].startswith("new_density") else ("v21",)
        for stream in range(len(teachers)):
            for teacher in teachers:
                requests.append((teacher,PARENTS[teacher],dict(case, seed=1130210+2*i+stream),1130310+2*i+stream))
    save_json(folder/"plan.json", dict(parents={k:str(v) for k,v in PARENTS.items()},
        teachers="New v15 mixed, v21 static and paired v21/v22 four-wall deployment demonstrations. "
                 "Only successful demonstrations can supply supervised targets. Evaluation seeds are separate.",
        evaluation="Four original static tasks, four extra intention streams and all six mixed conditions. "
                   "Report safety first, v21 video-seed exit and passage, and the three four-wall times where v22 beat v21. "
                   "Those times sum to 81.48 s for v22 and 84.04 s for v21. No averaging safety across groups.",
        deployment="One student with causal observations and full motor authority. Teachers run only for supervision."))
    return simulate(folder/"teachers",requests,workers)


def extra_teachers(folder,workers):
    static,mixed=courses()
    requests=[("v15",PARENTS["v15"],dict(c,seed=1131010+i),1131110+i)
              for i,c in enumerate(mixed) if c["spec"]["pattern"]=="interleaved_5s3d"]
    original=next(c for c in static if c["spec"]["name"]=="new_density")
    requests.extend((t,PARENTS[t],dict(original,seed=1131210),1131310) for t in ("v21","v22"))
    return simulate(folder/"teacher_extra",requests,workers)


def student_from_parent(parent):
    model=FlyPassageFeedbackNetwork(parent.p)
    state=model.state_dict()
    state.update(inherit(parent).state_dict())
    model.load_state_dict(state)
    return model


def save_student(path,model,training):
    torch.save(dict(architecture=model.architecture,parameters=asdict(model.p),
                    model=model.state_dict(),training=training),path)


def select_demonstrations(rows):
    # For paired teachers keep one successful path and its own intention history.
    selected={}
    for r in rows:
        key=(r["task"],r["seed"],r["intent_seed"])
        if r["safe_completed"] and (key not in selected or r["elapsed_s"]<selected[key]["elapsed_s"]):
            selected[key]=r
    return list(selected.values())


@torch.no_grad()
def teacher_data(model,episodes):
    fields={k:[] for k in ("features","intent","refresh","target","renewal","command")}
    for row in episodes:
        trace=read(row["controller"]["trace"])
        def tensor(key):return torch.tensor([s[key] for s in trace],dtype=torch.float32)
        f,_=model.features(tensor("observation"),tensor("objects"))
        for key,val in (("features",f),("intent",tensor("intent")),("refresh",tensor("intent_refresh")),
                        ("target",tensor("intent_target")),("renewal",tensor("intent_update")),("command",tensor("command"))):
            fields[key].append(val)
    lengths=torch.tensor([len(x) for x in fields["intent"]])
    batch={key:pad_sequence(values) for key,values in fields.items()}
    valid=torch.arange(int(lengths.max()))[:,None]<lengths[None]
    state=model.initial(len(episodes));history=[[] for _ in state]
    # Rebuild the student's own pre-choice states. Frozen core dynamics under recorded
    # observations and choices are independent of the new proposal and premotor weights.
    for t in range(len(valid)):
        for stack,current in zip(history,state):stack.append(current)
        _,_,state,_=model.dynamics(batch["features"][t],state,with_value=False,
                                  intent=batch["intent"][t],refresh=batch["refresh"][t])
    data={key:tensor[valid] for key,tensor in batch.items()}
    data["states"]=tuple(torch.stack(stack)[valid] for stack in history)
    data["episode"]=torch.arange(len(episodes))[None].expand_as(valid)[valid]
    # Equal total weight for static and mixed, then equal weight for each demonstration within its group.
    mixed=torch.tensor([r["comparison_method"]=="v15" for r in episodes])
    per_episode=torch.where(mixed,.5/mixed.sum(),.5/(~mixed).sum())
    data["weight"]=(per_episode/lengths)[data["episode"]]
    return data


def imitation_error(model,data,ids):
    mean,_,_,neural=model.dynamics(data["features"][ids],tuple(s[ids] for s in data["states"]),
                     with_value=False,intent=data["intent"][ids],refresh=data["refresh"][ids])
    command=model.motor_command(mean,neural)
    scale=mean.new_tensor([model.p.forward_limit_mps,model.p.turn_limit_rps])
    motor=((command-data["command"][ids])/scale).square().mean(-1)
    proposal=(neural["intent_target"]-data["target"][ids]).square().squeeze(-1)
    return torch.stack((proposal,motor),-1)


@torch.no_grad()
def imitation_report(model,data,rows):
    ids=torch.arange(len(data["weight"]))
    errors=torch.cat([imitation_error(model,data,group) for group in ids.split(256)])
    output={}
    for name in PARENTS:
        mask=torch.tensor([r["comparison_method"]==name for r in rows])[data["episode"]]
        if mask.any():
            w=data["weight"][mask];loss=(errors[mask]*w[:,None]).sum(0)/w.sum()
            output[name]=dict(proposal_mse=loss[0].item(),scaled_command_mse=loss[1].item(),steps=int(mask.sum()))
    return output


def distill(folder):
    torch.set_num_threads(2);torch.manual_seed(1132)
    parent=model_from_checkpoint(torch.load(PARENTS["v21"],map_location="cpu",weights_only=False))
    model=student_from_parent(parent)
    save_student(folder/"initial.pt",model,dict(parent=str(PARENTS["v21"]),optimizer_steps=0))
    collected=read(folder/"teachers/episodes.json")+read(folder/"teacher_extra/episodes.json")
    rows=select_demonstrations(collected)
    data=teacher_data(model,rows)
    optimizer=training_optimizer(model,scope="passage")
    optimizer.param_groups[0]["lr"]=.002
    before=imitation_report(model,data,rows)
    generator=torch.Generator().manual_seed(1132)
    for _ in range(80):
        ids=torch.multinomial(data["weight"],256,replacement=True,generator=generator)
        loss=imitation_error(model,data,ids).mean(0).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    result=dict(parent=str(PARENTS["v21"]),teacher_episodes=len(collected),
        selected=[dict(teacher=r["comparison_method"],case=r["task"],environment_seed=r["seed"],
                       intent_seed=r["intent_seed"],passage_s=r["elapsed_s"],source=r["source"]) for r in rows],
        valid_steps=len(data["weight"]),supervised_updates=80,before=before,after=imitation_report(model,data,rows),
        loss="Group-balanced conditional command MSE in action-limit units and proposal-mean MSE. Each chosen "
             "teacher trajectory retains its own sampled intent. No teacher trajectory enters PPO.")
    save_student(folder/"distilled.pt",model,dict(parent=str(PARENTS["v21"]),supervised_updates=80))
    save_json(folder/"distillation.json",result)
    print("DISTILLED",result["before"],result["after"],flush=True)


def physical(folder,workers):
    static,mixed=courses()
    cases=folder/"training_cases.json"
    save_json(cases,static+mixed)
    train(folder/"ppo",folder/"distilled.pt",updates=2,batch=len(static+mixed),workers=workers,seed=113401,
          balanced=True,training_cases=cases,heading_cue="object_axis",align_start=True,deadline=90.,
          rate_scale=.24,credit_mode="episode",critic_steps=24,critic_prefit_first=True,
          training_scope="passage",ppo_epochs=4,max_backtracks=3)


@torch.no_grad()
def consolidate(folder):
    torch.set_num_threads(2)
    torch.manual_seed(1133)
    learned=model_from_checkpoint(torch.load(folder/"distilled.pt",weights_only=True))
    reference=model_from_checkpoint(torch.load(PARENTS["v22"],weights_only=True))
    model=FlyMotionConsolidationNetwork(learned.p)
    state=model.state_dict()
    state.update(learned.state_dict())
    model.load_state_dict(state)
    for i,name in enumerate(("intent_target","intent_timescale")):
        source=getattr(reference,name)
        base=getattr(model,name)
        model.intent_revision.weight[i].copy_((source.weight-base.weight)[0])
        model.intent_revision.bias[i].copy_((source.bias-base.bias)[0])
    episodes=select_demonstrations(read(folder/"teachers/episodes.json")+read(folder/"teacher_extra/episodes.json"))
    data=teacher_data(model,episodes)
    # Estimate the observed static noise envelope and typical visible motion from training tracks alone.
    previous=data["states"][5][:,0]
    memory=np.exp(-model.p.step_s)
    speed=memory*previous+(1.-memory)*data["features"][:,0,-1]
    static=torch.tensor([r["comparison_method"]!="v15" for r in episodes])
    per_episode=[speed[data["episode"]==i] for i in range(len(episodes))]
    low=max(float(x.max()) for i,x in enumerate(per_episode) if static[i])
    high=float(np.median([float(x.median()) for i,x in enumerate(per_episode) if not static[i]]))
    if high<=low:
        raise ValueError("Training tracks do not support separate motion calibration landmarks")
    model.motion_range.copy_(torch.tensor([low,high]))
    ids=torch.where(static[data["episode"]])[0]
    weights=data["weight"][ids,None]
    target=torch.cat((data["target"][ids],data["renewal"][ids]),-1)

    def predictions(gain):
        model.revision_gain.fill_(gain)
        result=[]
        for group in ids.split(256):
            _,_,_,neural=model.dynamics(data["features"][group],tuple(s[group] for s in data["states"]),
                with_value=False,intent=data["intent"][group],refresh=data["refresh"][group])
            result.append(torch.cat((neural["intent_target"],neural["intent_update"]),-1))
        return torch.cat(result)

    base=predictions(0.)
    delta=predictions(1.)-base
    gains=((weights*delta*(target-base)).sum(0)/(weights*delta.square()).sum(0)).clamp(0.,1.)
    model.revision_gain.copy_(gains)
    def mse(prediction):
        return ((weights*(prediction-target).square()).sum(0)/weights.sum()).tolist()
    details=dict(source=str(folder/"distilled.pt"),revision_source=str(PARENTS["v22"]),
        motion_range_mps=[low,high],motion_memory_s=1.,revision_gain=gains.tolist(),
        fit="Bounded weighted least squares for proposal and refresh probability on six static demonstrations. "
            "The upper static noise envelope and median of the six mixed episode median speeds set a smooth synaptic gain. "
            "Only evidence from previous sampled intention activates the transferred head differences.",
        teacher_episodes=len(episodes),static_fit_steps=len(ids),before_mse=mse(base),after_mse=mse(base+gains*delta),
        inherited_supervised_optimizer_steps=80,inherited_new_ppo_steps=0)
    save_student(folder/"consolidated.pt",model,details)
    save_json(folder/"consolidation.json",details)
    print("CONSOLIDATED",details,flush=True)


def candidate_file(folder,name):
    return folder/"ppo/controller.pt" if name=="ppo" else folder/(name+".pt")


@torch.no_grad()
def shared_student(teachers,body_fraction,revision_fraction):
    """Fit one set of synapses in the two parameter directions identified in the frozen audit."""
    v15,v21,v22=(teachers[name] for name in ("v15","v21","v22"))
    model=inherit(v21)
    base=dict(model.named_parameters())
    old=dict(v15.named_parameters())
    revised=dict(v22.named_parameters())
    for name,p in base.items():
        if name.startswith("critic."):
            continue
        if name=="raw_population_floor":
            # Interpolate in effective normalization strength, not its unconstrained coordinate.
            floor=torch.nn.functional.softplus(p)*body_fraction
            p.copy_(floor.expm1().log())
            continue
        original=old[name]
        if original.shape!=p.shape:
            # The two v22 intention heads gained eight input weights relative to v15/v21.
            original=torch.nn.functional.pad(original,(0,p.shape[1]-original.shape[1]))
        revision=revised[name]-p
        p.copy_(torch.lerp(original,p,body_fraction)+revision_fraction*revision)
    return model


def search_shared(folder,workers):
    """One closed-loop parameter search on training seeds, scored before the matched development suite."""
    torch.set_num_threads(1)
    teachers={name:model_from_checkpoint(torch.load(path,weights_only=True)) for name,path in PARENTS.items()}
    static,mixed=courses()
    cases={c["spec"]["name"]:c for c in static+mixed}
    demos=select_demonstrations(read(folder/"teachers/episodes.json")+read(folder/"teacher_extra/episodes.json"))
    training=[r for r in demos if r["task"] in ("new_density","interleaved_5s3d_right","interleaved_5s3d_left","restart_5s3d_left")
              or (r["task"]=="new_density_mirror" and r["comparison_method"]=="v22")]
    search=folder/"shared_search"
    search.mkdir()
    coordinates=[(.30,.20),(.30,.65),(.75,.20),(.75,.65)]
    save_json(search/"plan.json",dict(coordinates=coordinates,training=[dict(task=r["task"],seed=r["seed"],
        intent_seed=r["intent_seed"],teacher=r["comparison_method"],teacher_s=r["elapsed_s"]) for r in training],
        selection="Maximize the lower of static/mixed safety counts, then total safe count. Among ties minimize "
                  "the slower group's mean passage-time ratio to its successful demonstration, then the overall mean. "
                  "Both groups have three cases and every failure is charged the full 110 seconds."))
    requests=[]
    for i,(body,revision) in enumerate(coordinates):
        label=f"shared_{i+1}"
        path=search/(label+".pt")
        model=shared_student(teachers,body,revision)
        save_student(path,model,dict(training="Joint closed-loop search over shared actor and intention synapses",
            sources={k:str(v) for k,v in PARENTS.items()},body_fraction=body,revision_fraction=revision))
        requests.extend((label,path,dict(cases[r["task"]],seed=r["seed"]),r["intent_seed"]) for r in training)
    rows=simulate(search/"rollouts",requests,workers)
    candidates={}
    for i,coordinate in enumerate(coordinates):
        label=f"shared_{i+1}"
        grouped={k:[] for k in ("static","mixed")}
        for demo,row in zip(training,[r for r in rows if r["comparison_method"]==label]):
            group="mixed" if demo["comparison_method"]=="v15" else "static"
            grouped[group].append(dict(task=row["task"],safe=row["safe_completed"],passage_s=row["elapsed_s"],
                collision=row["collision"],teacher_s=demo["elapsed_s"],source=row["source"]))
        safe=[sum(r["safe"] for r in group) for group in grouped.values()]
        relative=[float(np.mean([(r["passage_s"] if r["safe"] else 110.)/r["teacher_s"] for r in group])) for group in grouped.values()]
        candidates[label]=dict(coordinate=coordinate,groups=grouped,safe=safe,ratios=relative,
            order=[-min(safe),-sum(safe),max(relative),float(np.mean(relative))])
    winner=min(candidates,key=lambda k:candidates[k]["order"])
    copyfile(search/(winner+".pt"),folder/"shared.pt")
    save_json(search/"result.json",dict(selected=winner,candidates=candidates,physical_training_episodes=len(rows)))
    print("SHARED",winner,[(k,c["safe"],c["ratios"]) for k,c in candidates.items()],flush=True)


def confirm_selected(folder,name,workers):
    """One fresh stream per parental strength, only after selecting the student."""
    static,mixed=courses()
    cases={c["spec"]["name"]:c for c in static+mixed}
    pairs=(("v21","new_density"),("v22","new_density_mirror"),("v15","restart_5s3d_left"))
    requests=[]
    for i,(teacher,task) in enumerate(pairs):
        case=dict(cases[task],seed=1140210+i)
        for method,path in ((name,candidate_file(folder,name)),(teacher,PARENTS[teacher])):
            requests.append((method,path,case,1140310+i))
    simulate(folder/"confirmation",requests,workers)


@torch.no_grad()
def train_revision(folder,workers):
    torch.set_num_threads(1)
    source=torch.load(folder/"shared.pt",weights_only=True)
    parent=model_from_checkpoint(source)
    model=FlyProgressRevisionNetwork(parent.p)
    weights=model.state_dict()
    weights.update(parent.state_dict())
    model.load_state_dict(weights)
    rows=read(folder/"teachers/episodes.json")+read(folder/"teacher_extra/episodes.json")
    demos=select_demonstrations(rows)
    data=teacher_data(model,demos)
    activity=model.revision_memory(data["features"],data["states"][4],None)[:,2]
    typical=[float(torch.quantile(activity[data["episode"]==i],.95)) for i in range(len(demos))]
    model.activity_floor.fill_(float(np.median(typical)))
    static,mixed=courses()
    cases={c["spec"]["name"]:c for c in static+mixed}
    hard=next(r for r in rows if r["task"]=="new_density" and not r["safe_completed"] and r["comparison_method"]=="v21")
    long=next(r for r in demos if r["task"]=="new_density" and r["comparison_method"]=="v22")
    tasks=[(r["task"],r["seed"],r["intent_seed"]) for r in (hard,long)]
    tasks.extend((task,1144210+i,1144310+i) for i,task in enumerate(("new_density_mirror","interleaved_5s3d_left","restart_5s3d_left")))
    grid=(0.,-.5,-1.,1.)
    root=folder/"revision_search"
    root.mkdir()
    save_json(root/"plan.json",dict(strengths=grid,tasks=tasks,weak_speed_mps=.2*model.p.forward_limit_mps,
        sensed_speed_filter_s=2.,activity_filter_s=3.,demonstration_p95=typical,activity_floor=float(model.activity_floor),
        selection="Prefer balanced group safety then total passes, then shorter static passage with 110 s per failure, "
                  "then mixed passage and smaller absolute synaptic change. The zero strength is the shared parent."))
    previous=read(folder/"shared_search/result.json")["selected"]
    existing={(r["task"],r["seed"],r["intent_seed"]):r for r in read(folder/"shared_search/rollouts/episodes.json")
              if r["comparison_method"]==previous}
    reused=[]
    requests=[]
    for i,gain in enumerate(grid):
        label=f"revision_{i}"
        path=root/(label+".pt")
        model.revision_strength.fill_(gain)
        save_student(path,model,dict(source=str(folder/"shared.pt"),shared=source["training"],
            training="Closed-loop search for progress-sensitive intention feedback",strength=gain,activity_floor=float(model.activity_floor)))
        for case,seed,stream in tasks:
            if gain==0. and (case,seed,stream) in existing:
                reused.append(dict(existing[(case,seed,stream)],comparison_method=label))
            else:
                requests.append((label,path,dict(cases[case],seed=seed),stream))
    fresh=simulate(root/"rollouts",requests,workers)
    candidates={}
    for i,gain in enumerate(grid):
        label=f"revision_{i}"
        result=[dict(task=r["task"],seed=r["seed"],intent_seed=r["intent_seed"],safe=r["safe_completed"],
            time_s=r["elapsed_s"],collision=r["collision"],source=r["source"])
            for r in reused+fresh if r["comparison_method"]==label]
        groups=[[r for r in result if r["task"].startswith("new_density")==static_group] for static_group in (True,False)]
        safe=[sum(r["safe"] for r in g) for g in groups]
        times=[float(np.mean([r["time_s"] if r["safe"] else 110. for r in g])) for g in groups]
        candidates[label]=dict(strength=gain,episodes=result,safe=safe,time_s=times,
            order=[-min(s/len(g) for s,g in zip(safe,groups)),-sum(safe),*times,abs(gain)])
    winner=min(candidates,key=lambda k:candidates[k]["order"])
    copyfile(root/(winner+".pt"),folder/"revision.pt")
    save_json(root/"result.json",dict(selected=winner,candidates=candidates,physical_training_episodes=len(fresh),
        reused_zero_strength_episodes=len(reused)))
    print("REVISION",winner,[(k,v["safe"],v["time_s"]) for k,v in candidates.items()],flush=True)


def evaluate_candidate(folder,name,workers):
    static,mixed=courses()
    checkpoint=candidate_file(folder,name)
    requests=[(name,checkpoint,c,None) for c in static]
    requests.extend((name,checkpoint,c,s) for c in static[:2] for s in (112701,112702))
    requests.extend((name,checkpoint,c,None) for c in mixed)
    rows=simulate(folder/("eval_"+name),requests,workers)
    compact=[]
    for row in rows:
        item=dict(task=row["task"],seed=row["seed"],intent_seed=row["intent_seed"],safe=row["safe_completed"],
            time_s=row["elapsed_s"],collision=row["collision"],map_crossing=row["footprint_boundary_violation"],
            tilt=row["tilt_violation"],stalled_rotation_s=row["motion_quality"]["rotating_without_progress_s"],
            first_contact=row["contact_events"][0] if row["contact_events"] else None,source=row["source"])
        if row["task"]=="new_density" and row["intent_seed"]==112702:
            course=DynamicCourse(row["spec"])
            with np.load(row["source"]) as trace:
                gaps=obstacle_tail_clearances(trace["pose"],course.start,course.goal,trace["object_centers"],
                    [o["half_size"] for o in course.objects],[o["yaw"] for o in course.objects])[:,0]
                last_behind=np.flatnonzero(gaps<=0.)
                item["wall1_final_clear_s"]=float(trace["time"][last_behind[-1]+1]+DT) if gaps[-1]>0. else None
        compact.append(item)
    save_json(folder/("eval_"+name)/"scores.json",compact)
    print(name,[(r["task"],r["intent_seed"],r["safe"],round(r["time_s"],2)) for r in compact],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("teachers","teacher_extra","distill","ppo","consolidate","search","revise","evaluate","confirm"))
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--candidate",default="ppo")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action=="teachers":collect_teachers(args.output,args.workers)
    elif args.action=="teacher_extra":extra_teachers(args.output,args.workers)
    elif args.action=="distill":distill(args.output)
    elif args.action=="ppo":physical(args.output,args.workers)
    elif args.action=="consolidate":consolidate(args.output)
    elif args.action=="search":search_shared(args.output,args.workers)
    elif args.action=="revise":train_revision(args.output,args.workers)
    elif args.action=="confirm":confirm_selected(args.output,args.candidate,args.workers)
    else:evaluate_candidate(args.output,args.candidate,args.workers)


if __name__=="__main__":
    main()
