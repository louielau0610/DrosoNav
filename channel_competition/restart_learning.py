"""Targeted legged-Go2 learning from the intact v21 actor on nearby restart timings."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from common.experiment import save_json
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_learning import read, shift_motion
from channel_competition.retention_learning import PARENTS, courses, evaluate_candidate, save_student, simulate
from channel_competition.restart_network import FlyApproachResponseNetwork, FlyMotionOnsetNetwork, FlySelectiveOnsetNetwork


ROOT=Path("channel_competition/results/restart_response_01")
BASE=PARENTS["v21"]
EVIDENCE=Path("channel_competition/evidence")
REFERENCE=EVIDENCE/"restart_response_01_reference.json"


def restart_case(source,onset,environment_seed):
    case=deepcopy(source)
    motion=next(o for o in case["spec"]["objects"] if o["name"]=="restart_3")["motion"]
    shift=onset-motion["times"][1]
    motion["times"]=[motion["times"][0]]+[t+shift for t in motion["times"][1:]]
    case["spec"]["name"]+=f"_onset_{onset:g}".replace(".","p")
    case["seed"]=environment_seed
    return case


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=True)
    static,mixed=courses()
    cases={c["spec"]["name"]:c for c in static+mixed}
    left,right=cases["restart_5s3d_left"],cases["restart_5s3d_right"]
    training=[
        (restart_case(left,26.2,left["seed"]),None),
        (restart_case(left,27.8,left["seed"]),None),
        (restart_case(left,22.2,116001),116101),
        (restart_case(right,23.6,116002),116102),
        (dict(cases["interleaved_5s3d_left"],seed=116003),116103)]
    confirmation=[(restart_case(left,23.4,116501),116601),(restart_case(right,24.6,116502),116602),
                  (dict(left,seed=116503),116603)]
    plan=dict(parent=str(BASE),training=training,confirmation=confirmation,brake_gains=[0.,-.5,-1.,.75],
        primary="Frozen v21 with just the learned strength of local motion-induced motor inhibition changed. "
                "The static directional normalization and all inherited actor/critic weights stay at v21.",
        separation="Two training variants share the diagnosed environmental/intention stream but shift only the third mover's restart. "
                   "The original 27 s case is withheld from optimization. Confirmation streams have new environment and intention seeds.",
        selection="Retain each of the parent's successful training cases. Among eligible arms prefer more safe "
                  "restart crossings, then total safe crossings, then fewer actual contacts. On a safety tie prefer unchanged v21. "
                  "If multiple new arms improve equally, prefer the lower worst capped restart time, then the smaller change.",
        static="Check two previous static training guards for inactive feedback, then physically deploy the selected student on all "
               "eight static streams and six mixed conditions including the original restart-left. Report each group and wall-one times.",
        optional="If braking alone cannot deliver a safe improvement, allow one bounded directional motor-feedback experiment.")
    save_json(folder/"plan.json",plan)
    return plan


def run_requests(folder,cases,methods,workers):
    return simulate(folder,[(name,path,case,stream) for name,path in methods for case,stream in cases],workers)


def student():
    parent=model_from_checkpoint(torch.load(BASE,map_location="cpu",weights_only=True))
    model=FlyApproachResponseNetwork(parent.p)
    state=model.state_dict()
    state.update(parent.state_dict())
    model.load_state_dict(state)
    model.requires_grad_(False)
    model.motion_brake_change.requires_grad_(True)
    return model


@torch.no_grad()
def sensory_history(model,source):
    ep=read(Path(source).with_suffix(".json"))
    trace=read(ep["controller"]["trace"])
    brakes=[]
    movements=[]
    for start in range(0,len(trace),96):
        portion=trace[start:start+96]
        _,neural=model.features(torch.tensor([s["observation"] for s in portion]),
                                torch.tensor([s["objects"] for s in portion]))
        brakes.extend(neural["anticipated_brake"].sum(-1).tolist())
        movements.extend(neural["motion_reliability"].amax(-1).tolist())
    memory=0.
    previous=trace[0]["time_s"]-model.p.step_s
    activity,contrasts=[],[]
    background=1.
    for step,brake,movement in zip(trace,brakes,movements):
        interval=step["time_s"]-previous
        retention=math.exp(-interval/model.approach_tau_s)
        memory=retention*memory+(1.-retention)*brake
        activity.append(memory)
        contrasts.append(movement-background)
        tonic=math.exp(-interval/FlyMotionOnsetNetwork.background_tau_s)
        background=tonic*background+(1.-tonic)*movement
        previous=step["time_s"]
    return np.array(activity),np.array(contrasts)


def calibrate(model,folder):
    calibration=read(REFERENCE)["approach"]
    floor=max(r["maximum"] for r in calibration["records"])
    model.approach_floor.fill_(floor)
    save_json(folder/"calibration.json",calibration)
    return floor


def compact(row):
    return dict(task=row["task"],seed=row["seed"],intent_seed=row["intent_seed"],safe=row["safe_completed"],
        time_s=row["elapsed_s"],collision=row["collision"],boundary=row["footprint_boundary_violation"],
        tilt=row["tilt_violation"],contact=row["contact_events"][:1],source=row["source"])


def score(rows,parent):
    # The protocol order is four restart variants followed by an interleaved guard.
    lost=[r["task"] for r,p in zip(rows,parent) if p["safe"] and not r["safe"]]
    restart=rows[:4]
    return dict(lost_parent_cases=lost,restart_passes=sum(r["safe"] for r in restart),all_passes=sum(r["safe"] for r in rows),
        contacts=sum(r["collision"] for r in rows),worst_restart_s=max(r["time_s"] if r["safe"] else 110. for r in restart),
        mean_restart_s=float(np.mean([r["time_s"] if r["safe"] else 110. for r in restart])))


def choose(results,gains):
    parent=results["v21"]
    scores={name:score(rows,parent) for name,rows in results.items()}
    def order(name):
        s=scores[name]
        return (s["restart_passes"],s["all_passes"],-s["contacts"],name=="v21",
                -s["worst_restart_s"],-abs(gains[name]))
    eligible=[name for name,s in scores.items() if not s["lost_parent_cases"]]
    return max(eligible,key=order),scores


@torch.no_grad()
def train(folder,workers):
    torch.set_num_threads(1)
    plan=read(folder/"plan.json")
    model=student()
    floor=calibrate(model,folder)
    methods=[]
    gains={"v21":0.}
    for i,gain in enumerate(plan["brake_gains"]):
        if gain==0.:continue
        name="brake_"+str(i)
        gains[name]=gain
        model.motion_brake_change.fill_(gain)
        path=folder/(name+".pt")
        save_student(path,model,dict(parent=str(BASE),approach_floor=floor,motion_brake_change=gain,
            method="Closed-loop one-dimensional policy search on five paired training courses"))
        methods.append((name,path))
    rows=run_requests(folder/"search",plan["training"],methods,workers)
    parent=[compact(r) for r in read(folder/"parent/episodes.json")]
    results={"v21":parent,**{name:[compact(r) for r in rows if r["comparison_method"]==name] for name,_ in methods}}
    best,scores=choose(results,gains)
    copyfile(BASE if best=="v21" else folder/(best+".pt"),folder/"selected.pt")
    save_json(folder/"selection.json",dict(selected=best,gains=gains,scores=scores,episodes=results))
    print("SELECTED",best,scores,flush=True)


@torch.no_grad()
def train_onset(folder,workers):
    torch.set_num_threads(1)
    source=torch.load(folder/"selected.pt",weights_only=True)
    previous=model_from_checkpoint(source)
    model=FlyMotionOnsetNetwork(previous.p)
    weights=model.state_dict()
    weights.update(previous.state_dict())
    model.load_state_dict(weights)
    plan=read(folder/"plan.json")
    first=read(folder/"selection.json")
    baseline=first["episodes"]["v21"]
    trained=first["episodes"][first["selected"]]
    restored=[before for before,after in zip(baseline[:4],trained[:4]) if after["safe"] and not before["safe"]]
    if not restored:
        raise ValueError("Onset fitting requires a brake candidate that recovered a training restart.")
    def contrasts(records):
        pooled=[]
        details=[]
        for r in records:
            activity,change=sensory_history(model,r["source"])
            sample=change[activity>float(model.approach_floor)]
            pooled.append(sample)
            details.append(dict(source=r["source"],n=len(sample),minimum=float(sample.min()),maximum=float(sample.max())))
        return np.concatenate(pooled),details
    _,steady_records=contrasts([baseline[4]])
    steady_records.extend(read(REFERENCE)["steady_motion_training_demos"])
    positive,restart_records=contrasts(restored)
    low=max(r["maximum"] for r in steady_records)
    high=float(np.quantile(positive,.1))
    if low>=high:
        raise ValueError("The training motion histories do not separate sustained traffic and the recovered restarts")
    model.contrast_range.copy_(torch.tensor([low,high]))
    path=folder/"onset.pt"
    save_student(path,model,dict(parent=str(BASE),precursor=str(folder/"selected.pt"),inherited=source["training"],
        contrast_range=[low,high],method="Fit sustained-motion rejection and near-approach onset saturation on training trajectories"))
    _,mixed=courses()
    by_name={r["spec"]["name"]:r for r in mixed}
    left=deepcopy(by_name["interleaved_5s3d_left"])
    left["spec"]["objects"]=[shift_motion(o,.6) if o["name"]=="crossing_3" else o for o in left["spec"]["objects"]]
    left["spec"]["name"]+="_third_early"
    extra=[(left,None),(dict(by_name["interleaved_5s3d_right"],seed=116211),116311)]
    confirm=[(restart_case(by_name["restart_5s3d_left"],22.8,116701),116801),
             (restart_case(by_name["restart_5s3d_left"],26.7,116702),116802),
             (dict(by_name["interleaved_5s3d_left"],seed=116703),116803),
             (restart_case(by_name["restart_5s3d_right"],24.1,116704),116804)]
    save_json(folder/"onset_plan.json",dict(steady=steady_records,recovered=restart_records,contrast_range=[low,high],
        rule="Upper observed contrast in ongoing training traffic and 10th-percentile contrast in the recovered restart, "
             "using decision states whose filtered local approach exceeds the original calibration floor. "
             "Global movement evidence is the maximum sensed track reliability, filtered over three seconds. "
             "No track identities, environment times, obstacle schedules or scene labels reach deployment.",
        extra_training=extra,confirmation=confirm,
        acceptance="Freeze before testing if v27 gains a restart over v21 and retains every v21 success across seven training routes. "
                   "Compare separately with the previously fixed brake-only student and all 14 development streams."))
    requests=[("onset",path,c,s) for c,s in plan["training"]]
    for name,target in (("v21",BASE),("selected",folder/"selected.pt"),("onset",path)):
        requests.extend((name,target,c,s) for c,s in extra)
    fresh=simulate(folder/"onset_training",requests,workers)
    results={"v21":list(baseline),"selected":list(trained),"onset":[]}
    for r in fresh:
        results[r["comparison_method"]].append(compact(r))
    scores={name:score(rows,results["v21"]) for name,rows in results.items()}
    accepted=not scores["onset"]["lost_parent_cases"] and scores["onset"]["restart_passes"]>scores["v21"]["restart_passes"]
    save_json(folder/"onset_selection.json",dict(accepted=accepted,scores=scores,episodes=results,
        new_physical=len(fresh),previously_measured=len(baseline)+len(trained)))
    print("ONSET",accepted,scores,flush=True)


def train_recruitment(folder,workers):
    previous=read(folder/"onset_selection.json")
    if not previous["accepted"]:
        raise ValueError("Recruitment fitting requires an accepted onset candidate.")
    episodes=previous["episodes"]
    records=[]
    for parent,trial in zip(episodes["v21"],episodes["onset"]):
        if not trial["safe"]:
            continue
        source=read(Path(trial["source"]).with_suffix(".json"))["controller"]["trace"]
        peak=max(s["motion_response_activity"][0] for s in read(source))
        records.append(dict(task=trial["task"],seed=trial["seed"],source=source,
                            parent_safe=parent["safe"],peak=peak))
    low=max(r["peak"] for r in records if r["parent_safe"])
    high=min(r["peak"] for r in records if not r["parent_safe"])
    if low>=high:
        raise ValueError("Successful parent and recovered routes have no separate activity ranges.")
    source=torch.load(folder/"onset.pt",weights_only=True,map_location="cpu")
    previous_model=model_from_checkpoint(source)
    model=FlySelectiveOnsetNetwork(previous_model.p)
    weights=model.state_dict()
    weights.update(previous_model.state_dict())
    model.load_state_dict(weights)
    model.recruitment_range.copy_(torch.tensor([low,high]))
    target=folder/"recruited.pt"
    save_student(target,model,dict(parent=str(BASE),precursor=str(folder/"onset.pt"),inherited=source["training"],
        recruitment_range=[low,high],method="Fit joint activity recruitment from successful v27 training routes, grouped by v21 outcome."))
    _,mixed=courses()
    by_name={c["spec"]["name"]:c for c in mixed}
    left,right=by_name["restart_5s3d_left"],by_name["restart_5s3d_right"]
    fresh=[(restart_case(left,24.4,117001),117101),(restart_case(right,23.,117002),117102),
           (restart_case(left,23.8,117003),117103),
           (dict(by_name["interleaved_5s3d_left"],seed=117004),117104),
           (dict(by_name["interleaved_5s3d_right"],seed=117005),117105)]
    plan=read(folder/"onset_plan.json")
    training=read(folder/"plan.json")["training"]+plan["extra_training"]
    save_json(folder/"recruited_plan.json",dict(training=training,calibration=records,recruitment_range=[low,high],
        confirmation=fresh,known_regression=plan["confirmation"][2],
        rule="The largest peak across successful v27 training routes already passed by v21 sets the lower bound. "
             "The smallest peak across training routes newly passed by v27 sets full recruitment. "
             "The previous fresh regression prompted the change but contributes no samples to either bound. "
             "Keep the fitted candidate only if all v21 training successes and at least one recovered restart survive."))
    rows=run_requests(folder/"recruited_training",training,[("recruited",target)],workers)
    measured=[compact(r) for r in rows]
    scores=score(measured,episodes["v21"])
    accepted=not scores["lost_parent_cases"] and scores["restart_passes"]>previous["scores"]["v21"]["restart_passes"]
    save_json(folder/"recruited_selection.json",dict(accepted=accepted,scores=scores,episodes=measured))
    print("RECRUITED",accepted,scores,flush=True)


def refine_recruitment(folder,workers):
    plan=read(folder/"recruited_plan.json")
    previous=read(folder/"onset_selection.json")["episodes"]
    recovered=[i for i,(parent,onset) in enumerate(zip(previous["v21"],previous["onset"]))
               if onset["safe"] and not parent["safe"]]
    initial=read(folder/"recruited_selection.json")
    if initial["accepted"]:
        copyfile(folder/"recruited.pt",folder/"selective.pt")
        save_json(folder/"selective_plan.json",dict(confirmation=plan["confirmation"],
            rule="The full recruitment floor passed all training retention criteria."))
        save_json(folder/"selective_selection.json",dict(selected="recruited",**initial))
        return
    model=model_from_checkpoint(torch.load(folder/"recruited.pt",weights_only=True,map_location="cpu"))
    low,high=plan["recruitment_range"]
    fractions={"half":.5,"quarter":.25}
    methods=[]
    for name,fraction in fractions.items():
        model.recruitment_range.copy_(torch.tensor([low*fraction,high]))
        path=folder/(name+".pt")
        save_student(path,model,dict(parent=str(BASE),precursor=str(folder/"recruited.pt"),
            recruitment_range=[low*fraction,high],method="Paired recruitment floor search on training restarts."))
        methods.append((name,path))
    selection=dict(fractions=fractions,screened_training_indices=recovered,
        rule="Test half and one quarter of the conservative floor on the previously recovered training cases. "
             "Prefer the higher passing floor if it retains all v21 training successes on the remaining routes. "
             "The original 14 cases, prior confirmation and five new paired streams are excluded from fitting.")
    save_json(folder/"selective_plan.json",dict(**selection,confirmation=plan["confirmation"]))
    cases=plan["training"]
    screening=run_requests(folder/"recruitment_screen",[cases[i] for i in recovered],methods,workers)
    evaluated={}
    for name,path in methods:
        pilots=[compact(r) for r in screening if r["comparison_method"]==name]
        evaluated[name]=dict(pilot=pilots)
        if not all(r["safe"] for r in pilots):
            continue
        others=[i for i in range(len(cases)) if i not in recovered]
        rows=run_requests(folder/("recruitment_"+name),[cases[i] for i in others],[(name,path)],workers)
        indexed=dict(zip(recovered,pilots))
        indexed.update({i:compact(r) for i,r in zip(others,rows)})
        ordered=[indexed[i] for i in range(len(cases))]
        scores=score(ordered,previous["v21"])
        evaluated[name].update(episodes=ordered,scores=scores)
        if not scores["lost_parent_cases"]:
            copyfile(path,folder/"selective.pt")
            save_json(folder/"selective_selection.json",dict(selected=name,accepted=True,evaluated=evaluated,
                scores=scores,episodes=ordered,screening=[compact(r) for r in screening]))
            print("SELECTIVE",name,scores,flush=True)
            return
    save_json(folder/"selective_selection.json",dict(selected=None,accepted=False,evaluated=evaluated))
    print("SELECTIVE no recruitment floor qualified",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("parent","train","onset","recruit","refine","evaluate","confirm","regression"))
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--candidate",choices=("selected","onset","recruited","selective"),default="selected")
    args=parser.parse_args()
    folder=args.output
    if args.stage=="parent":
        plan=prepare(folder)
        run_requests(folder/"parent",plan["training"],[("v21",BASE)],args.workers)
    elif args.stage=="train":
        train(folder,args.workers)
    elif args.stage=="onset":
        train_onset(folder,args.workers)
    elif args.stage=="recruit":
        train_recruitment(folder,args.workers)
    elif args.stage=="refine":
        refine_recruitment(folder,args.workers)
    elif args.stage=="evaluate":
        evaluate_candidate(folder,args.candidate,args.workers)
    elif args.stage=="regression":
        case=read(folder/"recruited_plan.json")["known_regression"]
        name=args.candidate
        run_requests(folder/(name+"_regression"),[case],[(name,folder/(name+".pt"))],args.workers)
    else:
        prefix="" if args.candidate=="selected" else args.candidate+"_"
        cases=read(folder/(prefix+"plan.json"))["confirmation"]
        run_requests(folder/(prefix+"confirmation"),cases,
                     [("v21",BASE),(args.candidate,folder/(args.candidate+".pt"))],args.workers)


if __name__=="__main__":
    main()
