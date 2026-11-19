"""Learn from successful four-wall and crossing continuations on matched Go2 prefixes."""
import argparse
from copy import deepcopy
from pathlib import Path
from shutil import copy2

from channel_competition.crossing_choice_learning import switch_trials
from channel_competition.passage_intent_learning import evaluate_stage
from channel_competition.wall_entry_learning import ARCHIVE as OLDER, EVIDENCE, panel as old_panel, read
from channel_competition.wall_retention_report import paired,summary
from common.experiment import save_json


RUN = Path("channel_competition/results/passage_recovery_01")
MODELS = Path("channel_competition/models/passage_recovery_01")
ARCHIVE = EVIDENCE/"wall_entry_01.json"
BASE = Path("channel_competition/models/wall_entry_01/progress.pt")


def known(archive):
    panel,_ = old_panel(read(OLDER))
    panel.update({"last_"+k:v for k,v in archive["freeze"]["conditions"].items()})
    refs = {**archive["known_episodes"]["v36"],**{"last_"+k:v for k,v in archive["fresh_episodes"]["v36"].items()}}
    return panel,refs


def branches(folder,workers):
    old = read(ARCHIVE)
    plan = old["freeze"]
    models = {**plan["models"],"v15":plan["family_references"]["mixed"]}
    trials = []
    for key,teacher,times,stations in (("four_c","v35",(3.94,6.94,12.54),()),("cross","v15",(),(7.,11.2,13.))):
        for before,after in (("v36",teacher),(teacher,"v36")):
            rows = (old["family_reference_episodes"] if before=="v15" else old["fresh_episodes"])[before]
            archived = rows[key]
            row = dict(archived,source=archived["source"].replace("\\","/"))
            if not Path(row["source"]).is_file():
                data = evaluate_stage(folder,"restore_"+before+"_"+key,{before:Path(models[before])},
                                      {key:plan["conditions"][key]},1)
                row = data[before][key]
                if (row["safe"],row["time_s"]) != (archived["safe"],archived["time_s"]):
                    raise ValueError("Original reference regeneration differs on "+key)
            for cut in [dict(switch_s=t) for t in times]+[dict(station=x) for x in stations]:
                trials.append(dict(first=before,first_checkpoint=models[before],after=after,checkpoint=models[after],
                    reference=row["source"],intent_seed=row["intent_seed"],condition=key,**cut))
    switch_trials(folder,trials,workers,"branches")


def survey(folder,workers):
    plan = read(ARCHIVE)["freeze"]
    panel = {}
    for i in range(6):
        case = deepcopy(plan["conditions"]["four_c"][0])
        case["seed"] = 129101+i
        spec = case["spec"]
        spec["start"][1] += (-.2,0.,.2)[i//2]
        if i%2:
            for name in ("start","goal"):
                spec[name][1] *= -1.
                spec[name][2] *= -1.
            for obj in spec["objects"]:
                obj["center"][1] *= -1.
                obj["yaw"] = -obj.get("yaw",0.)
        spec["name"] += "_approach_"+str(i)
        panel["approach_"+str(i)] = [case,129201+i]
    save_json(folder/"survey_plan.json",panel)
    evaluate_stage(folder,"survey",{k:Path(plan["models"][k]) for k in ("v35","v36")},panel,workers)


def screen(folder,workers):
    panel,_ = known(read(ARCHIVE))
    cases = {k:panel["last_"+k] for k in ("four_c","cross","four_b","long_mover")}
    evaluate_stage(folder,"screen",{k:folder/(k+".pt") for k in ("combined","brief")},cases,workers)
    for name,key in (("early","four_c"),("yield","cross")):
        evaluate_stage(folder,"isolated_"+name,{name:folder/(name+".pt")},{key:cases[key]},workers)


def development(folder):
    panel,refs = known(read(ARCHIVE))
    panel.update({"dev_"+k:v for k,v in read(folder/"survey_plan.json").items()})
    refs.update({"dev_"+k:v for k,v in read(folder/"survey.json")["v36"].items()})
    return panel,refs


def shortlist(folder,workers):
    screens = read(folder/"screen.json")
    def rank(key):
        rows = screens[key]
        return (sum(r["safe"] for r in rows.values()),sum(rows[k]["safe"] for k in ("four_c","cross")),
                -sum(r["time_s"] for r in rows.values()),key=="brief")
    name = max(screens,key=rank)
    panel,refs = development(folder)
    keys = ("crossing_a","crossing_118203","new_phase_right","restart_left","four_walls","prev_four_a",
            "prev_four_b","last_standard_exit","dev_approach_2","dev_approach_3","last_four_a","last_far_entry")
    rows = evaluate_stage(folder,"shortlist",{name:folder/(name+".pt")},{k:panel[k] for k in keys},workers)[name]
    checked = {**{"last_"+k:v for k,v in screens[name].items()},**rows}
    save_json(folder/"leader.json",dict(name=name,episodes=checked,
        lost=[k for k,r in checked.items() if refs[k]["safe"] and not r["safe"]],
        rescued=[k for k,r in checked.items() if r["safe"] and not refs[k]["safe"]]))


def guards(folder,workers):
    leader = read(folder/"leader.json")
    name = leader["name"]
    panel,refs = development(folder)
    checked = leader["episodes"]
    rest = {k:v for k,v in panel.items() if k not in checked}
    added = evaluate_stage(folder,"guards",{name:folder/(name+".pt")},rest,workers)[name]
    rows = {**checked,**added}
    output = MODELS if folder.resolve()==RUN.resolve() else folder/"models"
    output.mkdir(parents=True,exist_ok=True)
    for label in ("combined","brief","yield","early"):
        copy2(folder/(label+".pt"),output/(label+".pt"))
    save_json(folder/"selection.json",dict(name=name,checkpoint=(output/(name+".pt")).as_posix(),
        episodes=rows,summary=summary(rows),compared=paired(refs,rows)))


def controls(folder,workers):
    import torch
    from channel_competition.passage_recovery_fit import student
    from channel_competition.retention_learning import save_student
    sel = read(folder/"selection.json")
    panel,_ = development(folder)
    net = student()
    net.early_mix.fill_(1.)
    net.cross_mix.fill_(1.)
    net.carry_early.fill_(float(sel["name"]=="combined"))
    save_student(folder/"zero.pt",net,dict(parent=BASE.as_posix(),new_updates=0))
    data = torch.load(sel["checkpoint"],map_location="cpu",weights_only=True)
    net.load_state_dict(data["model"])
    net.cross_mix.zero_()
    save_student(folder/"selected_early.pt",net,dict(parent=sel["checkpoint"],forward_withdrawal=False))
    evaluate_stage(folder,"zero",{"zero":folder/"zero.pt"},{k:panel["last_"+k] for k in ("four_c","four_b","cross")},workers)
    evaluate_stage(folder,"selected_early",{"early":folder/"selected_early.pt"},{"four_c":panel["last_four_c"]},1)
    originals = read(folder/"branches.json")
    trials = []
    for key,start,stop,t in (("cross","v36","v37",32.04),("four_c","v37","v36",3.94),
                             ("four_c","v36","v37",3.94)):
        parent = next(r for r in originals if r["first"]=="v36" and r["condition"]==key)
        src = parent["reference"] if start=="v36" else sel["episodes"]["last_"+key]["source"]
        weights = {"v36":BASE.as_posix(),"v37":sel["checkpoint"]}
        trials.append(dict(first=start,after=stop,first_checkpoint=weights[start],checkpoint=weights[stop],
            reference=src,intent_seed=parent["intent_seed"],switch_s=t,condition=key))
    switch_trials(folder,trials,workers,"learned_branches")


def confirm(folder,workers):
    sel = read(folder/"selection.json")
    old = read(ARCHIVE)
    panel,_ = development(folder)
    templates = (("four_a","last_four_a"),("four_b","last_four_b"),("mirror","dev_approach_5"),
                 ("eight","last_eight"),("cross_a","last_cross"),("cross_b","last_cross"),
                 ("cross_left","crossing_left"),("restart","last_restart"))
    conditions = {k:[dict(panel[source][0],seed=130201+i),130301+i] for i,(k,source) in enumerate(templates)}
    pairs = (("far","four_a","last_far_entry"),("long_mover","cross_a","last_long_mover"),
             ("shifted","cross_b","new_phase_right"),("long_wall","restart","last_long_wall"))
    for k,baseline,source in pairs:
        case,intent = conditions[baseline]
        conditions[k] = [dict(panel[source][0],seed=case["seed"]),intent]
    models = {"v36":BASE,"v37":Path(sel["checkpoint"])}
    teachers = {"v35":old["freeze"]["models"]["v35"],"v15":old["freeze"]["family_references"]["mixed"],
                "v21":old["freeze"]["family_references"]["static"]}
    save_json(folder/"freeze.json",dict(choice=sel["name"],checkpoints={k:v.as_posix() for k,v in models.items()},
        teachers=teachers,conditions=conditions,streams=[k for k,_ in templates],pairs={k:base for k,base,_ in pairs},
        selection="Primary screen prioritized complete passes, target rescues, then time. Held-out streams opened after the full known panel."))
    evaluate_stage(folder,"confirmation",models,conditions,workers)
    for family,names in (("static",("v35","v21")),("mixed",("v15",))):
        sub={k:v for k,v in conditions.items() if v[0]["spec"]["family"]==family}
        evaluate_stage(folder,"confirm_"+family,{k:Path(teachers[k]) for k in names},sub,workers)


def zero_panel(folder,workers):
    panel,_ = development(folder)
    prior = {"last_"+k:v for k,v in read(folder/"zero.json")["zero"].items()}
    rest = {k:v for k,v in panel.items() if k not in prior}
    model = {"zero":folder/"zero.pt"}
    known = evaluate_stage(folder,"zero_known",model,rest,workers)["zero"]
    fresh = evaluate_stage(folder,"zero_confirm",model,read(folder/"freeze.json")["conditions"],workers)["zero"]
    model_dir = Path(read(folder/"selection.json")["checkpoint"]).parent
    copy2(model["zero"],model_dir/"zero.pt")
    save_json(folder/"zero_panel.json",dict(known={**prior,**known},fresh=fresh,additional=len(known)+len(fresh)))


def attribution(folder,workers):
    import torch
    from channel_competition.passage_recovery_fit import student
    from channel_competition.retention_learning import save_student
    selection = read(folder/"selection.json")
    zeros = read(folder/"zero_panel.json")["known"]
    panel,_ = development(folder)
    differing = {k:v for k,v in panel.items() if zeros[k]["safe"] != selection["episodes"][k]["safe"]}
    models = {}
    parent = torch.load(folder/"zero.pt",map_location="cpu",weights_only=True)["model"]
    trained = torch.load(selection["checkpoint"],map_location="cpu",weights_only=True)["model"]
    for label,fields in (("trained_early",("early_midpoint","early_log_gain")),
                         ("trained_forward",("forward_context","forward_bias"))):
        net = student()
        net.load_state_dict({**parent,**{k:trained[k] for k in fields}})
        models[label] = folder/(label+".pt")
        save_student(models[label],net,dict(zero_checkpoint="zero.pt",donor=selection["checkpoint"],fields=fields))
    if differing:
        evaluate_stage(folder,"attribution",models,differing,workers)
    else:
        save_json(folder/"attribution.json",{label:{} for label in models})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("branches","survey","fit","screen","shortlist","guards","controls","confirm","zero_panel","attribution","report"))
    parser.add_argument("--folder",type=Path,default=RUN)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    if args.stage=="fit":
        from channel_competition.passage_recovery_fit import fit
        fit(args.folder)
    elif args.stage=="report":
        from channel_competition.passage_recovery_report import report
        report(args.folder)
    else:
        {"branches":branches,"survey":survey,"screen":screen,"shortlist":shortlist,
         "guards":guards,"controls":controls,"confirm":confirm,"zero_panel":zero_panel,"attribution":attribution}[args.stage](args.folder,args.workers)
