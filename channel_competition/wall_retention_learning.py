"""Train and physically compare selective retention of persistent intentions before the first wall."""
import argparse
from copy import deepcopy
from pathlib import Path

from channel_competition.passage_intent_learning import ARCHIVE, EVIDENCE, cases, evaluate_stage, read, switch_trials
from common.experiment import save_json


RUN = Path("channel_competition/results/wall_retention_01")
MODELS = Path("channel_competition/models/wall_retention_01")
SOURCE = EVIDENCE / "passage_intent_01.json"
BASE = Path("channel_competition/models/passage_intent_01/surface.pt")
GLOBAL = BASE.with_name("global.pt")


def known(old):
    panel = cases(read(ARCHIVE))
    rows = dict(old["surface_full"]["episodes"])
    for group in ("mixed", "static"):
        panel.update({"fresh_"+k:v for k,v in old["freeze"][group].items()})
        rows.update({"fresh_"+k:v for k,v in old["confirm_"+group]["v34"].items()})
    return panel, rows


def early(folder, workers):
    old = read(SOURCE)
    trials = []
    panel = {"four_walls":old["freeze"]["static"]["four_walls"]}
    for origin, receiver, archived in ((BASE, GLOBAL, old["confirm_static"]["v34"]["four_walls"]),
                                       (GLOBAL, BASE, old["compare_global"]["global"]["four_walls"])):
        row = dict(archived,source=archived["source"].replace("\\", "/"))
        if not Path(row["source"]).exists():
            rows = evaluate_stage(folder,"parent_"+origin.stem,{origin.stem:origin},panel,workers)
            row = rows[origin.stem]["four_walls"]
            if (row["safe"],row["time_s"]) != (archived["safe"],archived["time_s"]):
                raise ValueError("Parent regeneration differs from the archived four-wall run")
        for cut in (2.54, 5.04, 9.04):
            trials.append(dict(first=origin.stem, first_checkpoint=origin.as_posix(), after=receiver.stem,
                checkpoint=receiver.as_posix(), reference=row["source"], intent_seed=row["intent_seed"],
                switch_s=cut, record_stations=[3., 4.3, 6.2], condition="four_walls_123505"))
    switch_trials(folder, trials, workers, "early")


def screen(folder, workers):
    panel, _ = known(read(SOURCE))
    keys = ("fresh_four_walls","new_phase_right","restart_left","fresh_longer_wall_left","fresh_eight_walls_right")
    evaluate_stage(folder,"screen",{k:folder/(k+".pt") for k in ("direct","imagined")},
                   {k:panel[k] for k in keys},workers)


def select(folder, workers):
    from shutil import copy2
    old = read(SOURCE)
    panel, parent = known(old)
    screen_rows = read(folder/"screen.json")
    subset = next(iter(screen_rows.values()))
    rest = evaluate_stage(folder,"guards",{k:folder/(k+".pt") for k in screen_rows},
                         {k:v for k,v in panel.items() if k not in subset},workers)
    full = {k:{**screen_rows[k], **rest[k]} for k in screen_rows}
    def rank(k):
        rows = full[k]
        return (sum(r["safe"] for r in rows.values()), sum(r["safe"] and parent[c]["safe"] for c,r in rows.items()),
                k=="direct")
    best = max(full,key=rank)
    rows = full[best]
    lost = [k for k in rows if parent[k]["safe"] and not rows[k]["safe"]]
    rescued = [k for k in rows if rows[k]["safe"] and not parent[k]["safe"]]
    output = MODELS if folder.resolve()==RUN.resolve() else folder/"models"
    output.mkdir(parents=True, exist_ok=True)
    for name in screen_rows:
        copy2(folder/(name+".pt"),output/(name+".pt"))
    save_json(folder/"selection.json",dict(candidate=best,checkpoint=(output/(best+".pt")).as_posix(),
        parent_passed=sum(r["safe"] for r in parent.values()),passed=sum(r["safe"] for r in rows.values()),
        rescued=rescued,lost=lost,eligible=bool(rescued and not lost),episodes=rows,
        comparison=full,rule="Compare all 34 known conditions with equal budgets. Prioritize safe passes, then preserved parent successes; on a tie prefer direct imitation."))


def confirm(folder, workers):
    picked = read(folder/"selection.json")
    old = read(SOURCE)
    plan = {}
    for i, (key, group, template) in enumerate((
            ("four_a","static","four_walls"),("four_b","static","four_walls"),
            ("eight","static","eight_walls_right"),("cross","mixed","crossing_right"),
            ("restart","mixed","restart_left"),("long_wall","mixed","longer_wall_left"))):
        original, _ = old["freeze"][group][template]
        plan[key] = [dict(original,seed=125501+i),125601+i]
    # Break the training association between measured rectangular aspect and motion.
    for name, source, moving in (("long_mover","cross",True), ("short_wall","four_a",False)):
        case, intent = deepcopy(plan[source])
        for obj in case["spec"]["objects"]:
            if (moving and obj["name"].startswith("cross")) or (not moving and obj["name"]=="wall_1"):
                obj["half_size"][1] = .70 if moving else .28
        case["spec"]["name"] += "_"+name
        plan[name] = [case,intent]
    selected = Path(picked["checkpoint"])
    methods = {"v34":BASE, **{k:selected.with_name(k+".pt") for k in ("direct","imagined")}}
    save_json(folder/"frozen_plan.json",dict(candidate=picked["candidate"],conditions=plan,
        methods={k:v.as_posix() for k,v in methods.items()},
        rule="Candidate chosen using known cases only. Six streams plus two paired shape changes. "
             "Both fitted objectives are fixed before these conditions; no reselection on confirmation."))
    evaluate_stage(folder,"confirmation",methods,plan,workers)


def initial(folder, workers):
    from channel_competition.retention_learning import save_student
    from channel_competition.wall_retention_fit import make_student
    save_student(folder/"initial.pt",make_student(),dict(parent=BASE.as_posix(),updates=0))
    panel, _ = known(read(SOURCE))
    keys = ("fresh_four_walls","new_phase_right","restart_left")
    evaluate_stage(folder,"initial",{"initial":folder/"initial.pt"},{k:panel[k] for k in keys},workers)


def diagnose(folder, workers):
    selection = read(folder/"selection.json")
    name = selection["candidate"]
    fresh = read(folder/"confirmation.json")
    trials = []
    for key in ("four_a","four_b"):
        base, candidate = fresh["v34"][key], fresh[name][key]
        if base["safe"] and not candidate["safe"]:
            checkpoint = Path(selection["checkpoint"])
            for source, first, after, cuts in ((candidate,checkpoint,BASE,(5.04,9.04)),
                                               (base,BASE,checkpoint,(9.04,))):
                for cut in cuts:
                    trials.append(dict(first=first.stem,first_checkpoint=first.as_posix(),after=after.stem,
                        checkpoint=after.as_posix(),reference=source["source"],intent_seed=source["intent_seed"],
                        switch_s=cut,record_stations=[3.,4.3,6.2],condition=key))
    if trials:
        switch_trials(folder,trials,workers,"diagnosis")
    else:
        save_json(folder/"diagnosis.json",[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("early","fit","screen","select","confirm","initial","diagnose","report"))
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.stage == "fit":
        from channel_competition.wall_retention_fit import train
        train(args.folder)
    elif args.stage == "report":
        from channel_competition.wall_retention_report import report
        report(args.folder)
    else:
        {"early":early,"screen":screen,"select":select,"confirm":confirm,"initial":initial,
         "diagnose":diagnose}[args.stage](args.folder,args.workers)


if __name__ == "__main__":
    main()
