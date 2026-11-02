"""Develop -> bounded GRU repair -> freeze -> one-shot independent confirmation."""
import argparse
import json
import shutil
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import differential_evolution
from .envs import Config, scenarios, wrap
from .controllers import INITIAL
from .evaluate import rollout_policy, objective_v2, metrics
from .torch_models import build_model, TorchAdapter
from .phase3_models import VERSION, VARIANTS, active_bounds, pack, unpack, policy, PopulationObjective
from .phase3_gru import repair_gru, RECIPE
from .run_phase2 import save_json, save_csv

HERE=Path(__file__).parent
PHASE2=HERE/"results"/"phase02_20261031_07"
SEEDS=[20261031,20261032,20261033]
CLASSICAL=["pid","dual","leadlag","lqr"]
TEST_RECIPE=dict(seed=731031,per_family=48,J=[[.14,.18],[.30,.34]],
    b=[[.70,.80],[1.20,1.30]],k=[[.75,.85],[1.15,1.25]],delay_steps=[0,4],
    step_degrees=[30,75,120,175],tracking_hz=[.08,.10,.16,.24],
    noise="unchanged",duration_s=12,dt=.02)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def snapshot(out):
    (out/"source").mkdir()
    for file in HERE.glob("*.py"):
        shutil.copy2(file,out/"source"/file.name)


def phase2_bio():
    entry=json.loads((PHASE2/"model_index.json").read_text(encoding="utf-8"))["bio"][0]
    p=entry["parameters"]
    return [p["gain_fast_extra"],p["gain_slow"],p["damping"],p["tau_fast"],p["gap"],p["competition"]]


def evaluate(entry, worlds, c):
    if entry["kind"] in ["gru","mlp"]:
        model=build_model(entry["kind"],hidden=16,dt=c.dt)
        model.load_state_dict(torch.load(entry["weight"],map_location="cpu",weights_only=True))
        pol=TorchAdapter(model,len(worlds["ids"]))
    else:
        pol=policy(entry["kind"],entry["parameters"],len(worlds["ids"]),c)
    trace=rollout_policy(pol,worlds,c)
    rows=metrics(trace,worlds,c,entry["name"])
    # Restricted times retain non-settling worlds rather than silently dropping them.
    for j,row in enumerate(rows):
        if row["family"] != "tracking":
            horizon=c.duration-float(worlds["event_end"][j])
            row["settle_censored"]=row["settle_or_recovery_s"] is None
            row["restricted_settle_s"]=horizon if row["settle_censored"] else row["settle_or_recovery_s"]
        else:
            row["settle_censored"],row["restricted_settle_s"]=None,None
    score=dict(failure_count=sum(r["failure"] for r in rows),objective=objective_v2(trace,worlds,c),
               nIAE_rad=float(np.mean([r["nIAE_rad"] for r in rows])))
    return rows,trace,score


def develop(out):
    out.mkdir(parents=True,exist_ok=False)
    snapshot(out)
    c=Config(); train=scenarios(seed=5100,config=c); dev=scenarios(seed=4100,config=c)
    protocol=dict(version=VERSION,date=now(),phase="development",train_seed=5100,dev_seed=4100,
        config=dev["config"],optimizer_seeds=SEEDS,budget=dict(population=48,generations=18,
        evaluations_per_seed=913,restarts=3,total_evaluations_per_structure=2739),
        objective="objective_v2 from Phase 2; train only",selection="development failures, then objective, then nIAE, then name",
        bounds={kind:active_bounds(kind) for kind in VARIANTS+CLASSICAL},
        swap="exchange transient and sustained response operators between fixed gain labels; no sign inversion",
        no_fast="zero fast readout; optimize slow gain, damping, slow tau",
        no_slow="zero slow readout; optimize transient gain, damping, short tau and gap; competition mathematically inactive",
        no_competition="set cross inhibition to zero; preserve bilateral nonnegative activities",
        test_recipe=TEST_RECIPE,gru_recipe=RECIPE,final_test_opened=False,
        statistics="paired world bootstrap, stratified by family; seeds are not independent worlds; 5000 replicates",
        primary_rules=dict(mechanism_min_relative_error=.05,mechanism_ci="98.75% Bonferroni for four ablations",
          bio_min_relative_error=.10,bio_ci="95% paired interval upper < 0",failure_margin=.02,
          overshoot_margin_rad=float(np.deg2rad(3)),action_TV_ratio=1.10,time_margin_s=.2,
          interpretation="finite-search architectural evidence only; no general biological necessity claim"))
    save_json(out/"protocol.json",protocol)
    original=phase2_bio()
    entries=[dict(name="bio_phase2",kind="full",source="phase2_frozen",parameters=original)]
    entries += [dict(name=kind+"_direct",kind=kind,source="direct_phase2",parameters=original) for kind in VARIANTS[1:]]
    for e in entries:
        rows,tr,score=evaluate(e,dev,c); e.update(score)
        save_csv(out/(e["name"]+"_dev.csv"),rows)
    fitted=json.loads((PHASE2/"classical_parameters.json").read_text(encoding="utf-8"))
    costs=[]
    for kind in VARIANTS+CLASSICAL:
        bounds=np.asarray(active_bounds(kind))
        initial=pack(kind,original) if kind in VARIANTS else np.array(fitted[kind]["values"])
        initial=np.clip(initial,bounds[:,0],bounds[:,1])
        for seed in SEEDS:
            started=time.perf_counter()
            rng=np.random.default_rng(seed)
            population=bounds[:,0]+rng.random((48,len(bounds)))*(bounds[:,1]-bounds[:,0])
            population[0]=initial
            objective=PopulationObjective(kind,train,c)
            baseline=objective(initial)
            result=differential_evolution(objective,bounds,init=population,seed=seed,maxiter=18,
                polish=False,updating="deferred",vectorized=True,tol=0,atol=0)
            best=result.x if result.fun <= baseline else initial
            e=dict(name=f"{kind}_opt_s{seed}",kind=kind,source="phase3_refit",seed=seed,
                   parameters=unpack(kind,best).tolist(),train_objective=min(float(result.fun),baseline))
            rows,tr,score=evaluate(e,dev,c); e.update(score); entries.append(e)
            save_csv(out/(e["name"]+"_dev.csv"),rows)
            save_json(out/(e["name"]+"_search.json"),objective.history)
            costs.append(dict(name=e["name"],objective_evaluations=len(objective.history),
                 world_steps=len(objective.history)*48*600,wall_seconds=time.perf_counter()-started))
            save_json(out/"registry.json",entries); save_json(out/"cost.json",costs)
            print(f"{e['name']}: calls={len(objective.history)}, dev nIAE={e['nIAE_rad']:.6f}, failures={e['failure_count']}/48",flush=True)
    save_json(out/"development_complete.json",dict(date=now(),controllers=len(entries),final_test_opened=False))


def repair(out):
    if not (out/"development_complete.json").exists():
        raise RuntimeError("Complete core development first")
    repair_gru(out/"gru_repair",scenarios(seed=5100),scenarios(seed=4100),Config(),SEEDS)


def key(entry):
    return entry["failure_count"],entry["objective"],entry["nIAE_rad"],entry["name"]


def freeze(out):
    if (out/"frozen.json").exists():
        raise RuntimeError("Already frozen; do not select again")
    if not (out/"development_complete.json").exists() or not (out/"gru_repair"/"candidates.json").exists():
        raise RuntimeError("Core development and bounded GRU repair required")
    (out/"frozen_source").mkdir()
    for file in HERE.glob("*.py"):
        shutil.copy2(file,out/"frozen_source"/file.name)
    entries=json.loads((out/"registry.json").read_text(encoding="utf-8"))
    repaired=json.loads((out/"gru_repair"/"candidates.json").read_text(encoding="utf-8"))
    expected={(seed,epoch) for seed in SEEDS for epoch in RECIPE["checkpoint_epochs"]}
    if {(e["seed"],e["epoch"]) for e in repaired} != expected:
        raise RuntimeError("Bounded GRU repair has not finished all three seeds")
    model_index=json.loads((PHASE2/"model_index.json").read_text(encoding="utf-8"))
    dev=scenarios(seed=4100); c=Config()
    for kind in ["mlp","gru"]:
        for item in model_index[kind]:
            e=dict(name=f"{kind}_phase2_s{item['seed']}",kind=kind,seed=item["seed"],source="phase2_frozen",
                   weight=str((PHASE2/"trained"/item["weight"]).resolve()))
            _,_,score=evaluate(e,dev,c); e.update(score)
            candidates=[e]+[r for r in repaired if r["seed"]==item["seed"]] if kind=="gru" else [e]
            entries.append(min(candidates,key=key))
    selected={kind:min([e for e in entries if e["kind"]==kind and e["source"]=="phase3_refit"],key=key)["name"] for kind in VARIANTS+CLASSICAL}
    selected["bio"]=min([e for e in entries if e["kind"]=="full"],key=key)["name"]
    for kind in ["mlp","gru"]:
        selected[kind]=min([e for e in entries if e["kind"]==kind],key=key)["name"]
    selected["best_classical"]=min([e for e in entries if e["name"] in [selected[k] for k in CLASSICAL]],key=key)["name"]
    selected_full=next(e for e in entries if e["name"]==selected["full"])
    entries += [dict(name=kind+"_direct_refit",kind=kind,source="direct_selected_refit",
                     parameters=selected_full["parameters"]) for kind in VARIANTS[1:]]
    (out/"frozen_weights").mkdir()
    for e in entries:
        if "weight" in e:
            target=out/"frozen_weights"/(e["name"]+".pt")
            shutil.copy2(e["weight"],target); e["weight"]=str(target.resolve())
    # Re-read all dev scores under the same evaluator, including direct-refit arms.
    devrows=[]
    for e in entries:
        rows,_,score=evaluate(e,dev,c); e.update(score); devrows.extend(rows)
    save_csv(out/"development_metrics.csv",devrows)
    save_json(out/"frozen.json",dict(version=VERSION,date=now(),selected=selected,controllers=entries,
        protocol=json.loads((out/"protocol.json").read_text(encoding="utf-8")),final_test_generated=False))
    print("FROZEN",json.dumps(selected),flush=True)


def independent_worlds(recipe, c):
    """Called only after immutable controller selection and an exclusive test marker."""
    seed=recipe["seed"]
    w=scenarios(seed=seed,per_family=recipe["per_family"],config=c)
    rng=np.random.default_rng(seed+1)
    for parameter in ["J","b","k"]:
        ranges=np.array(recipe[parameter])
        side=rng.integers(0,2,len(w["ids"]))
        w[parameter]=rng.uniform(ranges[side,0],ranges[side,1])
    t=w["t"]; q=np.maximum(t-1,0)
    for j,f in enumerate(w["family"]):
        i=j%recipe["per_family"]
        direction=1 if (i//4)%2==0 else -1
        if f=="step":
            amplitude=direction*np.deg2rad(recipe["step_degrees"][i%4])
            w["amplitude"][j]=amplitude
            w["target"][:,j]=wrap(w["initial"][j]+(t>=1)*amplitude)
        elif f=="tracking":
            hz=recipe["tracking_hz"][i%4]
            w["target"][:,j]=wrap(w["initial"][j]+direction*w["amplitude"][j]*(.75*np.sin(2*np.pi*hz*q)+.25*np.sin(2*np.pi*hz*.37*q)))
    w["ids"]=[f"test_{seed}_{j:03d}" for j in range(len(w["ids"]))]
    return w


def confirm(out):
    frozen=json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    for name in ["run_phase3.py","phase3_models.py","phase3_gru.py","envs.py","controllers.py","evaluate.py","torch_models.py"]:
        if (HERE/name).read_bytes() != (out/"frozen_source"/name).read_bytes():
            raise RuntimeError(f"Frozen implementation changed: {name}")
    marker=out/"FINAL_TEST_OPENED.json"
    # Exclusive creation prevents a second opening or re-selection after inspecting scores.
    with marker.open("x",encoding="utf-8") as f:
        json.dump(dict(date=now(),freeze_date=frozen["date"],rule="one confirmation; no tuning afterwards"),f,indent=2)
    test=out/"confirmation"; test.mkdir(); (test/"trajectories").mkdir()
    c=Config(**frozen["protocol"]["config"])
    w=independent_worlds(frozen["protocol"]["test_recipe"],c)
    save_json(test/"scenarios.json",{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in w.items()})
    rows=[]; costs=[]
    for e in frozen["controllers"]:
        started=time.perf_counter()
        current,tr,_=evaluate(e,w,c); rows.extend(current)
        np.savez_compressed(test/"trajectories"/(e["name"]+".npz"),**tr)
        costs.append(dict(controller=e["name"],worlds=len(w["ids"]),wall_seconds=time.perf_counter()-started))
        save_csv(test/"metrics.csv",rows); save_json(test/"cost.json",costs)
        print(f"TEST {e['name']}: nIAE={np.mean([r['nIAE_rad'] for r in current]):.6f}, failures={sum(r['failure'] for r in current)}/{len(current)}",flush=True)
    save_json(test/"complete.json",dict(date=now(),controllers=len(frozen["controllers"]),worlds=len(w["ids"]),episodes=len(rows),no_post_test_tuning=True))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["develop","repair-gru","freeze","confirm"])
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    {"develop":develop,"repair-gru":repair,"freeze":freeze,"confirm":confirm}[args.stage](args.out)


if __name__ == "__main__":
    main()
