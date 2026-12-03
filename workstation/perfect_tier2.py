"""Fixed endpoints, blind-independent calibration and matched CPU evaluation."""
from itertools import product
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from channel_competition.train_e2e import BC_BASES, BC_PPO, BC_PPO_FT, RANDINIT, new_model
from workstation.perfect_bc import OUT, save_initial
from workstation.perfect_common import BLIND, HELD, MODELS, ROOT, SEEDS, FROZEN, benchmark, launch, read, seeded, write
from workstation.perfect_stats import buckets, detailed, load_suite, paired, pass_ci

BC_ONLY = tuple(k+"_bc_only" for k in BC_BASES)
TRAINED = (RANDINIT,*BC_PPO,"track_attn_gru_m2")
NEURAL = (*TRAINED,*BC_ONLY)
MODERN = ("c3bf_qp_cal","orca_3dlp")
CAL = (5000113,5000227)
GROUP = "supplementary_controlled_comparisons"


def lock(path, spec):
    if path.exists():
        if read(path) != spec:
            raise ValueError(f"Protocol mismatch at {path}")
    else:
        write(path,spec)


def grid():
    return dict(c3bf_qp_cal=[dict(margin=.02,barrier_gain=g,slack_penalty=p)
                             for g,p in product((.5,1.5),(25.,100.))],
                orca_3dlp=[dict(margin=m,horizon=h) for m,h in product((.02,.06),(1.5,3.))])


def protocol():
    lock(ROOT/"supplement_protocol.json",dict(comparison_group=GROUP, trained=list(TRAINED),bc_only=list(BC_ONLY),
         seeds=list(SEEDS),profile="v2",round=200,environment_steps=3276800,optimizer_steps=12800,
         action_delay_max=1, train_selection="fixed endpoint",bc_selection="minimum validation action MSE on held-out planar training worlds, patience 3, maximum 20 epochs",
         bc_train_transitions=245760,bc_val_transitions=81920,bc_window=32,
         randinit="raw/scalar parameters N(0,0.35^2), Xavier uniform linear weights, unchanged critic and log_std",
         round0="all five fixed training seeds, no outcome gate",blind_seeds=list(BLIND),heldout=HELD,
         delay_steps=[0,5,10,12,15], planner_calibration_seeds=list(CAL),planner_grid=grid(),
         planner_selection="Maximize passes, then minimize collisions, then maximize mean all-episode minimum clearance, then first grid entry",
         bootstrap_draws=10000,bootstrap_seed=101,paired_clearance="two-sided Wilcoxon on base-layout averages",
         bc_only_assessment="One heldout and one blind evaluation per initial endpoint, before PPO. Phase 3 reuses these rows."))


def check_endpoint(method, seed, *, training_root=ROOT):
    p=OUT/f"{method}_s{seed}.pt"
    selected=torch.load(p,map_location="cpu",weights_only=True)
    t=selected["training"]
    if (selected["round_index"],t["method"],t["seed"],t["environment_steps"],t["optimizer_steps"],
        t["profile"],t["action_delay_max"],t["comparison_group"])!=(200,method,seed,3276800,12800,"v2",1,GROUP):
        raise ValueError(p)
    reference=torch.load(MODELS/f"flynav_core_v2_s{seed}.pt",map_location="cpu",weights_only=True)["training"]
    schedule = dict(reference["schedule"])
    if method in BC_PPO_FT:
        schedule["actor_lr_factor"] = 0.3
    if t["schedule"] != schedule or any(t[k]!=reference[k] for k in ("reward","curriculum","action_delay_max")):
        raise ValueError(f"Training protocol differs from frozen DrosoNav: {p}")
    folder=training_root/"train"/method/f"seed_{seed}"
    import json
    with (folder/"ppo.jsonl").open() as stream:
        logged=[json.loads(line)["round"] for line in stream]
    if logged!=list(range(1,201)):
        raise ValueError(f"Absent or duplicated PPO rounds in {folder}")
    final=torch.load(folder/"round_200.pt",map_location="cpu",weights_only=True)
    if selected["model"].keys()!=final["model"].keys() or not all(torch.equal(v,final["model"][k]) and
         torch.isfinite(v).all() for k,v in selected["model"].items()):
        raise ValueError(f"Endpoint mismatch: {p}")
    if min(int(v["step"]) for v in final["optimizer"]["state"].values())!=12800 or max(
           int(v["step"]) for v in final["optimizer"]["state"].values())!=12800:
        raise ValueError(f"Adam step count: {p}")
    curve=read(folder/"learning_curve.json")
    if (curve[-1]["round"],curve[-1]["environment_steps"],curve[-1]["optimizer_steps"])!=(200,3276800,12800):
        raise ValueError(f"Invalid learning curve: {folder}")
    return dict(method=method,seed=seed,path=str(p),round=200,environment_steps=3276800,optimizer_steps=12800,
                first_validation=curve[0]["pass_rate"],final_validation=curve[-1]["pass_rate"],
                peak_validation=max(r["pass_rate"] for r in curve))


def train_method(method):
    for seed in SEEDS:
        if not (OUT/f"{method}_s{seed}.pt").exists():
            args=["--output",ROOT,"--models",method,"--seeds",seed,"--device","cuda","--profile","v2",
                  "--rounds",40,"--action-delay-max",1,"--resume"]
            if method in BC_PPO or method==RANDINIT:
                base=BC_PPO[method]+"_bc_only" if method in BC_PPO else RANDINIT+"_round0"
                args.extend(["--initial-policy",OUT/f"{base}_s{seed}.pt"])
            launch("channel_competition.train_e2e",args,f"ppo_{method}_s{seed}")
        check_endpoint(method,seed)


def suite(folder, layout, names, delay=0, tuning=None):
    # Completed benchmark manifests are validated and reused without running a second evaluation.
    path=ROOT/folder
    if not (path/"benchmark_summary.json").is_file():
        benchmark(folder,layout,names,delay,OUT,tuning=tuning)
    plan=read(path/"manifest.json")
    if plan.get("comparison_group")!=GROUP or plan.get("planner_tuning",{})!=(tuning or {}):
        raise ValueError(f"Planner tuning mismatch in {path}")
    return load_suite(path,layout,names,delay)


def bc_startpoints():
    groups={}
    for method in BC_ONLY:
        endpoints=seeded(method)
        held=load_suite(ROOT/f"bc_only/layout_{HELD}",HELD,endpoints)
        blind=[r for layout in BLIND for r in load_suite(ROOT/f"bc_only/layout_{layout}",layout,endpoints)]
        by_seed={}
        for seed,name in zip(SEEDS,endpoints):
            curve=read(ROOT/"bc"/method/f"seed_{seed}"/"curve.json")
            best=min(curve,key=lambda row:row["validation_action_mse"])
            by_seed[str(seed)]=dict(epochs=len(curve),selected_epoch=best["epoch"],
                planar_validation_action_mse=best["validation_action_mse"],
                heldout_pass=sum(r["safe_completed"] for r in held if r["preset"]==name),
                blind_pass=sum(r["safe_completed"] for r in blind if r["preset"]==name))
        groups[method]=dict(heldout100=pass_ci(held),blind300=pass_ci(blind),by_seed=by_seed)
    write(ROOT/"t2_bc_only_startpoints.json",dict(comparison_group=GROUP,methods=groups,
          source="Existing one-time BC-only evaluations, reused in Phase 3."))


def phase2():
    protocol()
    launch("pytest",["-q","-p","no:cacheprovider","tests/test_perfect_supplement.py"],"pytest_supplement_before_training")
    start=RANDINIT+"_round0"
    for seed in SEEDS:
        if not (OUT/f"{start}_s{seed}.pt").is_file():
            torch.manual_seed(seed)
            save_initial(start,seed,new_model(RANDINIT),dict(initialization="unselected fixed random seed"))
    rows=suite("round0/heldout",HELD,seeded(start))
    write(ROOT/"t2_randinit_round0.json",detailed(rows))
    train_method(RANDINIT)
    for seed in SEEDS:
        launch("workstation.perfect_bc",["demos",seed],f"bc_expert_s{seed}")
        for base in BC_BASES:
            launch("workstation.perfect_bc",[base,seed],f"bc_{base}_s{seed}")
    names=[n for m in BC_ONLY for n in seeded(m)]
    for layout in (HELD,*BLIND):
        suite(f"bc_only/layout_{layout}",layout,names)
    bc_startpoints()
    for method in (*BC_PPO,"track_attn_gru_m2"):
        train_method(method)
    write(ROOT/"t2_endpoints.json",[check_endpoint(m,s) for m in TRAINED for s in SEEDS])


def calibrate():
    locked=ROOT/"planners/locked.json"
    if locked.is_file():
        record=read(locked)
        if record["grid"]!=grid() or record["layout_seeds"]!=list(CAL):
            raise ValueError(locked)
        return record["selected"]
    log={}
    selected={}
    for method,params in grid().items():
        log[method]=[]
        for i,settings in enumerate(params):
            rows=[]
            for seed in CAL:
                rows+=suite(f"planners/calibration/{method}_{i}/layout_{seed}",seed,[method],
                            tuning={method:settings})
            log[method].append(dict(parameters=settings,**detailed(rows)["all"]))
        best=max(range(len(params)),key=lambda j:(log[method][j]["passed"],-log[method][j]["failure_flags"]["collision"],
                                                  log[method][j]["mean_min_clearance_m"]))
        selected[method]=params[best]
    write(ROOT/"planners/calibration.json",log)
    write(locked,dict(locked_at_utc=datetime.now(timezone.utc).isoformat(),layout_seeds=CAL,grid=grid(),selected=selected,
                      cone_form="Outside cover discs h=p.q+(sqrt(q.q+0.01^2)-0.01)*sqrt(p.p-R^2); row enforces h_dot+gain*h. Inside use squared-distance recovery.",
                      qp_metric="Each nonconstant barrier row is normalized in forward-cover-disc velocity coordinates before shared-slack penalization. Command and acceleration bounds are hard.",
                      orca_fallback="For an infeasible half-plane intersection, minimize maximum normalized violation over v, angular velocity and nonnegative slack under hard actuator bounds. Break ties by distance to the preferred command."))
    return selected


def phase3():
    protocol()
    for m in TRAINED:
        for seed in SEEDS:
            check_endpoint(m,seed)
    tuned=calibrate()
    allrows={layout:{} for layout in (HELD,*BLIND)}
    for layout,methods in allrows.items():
        methods["flynav_core_v2"]=load_suite(FROZEN/("eval_dev" if layout==HELD else "eval_blind300")/f"layout_{layout}",
                                              layout,seeded("flynav_core_v2"))
        for m in NEURAL:
            folder=("bc_only" if m in BC_ONLY else f"t2/{m}") + f"/layout_{layout}"
            if m in BC_ONLY:
                methods[m]=load_suite(ROOT/folder,layout,seeded(m))
            else:
                methods[m]=suite(folder,layout,seeded(m))
        for m in MODERN:
            methods[m]=suite(f"t2/{m}/layout_{layout}",layout,[m],tuning={m:tuned[m]})
    delay={}
    for tick in (0,5,10,12,15):
        delay[tick]={}
        for m in (*TRAINED,*MODERN):
            if m in MODERN and tick==15:
                continue
            rows=(allrows[HELD][m] if tick==0 else suite(f"t2/delay_{tick}/{m}",HELD,[m] if m in MODERN else seeded(m),
                  tick,tuning={m:tuned[m]} if m in MODERN else None))
            delay[tick][m]=pass_ci(rows)
    blind={}
    reference=[r for s in BLIND for r in allrows[s]["flynav_core_v2"]]
    held={}
    for m in (*NEURAL,*MODERN):
        rows=[r for s in BLIND for r in allrows[s][m]]
        blind[m]=dict(**detailed(rows),absolute=pass_ci(rows),paired=paired(rows,reference))
        for field in ("family","pattern"):
            controls=buckets(reference,field)
            for key,group in buckets(rows,field).items():
                blind[m][field][key]["paired"]=paired(group,controls[key])
        held[m]=dict(**detailed(allrows[HELD][m]),absolute=pass_ci(allrows[HELD][m]))
    write(ROOT/"t2_supplementary_blind300.json",dict(comparison_group=GROUP,reference=detailed(reference),blind300=blind,
          heldout100=held,heldout100_added_delay_steps=delay,randinit_round0=read(ROOT/"t2_randinit_round0.json"),
          bc_only_startpoints=read(ROOT/"t2_bc_only_startpoints.json")["methods"],planner_parameters=tuned,bootstrap_draws=10000,bootstrap_seed=101))


if __name__ == "__main__":
    import sys
    {"protocol":protocol,"phase2":phase2,"phase3":phase3}[sys.argv[1]]()
