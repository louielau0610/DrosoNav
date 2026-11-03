"""Small matched Go2 study: common demonstrations, GPU fitting, real-physics search."""
import argparse
import copy
import json
import shutil
import time
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ..policy import InterfacePolicy
from ..statistics import interval
from .control import Settings, Go2Plant, ReferencePolicy
from .run import episode

SEEDS = [801, 802, 803]
METHODS = ["functional_memory", "generic_memory", "ca"]
HERE = Path(__file__).parent
PLANTS = {}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def cases(seed, count):
    rng = np.random.default_rng(seed)
    result = []
    for j in range(count):
        angle = [-.6, 0., .6][j % 3]
        speed = [.12, .28][(j//3) % 2]
        result.append(dict(id=f"go2_{seed}_{j}", profile=dict(angle=angle, speed=speed,
            heading_time=float(rng.uniform(1.7, 2.3)), speed_time=float(rng.uniform(1.6, 2.4))),
            settings=dict(friction=float(rng.uniform(.7, .9)), motor_tau=float(rng.uniform(.006, .010))),
            phase0=float(rng.uniform(0., .12))))
    return result


def physical(policy, case):
    c = Settings(**case["settings"])
    key = tuple(asdict(c).values())
    if key not in PLANTS: PLANTS[key] = Go2Plant(c)
    return episode(policy, settings=c, duration=8., phase0=case["phase0"], profile=case["profile"],
                   disturbance=case.get("disturbance"), plant=PLANTS[key])


def initialize(out):
    out.mkdir(parents=True, exist_ok=False)
    source = out/"source"; source.mkdir()
    for file in HERE.glob("*.py"): shutil.copy2(file, source/file.name)
    shutil.copy2(HERE/"protocol.md", source/"protocol.md")
    for name in ("policy.py", "statistics.py"):
        shutil.copy2(HERE.parent/name, source/name)
    save(out/"protocol.json", dict(methods=METHODS, seeds=SEEDS, demonstration_seed=549101,
        development_seed=549201, confirmation_seed=549301, supervised_updates=1200,
        supervised_budgets=[100, 400, 1200], batch_per_seed=2048, es_rounds=16,
        directions=3, candidates_per_round=6, cases_per_candidate=2,
        sigma=.015, es_lr=.008, settings=asdict(Settings()), test_generated=False))
    train, dev = cases(549101, 12), cases(549201, 6)
    save(out/"train_cases.json", train); save(out/"dev_cases.json", dev)
    for label, worlds in (("train", train), ("dev", dev)):
        traces = []; metrics = []
        for case in worlds:
            metric, trace = physical(ReferencePolicy(Settings(**case["settings"])), case)
            metric.update(case_id=case["id"]); metrics.append(metric)
            np.savez_compressed(out/f"demo_{case['id']}.npz", **trace)
            traces.append({key: trace[key].astype(np.float32) for key in ("global_obs", "local_obs", "history", "raw_activity")})
            print(f"Go2 demo {case['id']}: fall={metric['fall']} speed={metric['speed_mae']:.3f} heading={metric['heading_mae']:.3f}", flush=True)
        np.savez_compressed(out/f"{label}_data.npz", **{key:np.concatenate([t[key] for t in traces]) for key in traces[0]})
        save(out/f"{label}_reference_metrics.json", metrics)


def device_model(kind, seeds, device):
    model = InterfacePolicy(kind, seeds, 4).to(device)
    model.side, model.role = model.side.to(device), model.role.to(device)
    return model


def supervised_loss(model, data, indices):
    seeds, batch = indices.shape
    g, local = data["global_obs"][indices], data["local_obs"][indices]
    history, target = data["history"][indices], data["raw_activity"][indices]
    model.batch = batch; model.state = history
    command = model((g.reshape(-1, 7), local.reshape(-1, 4, 5))).reshape(seeds, batch, 4)
    short, extend = target.unbind(-1)
    target_command = -.03*short+(.03-.03*short+.04*extend)*local[..., 4]
    loss = ((command-target_command)/.06).square().mean((1, 2))
    loss = loss+.05*(model.state-target).square().mean((1, 2, 3))
    return loss


def benchmark(out):
    torch.set_num_threads(1)
    raw = dict(np.load(out/"train_data.npz"))
    rows = []; answers = []
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        d = {k:torch.as_tensor(v, device=device) for k,v in raw.items()}
        model = device_model("functional_memory", SEEDS, device)
        indices = torch.arange(2048, device=device)[None].expand(3, -1) % len(raw["global_obs"])
        value = supervised_loss(model, d, indices); answers.append(value.detach().cpu().numpy())
        for _ in range(5): model.zero_grad(); supervised_loss(model, d, indices).sum().backward()
        if device == "cuda": torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(30): model.zero_grad(); supervised_loss(model, d, indices).sum().backward()
        if device == "cuda": torch.cuda.synchronize()
        rows.append(dict(device=device, milliseconds_per_batch=1000*(time.perf_counter()-start)/30))
    error = float(np.max(np.abs(answers[0]-answers[-1])))
    save(out/"gpu_benchmark.json", dict(torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        timings=rows, cpu_gpu_loss_max_difference=error,
        scope="actual demonstration batch; fitting on GPU, native MuJoCo physics remains CPU"))
    print(json.dumps(dict(timings=rows, loss_difference=error)), flush=True)


def bootstrap(out, device="cuda"):
    torch.set_num_threads(1)
    train = {k:torch.as_tensor(v, device=device) for k,v in dict(np.load(out/"train_data.npz")).items()}
    dev = {k:torch.as_tensor(v, device=device) for k,v in dict(np.load(out/"dev_data.npz")).items()}
    dev_idx = torch.arange(len(dev["global_obs"]), device=device)[None].expand(3, -1)
    for kind in METHODS:
        model = device_model(kind, SEEDS, device)
        opt = torch.optim.Adam(model.parameters(), lr=.003)
        best = np.full(3, np.inf); history = []
        for step in range(1201):
            if step:
                indices = np.stack([np.random.default_rng(seed*10000+step).integers(len(train["global_obs"]), size=2048) for seed in SEEDS])
                indices = torch.as_tensor(indices, device=device)
                opt.zero_grad(set_to_none=True)
                supervised_loss(model, train, indices).sum().backward(); model.clip_gradients(); opt.step()
            if step % 100 == 0:
                with torch.no_grad(): scores = supervised_loss(model, dev, dev_idx).detach().cpu().numpy()
                for j, seed in enumerate(SEEDS):
                    dest = out/"models"/kind/str(seed); dest.mkdir(parents=True, exist_ok=True)
                    if scores[j] < best[j]:
                        best[j] = scores[j]
                        torch.save({k:v.cpu() for k,v in model.single_weights(j).items()}, dest/"sup_selected.pt")
                    if step in (100, 400, 1200): shutil.copy2(dest/"sup_selected.pt", dest/f"sup_{step}.pt")
                    history.append(dict(method=kind, seed=seed, update=step, dev_loss=float(scores[j]), best=float(best[j])))
                print(f"Go2 GPU {kind} {step}: dev_action_loss={scores.mean():.6f}", flush=True)
        pd.DataFrame(history).to_csv(out/"models"/kind/"supervised_history.csv", index=False)
    save(out/"bootstrap_complete.json", dict(device=device, torch=str(torch.__version__), seeds=SEEDS, updates=1200,
         regime="common real-physics demonstrations; one-step teacher-forced history; action loss plus .05 rate loss"))


def load_nn(out, kind, seed, budget):
    model = InterfacePolicy(kind, [seed], 4)
    file = "es_selected.pt" if budget == "es16" else f"{budget}.pt"
    model.load_state_dict(torch.load(out/"models"/kind/str(seed)/file, weights_only=True, map_location="cpu"))
    return model


def score_cases(model, worlds):
    return float(np.mean([physical(model, world)[0]["objective"] for world in worlds]))


def search_one(args):
    out, kind, seed = args
    torch.set_num_threads(1)
    train = json.loads((out/"train_cases.json").read_text()); dev = json.loads((out/"dev_cases.json").read_text())
    model = load_nn(out, kind, seed, "sup_1200")
    dest = out/"models"/kind/str(seed)
    logdir = dest/"closed_loop"; logdir.mkdir(exist_ok=False)
    opt = torch.optim.Adam(model.parameters(), lr=.008)
    vector = lambda: torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
    assign = lambda value: torch.nn.utils.vector_to_parameters(value, model.parameters())
    best = score_cases(model, dev); rows = []; candidates = []
    torch.save(model.state_dict(), dest/"es_selected.pt")
    rows.append(dict(round=0, dev_objective=best, best=best))
    print(f"Go2 initial physical dev {kind}/{seed}: cost={best:.3f}", flush=True)
    for step in range(1, 17):
        base = vector(); rng = np.random.default_rng(seed*10000+step)
        indices = rng.choice(len(train), 2, replace=False); batch = [train[i] for i in indices]
        gradient = torch.zeros_like(base)
        for direction in range(3):
            noise = torch.tensor(rng.normal(size=len(base)), dtype=torch.float32)
            values = []
            for sign in (1, -1):
                assign(base+sign*.015*noise)
                costs = []
                for world in batch:
                    metric, _ = physical(model, world); costs.append(metric["objective"])
                    candidates.append(dict(round=step, direction=direction, sign=sign, case_id=world["id"],
                        **{k:v for k,v in metric.items() if k != "settings"}))
                values.append(float(np.mean(costs)))
            gradient += (values[0]-values[1])*noise/(2*.015*3)
        assign(base); opt.zero_grad(set_to_none=True)
        offset = 0
        for parameter in model.parameters():
            parameter.grad = gradient[offset:offset+parameter.numel()].reshape_as(parameter).clone()
            offset += parameter.numel()
        model.clip_gradients(); opt.step()
        if step % 4 == 0:
            score = score_cases(model, dev)
            if score < best: best = score; torch.save(model.state_dict(), dest/"es_selected.pt")
            torch.save(model.state_dict(), logdir/f"last_{step}.pt")
            rows.append(dict(round=step, dev_objective=score, best=best))
            pd.DataFrame(rows).to_csv(logdir/"history.csv", index=False)
            pd.DataFrame(candidates).to_csv(logdir/"candidates.csv", index=False)
            print(f"Go2 closed-loop {kind}/{seed} round{step}: best={best:.3f}", flush=True)
    save(logdir/"complete.json", dict(rounds=16, candidate_episodes=len(candidates), best_dev=best))


def confirmation_cases():
    rng = np.random.default_rng(549301); worlds = []
    for j, (angle, speed) in enumerate((a,s) for a in (-.75,-.45,.45,.75) for s in (.18,.30)):
        base = dict(id=f"test549301_{j}", base_id=f"test549301_{j}", profile=dict(angle=angle, speed=speed,
            heading_time=float(rng.uniform(1.7,2.3)),speed_time=float(rng.uniform(1.6,2.4))),
            settings=dict(friction=.8,motor_tau=.008),phase0=float(rng.uniform(0.,.12)))
        for condition in ("nominal","actuator","friction","foot_slip"):
            w = copy.deepcopy(base); w["id"] += "_"+condition; w["condition"] = condition
            if condition == "actuator": w["settings"]["motor_tau"] = .02
            if condition == "friction": w["settings"]["friction"] = .4
            if condition == "foot_slip": w["disturbance"] = dict(leg=j%4,start=3.,end=5.,friction=.05)
            worlds.append(w)
    return worlds


def confirm_fit(args):
    out, kind, seed = args; torch.set_num_threads(1)
    worlds = json.loads((out/"confirmation/worlds.json").read_text()); rows = []
    for budget in ("sup_100","sup_400","sup_1200","es16"):
        for world in worlds:
            if budget in ("sup_100","sup_400") and world["condition"] != "nominal": continue
            model = load_nn(out, kind, seed, budget)
            metric, trace = physical(model, world)
            metric.update(method=kind,seed=seed,budget=budget,case_id=world["id"],base_id=world["base_id"],condition=world["condition"])
            rows.append({k:v for k,v in metric.items() if k != "settings"})
            if budget == "es16": np.savez_compressed(out/"confirmation/trajectories"/f"{kind}_{seed}_{world['id']}.npz", **trace)
    pd.DataFrame(rows).to_csv(out/"confirmation"/f"{kind}_{seed}.csv",index=False)
    return rows


def confirm(out, workers):
    for kind in METHODS:
        for seed in SEEDS: json.loads((out/"models"/kind/str(seed)/"closed_loop/complete.json").read_text())
    save(out/"frozen.json",dict(seeds=SEEDS,methods=METHODS,settings=asdict(Settings()),test_not_generated=True))
    snap = out/"frozen_source"; snap.mkdir(exist_ok=False)
    for file in HERE.glob("*.py"): shutil.copy2(file,snap/file.name)
    shutil.copy2(HERE/"protocol.md",snap/"protocol.md")
    shared=snap/"shared";shared.mkdir()
    for name in ("policy.py", "statistics.py"):
        shutil.copy2(HERE.parent/name,shared/name)
    dest=out/"confirmation";dest.mkdir(exist_ok=False);(dest/"trajectories").mkdir()
    save(dest/"worlds.json",confirmation_cases())
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows=[r for bundle in ex.map(confirm_fit,[(out,k,s) for k in METHODS for s in SEEDS]) for r in bundle]
    reference=[]
    for world in confirmation_cases():
        metric,trace=physical(ReferencePolicy(Settings(**world["settings"])),world)
        metric.update(case_id=world["id"],condition=world["condition"],base_id=world["base_id"]);reference.append(metric)
    save(dest/"reference.json",reference)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv",index=False)
    save(dest/"counts.json",dict(trained_fits=9,independent_task_contexts=8,paired_scenarios=32,
        neural_episodes=len(rows),reference_episodes=len(reference),seeds=SEEDS,final_episodes=288))
    report(out)


def report(out):
    dest=out/"confirmation";f=pd.read_csv(dest/"metrics.csv")
    columns=["speed_mae","heading_mae","speed_mae_all","heading_mae_all","fall","joint_pass","actual_speed","height_min","roll_pitch_max",
             "challenge_speed_mae","challenge_heading_mae","challenge_observed_seconds","challenge_joint_pass"]
    f.groupby(["condition","method","budget"])[columns].mean().to_csv(dest/"summary.csv")
    f.groupby(["condition","method","budget","seed"])[columns].mean().to_csv(dest/"by_seed.csv")
    f[(f.budget=="es16") & (f.fall | ~f.joint_pass)].to_csv(dest/"failures.csv",index=False)
    comparisons=[]
    for condition in f.condition.unique():
        for metric in ("speed_mae","heading_mae","fall","joint_pass"):
            part=f[(f.condition==condition)&(f.budget=="es16")]
            matrix=lambda name:part[part.method==name].pivot(index="seed",columns="base_id",values=metric).loc[SEEDS].sort_index(axis=1).to_numpy(float)
            delta=matrix("generic_memory")-matrix("functional_memory")
            if metric=="joint_pass": delta=-delta
            low,high=interval(delta)
            comparisons.append(dict(condition=condition,metric=metric,benefit=float(delta.mean()),low=low,high=high,confidence=.95,classification="exploratory three-seed"))
    save(dest/"comparisons.json",comparisons)
    penalties=[]
    final=f[f.budget=="es16"]
    for kind in METHODS:
        for metric in ("challenge_speed_mae","challenge_heading_mae","challenge_joint_pass"):
            a=final[(final.method==kind)&(final.condition=="nominal")].set_index(["seed","base_id"])[metric].astype(float)
            b=final[(final.method==kind)&(final.condition=="foot_slip")].set_index(["seed","base_id"])[metric].astype(float)
            penalties.append(dict(method=kind,metric=metric,nominal=float(a.mean()),foot_slip=float(b.mean()),
                                 paired_change=float((b-a).mean()),observed_pairs=int((b-a).notna().sum())))
    pd.DataFrame(penalties).to_csv(dest/"contact_penalties.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["init","benchmark","bootstrap","search","confirm","report"]);p.add_argument("output",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    if a.stage=="init": initialize(a.output)
    elif a.stage=="benchmark": benchmark(a.output)
    elif a.stage=="bootstrap": bootstrap(a.output,a.device)
    elif a.stage=="search":
        with ProcessPoolExecutor(max_workers=a.workers) as ex:list(ex.map(search_one,[(a.output,k,s) for k in METHODS for s in SEEDS]))
    elif a.stage=="confirm": confirm(a.output,a.workers)
    else: report(a.output)


if __name__=="__main__":main()
