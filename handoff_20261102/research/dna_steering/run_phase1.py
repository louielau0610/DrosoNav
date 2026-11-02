"""Finite Phase 1 development run; never constructs a final test set."""
import argparse
import csv
import json
import platform
import shutil
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import differential_evolution
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import VERSION
from .controllers import BOUNDS, INITIAL, NAMES
from .envs import Config, scenarios
from .evaluate import rollout, objective, metrics


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def plot_world(path, j, traces, worlds, title):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    t = worlds["t"]
    target = np.unwrap(worlds["target"][:,j])-worlds["initial"][j]
    axes[0,0].plot(t, np.rad2deg(target), "k--", label="target")
    for name, tr in traces.items():
        axes[0,0].plot(t,np.rad2deg(np.unwrap(tr["theta"][:,j])-worlds["initial"][j]),label=name)
        axes[0,1].plot(t,np.rad2deg(tr["error"][:,j]),label=name)
        axes[1,0].plot(t,tr["command"][:,j],label=name+" command")
        axes[1,0].plot(t,tr["executed"][:,j],alpha=.5,linestyle=":")
        axes[1,1].plot(t,tr["omega"][:,j],label=name)
        axes[2,0].plot(tr["x"][:,j],tr["y"][:,j],label=name)
    bio = traces["bio"]
    for key in ["fast", "slow", "right", "left"]:
        axes[2,1].plot(t,bio[key][:,j],label=key)
    for ax, ylabel in zip(axes.flat,["Heading change (deg)","Error (deg)","Command / executed", "Yaw rate (rad/s)","y (m)","Bio pathway activity"]):
        ax.set_ylabel(ylabel); ax.set_xlabel("Time (s)"); ax.grid(alpha=.25)
    axes[2,0].set_xlabel("x (m)"); axes[2,0].axis("equal")
    axes[0,0].legend(); axes[2,1].legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=18)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--weights", type=Path, help="Replay frozen parameter file; skip tuning")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    (out/"plots").mkdir(); (out/"trajectories").mkdir()
    c = Config()
    w = scenarios(config=c)
    save_json(out/"protocol.json",dict(version=VERSION, phase="Phase 1 development only", config=w["config"],
        world_seed=w["seed"], worlds=len(w["ids"]), optimizer="differential_evolution; no polish",
        iterations=args.iterations, population_multiplier=args.population, seed=args.seed,
        bounds=BOUNDS, initial=INITIAL, objective="mean absolute error + .01 mean(command^2) + .001 mean(command derivative^2)",
        final_test_opened=False, date=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__)))
    save_json(out/"scenarios.json",{key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in w.items()})
    source = Path(__file__).parent
    snapshot = out/"source"
    snapshot.mkdir()
    for file in source.glob("*.py"):
        shutil.copy2(file,snapshot/file.name)
    parameters = json.loads(args.weights.read_text(encoding="utf-8")) if args.weights else {}
    rows, traces, history, costs = [], {}, [], []
    diagnostic_parameters = {}
    for kind in ["pid", "dual", "bio"]:
        started = time.perf_counter()
        if not args.weights:
            calls = []
            def loss(p):
                value = objective(rollout(kind,p,w,c),c)
                calls.append(dict(controller=kind,evaluation=len(calls),objective=value,parameters=json.dumps(list(p))))
                return value
            initial_loss = loss(INITIAL[kind])
            result = differential_evolution(loss,BOUNDS[kind],seed=args.seed,maxiter=args.iterations,
                popsize=args.population,polish=False,x0=INITIAL[kind],tol=0,atol=0,workers=1)
            best = result.x if result.fun <= initial_loss else INITIAL[kind]
            parameters[kind] = dict(names=NAMES[kind],values=list(best), objective=min(result.fun,initial_loss))
            history.extend(calls)
            worst_call=max(calls,key=lambda r:r["objective"])
            diagnostic_parameters[kind]=json.loads(worst_call["parameters"])
            costs.append(dict(controller=kind,objective_evaluations=len(calls),
                simulation_steps=len(calls)*len(w["ids"])*len(w["t"]),wall_seconds=time.perf_counter()-started))
            save_json(out/"parameters.json",parameters)
            save_csv(out/"tuning_history.csv",history)
            save_json(out/"tuning_cost.json",costs)
        started = time.perf_counter()
        tr = rollout(kind,parameters[kind]["values"],w,c)
        elapsed = time.perf_counter()-started
        traces[kind] = tr
        current = metrics(tr,w,c,kind); rows.extend(current)
        np.savez_compressed(out/"trajectories"/(kind+".npz"),**tr)
        print(f"{kind}: nIAE={np.mean([r['nIAE_rad'] for r in current]):.6f} rad, failures={sum(r['failure'] for r in current)}/{len(current)}, batched rollout={elapsed:.3f}s",flush=True)
    save_json(out/"parameters.json",parameters)
    save_csv(out/"metrics.csv",rows)
    summary=[]
    for kind in traces:
        for family in ["all","step","tracking","disturbance"]:
            group=[r for r in rows if r["controller"]==kind and (family=="all" or r["family"]==family)]
            summary.append(dict(controller=kind,family=family,n=len(group),
                nIAE_rad=float(np.mean([r["nIAE_rad"] for r in group])),
                steady_MAE_rad=float(np.mean([r["steady_MAE_rad"] for r in group])),
                action_TV=float(np.mean([r["action_TV"] for r in group])),
                failures=sum(r["failure"] for r in group),oscillations=sum(r["oscillation"] for r in group),
                divergences=sum(r["divergence"] for r in group)))
    save_csv(out/"summary.csv",summary)
    failures=[r for r in rows if r["failure"]]
    save_json(out/"failures.json",failures)
    for family in ["step","tracking","disturbance"]:
        j=int(np.flatnonzero(w["family"]==family)[0])
        plot_world(out/"plots"/(family+".png"),j,traces,w,f"Development {family} | {w['ids'][j]}")
    worst=max((r for r in rows if r["controller"]=="bio"),key=lambda r:r["nIAE_rad"])
    j=w["ids"].index(worst["scenario_id"])
    plot_world(out/"plots"/"bio_worst.png",j,traces,w,f"Bio worst development nIAE | {w['ids'][j]}")
    if failures:
        failure=max(failures,key=lambda r:r["nIAE_rad"])
        j=w["ids"].index(failure["scenario_id"])
        plot_world(out/"plots"/"failure.png",j,traces,w,f"Actual flagged failure | {failure['controller']} | {w['ids'][j]}")
    if diagnostic_parameters:
        diagnostic_traces={kind:rollout(kind,p,w,c) for kind,p in diagnostic_parameters.items()}
        diagnostic_rows=[r for kind,tr in diagnostic_traces.items() for r in metrics(tr,w,c,kind)]
        save_json(out/"rejected_candidate_parameters.json",diagnostic_parameters)
        save_csv(out/"rejected_candidate_metrics.csv",diagnostic_rows)
        for kind,tr in diagnostic_traces.items():
            np.savez_compressed(out/"trajectories"/(kind+"_rejected.npz"),**tr)
        worst=max(diagnostic_rows,key=lambda r:r["nIAE_rad"])
        j=w["ids"].index(worst["scenario_id"])
        plot_world(out/"plots"/"rejected_candidate.png",j,diagnostic_traces,w,
            f"Rejected tuning candidates (not selected policies) | {w['ids'][j]}")
        save_json(out/"diagnostic_cost.json",dict(extra_rollouts=144,reason="retain actual rejected-candidate failure traces"))
    lines=["# Phase 1 实际开发结果", "", f"代码版本：{VERSION}。48 个开发场景，3 类任务，144 条闭环轨迹。仅开发集参数整定，最终测试尚未生成/打开。", "",
           "| 控制器 | 任务 | nIAE (rad) | 失败/总数 | 平均动作 TV |", "|---|---|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['controller']} | {r['family']} | {r['nIAE_rad']:.6f} | {r['failures']}/{r['n']} | {r['action_TV']:.3f} |")
    lines += ["", "所有数值为工程仿真的实际执行结果，不是动物观测。parameters.json 保存整定参数；本阶段未做神经网络梯度训练。",
              "原始轨迹含观测、真实状态、限幅前后命令、执行命令和快慢/左右活动；scenarios.json 含目标、扰动、噪声及隐藏动力学。",
              "失败定义和指标见 README；全部失败保留于 failures.json。开发成绩不证明泛化、机制优越或真实连接组价值。"]
    (out/"result.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(out,flush=True)


if __name__ == "__main__":
    main()
