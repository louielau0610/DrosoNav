"""Phase 2: equal-budget neural training and strong classical baselines.

Training worlds (seed 5100) are disjoint from the Phase 1 development worlds
(seed 4100) used for validation.  No final test set is generated or opened.
"""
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
import torch

from . import VERSION
from .controllers import BOUNDS, INITIAL, NAMES, Controller
from .envs import Config, scenarios
from .evaluate import rollout, rollout_policy, objective_v2, metrics
from .torch_models import (build_model, parameter_count, TorchWorlds, rollout as torch_rollout,
                           phase2_loss, TorchAdapter, DEFAULT_BIO)

TRAIN_SEED = 5100
DEV_SEED = 4100
CLASSICAL = ["pid", "dual", "leadlag", "lqr"]
TRAINABLE = ["bio", "mlp", "gru"]
PHASE1 = Path(__file__).parent / "results" / "phase01_20261030_02" / "parameters.json"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def phase1_bio_init():
    if PHASE1.exists():
        data = json.loads(PHASE1.read_text(encoding="utf-8"))
        values = dict(zip(data["bio"]["names"], data["bio"]["values"]))
        return dict(tau_fast=values["tau_fast"], gap=values["tau_gap"],
                    gain_slow=values["gain_slow"], extra=values["gain_fast_extra"],
                    damping=values["damping"], competition=values["competition"])
    return dict(DEFAULT_BIO)


def evaluate_policy(name, policy, worlds, config, rows, traces, costs):
    started = time.perf_counter()
    trace = rollout_policy(policy, worlds, config)
    elapsed = time.perf_counter()-started
    traces[name] = trace
    rows.extend(metrics(trace, worlds, config, name))
    steps = len(worlds["ids"])*len(worlds["t"])
    costs.append(dict(controller=name, rollout_seconds=elapsed, world_steps=steps,
                      microseconds_per_world_step=1e6*elapsed/steps))
    return trace


def split_worlds(worlds, parts, config):
    """Deterministic world partitions; every trainable model sees the same order."""
    n = len(worlds["ids"])
    t_len = len(worlds["t"])
    result = []
    for indices in np.array_split(np.arange(n), parts):
        subset = {}
        for key, value in worlds.items():
            if isinstance(value, np.ndarray) and value.ndim >= 1 and key != "t":
                if value.shape[0] == t_len:
                    subset[key] = value[:, indices]
                elif value.shape[0] == n:
                    subset[key] = value[indices]
                else:
                    subset[key] = value
            elif key == "ids":
                subset[key] = [value[i] for i in indices]
            else:
                subset[key] = value
        result.append(TorchWorlds(subset, config))
    return result


def tune_classical(kind, worlds, config, seed, iterations, population):
    calls = []

    def loss(parameters):
        try:
            trace = rollout(kind, parameters, worlds, config)
            value = objective_v2(trace, worlds, config)
        except Exception:
            value = 1e9
        calls.append(dict(controller=kind, evaluation=len(calls)+1,
                          objective=float(value), parameters=json.dumps(list(parameters))))
        return value

    initial_loss = loss(INITIAL[kind])
    result = differential_evolution(loss, BOUNDS[kind], seed=seed, maxiter=iterations,
                                    popsize=population, polish=False, x0=INITIAL[kind],
                                    tol=0, atol=0, workers=1)
    best = result.x if result.fun <= initial_loss else np.asarray(INITIAL[kind], float)
    value = float(min(result.fun, initial_loss))
    fitted = dict(names=NAMES[kind], values=[float(x) for x in best], objective=value)
    return fitted, calls


def train_one(kind, model_seed, worlds_list, config, epochs, learning_rate, bio_init):
    model = build_model(kind, init=bio_init if kind == "bio" else None,
                        seed=model_seed, dt=config.dt)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs+1):
        epoch_started = time.perf_counter()
        losses, grad_norms = [], []
        for worlds in worlds_list:
            optimizer.zero_grad()
            record = torch_rollout(model, worlds, config)
            loss = phase2_loss(record, worlds, config)
            loss.backward()
            grad_norms.append(float(torch.sqrt(sum((p.grad**2).sum()
                                                   for p in model.parameters()
                                                   if p.grad is not None))))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        mean_loss, mean_grad = float(np.mean(losses)), float(np.mean(grad_norms))
        history.append(dict(kind=kind, model_seed=model_seed, epoch=epoch,
                            loss=mean_loss, grad_norm=mean_grad,
                            epoch_seconds=time.perf_counter()-epoch_started,
                            parameter_count=parameter_count(model)))
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  {kind} seed={model_seed} epoch {epoch}/{epochs} "
                  f"loss={mean_loss:.4f}", flush=True)
    return model, history, time.perf_counter()-started


def summarize(rows, names):
    result = []
    for name in names:
        for family in ["all", "step", "tracking", "disturbance"]:
            group = [r for r in rows if r["controller"] == name
                     and (family == "all" or r["family"] == family)]
            overshoots = [r["overshoot_rad"] for r in group if r["overshoot_rad"] is not None]
            settles = [r["settle_or_recovery_s"] for r in group
                       if r["settle_or_recovery_s"] is not None]
            result.append(dict(
                controller=name, family=family, n=len(group),
                nIAE_rad=float(np.mean([r["nIAE_rad"] for r in group])),
                nIAE_sd=float(np.std([r["nIAE_rad"] for r in group])),
                steady_MAE_rad=float(np.mean([r["steady_MAE_rad"] for r in group])),
                overshoot_rad=(float(np.mean(overshoots)) if overshoots else ""),
                settle_or_recovery_s=(float(np.mean(settles)) if settles else ""),
                action_TV=float(np.mean([r["action_TV"] for r in group])),
                action_RMS=float(np.mean([r["action_RMS"] for r in group])),
                saturation_fraction=float(np.mean([r["saturation_fraction"] for r in group])),
                failures=int(sum(r["failure"] for r in group)),
                oscillations=int(sum(r["oscillation"] for r in group)),
                divergences=int(sum(r["divergence"] for r in group))))
    return result


def bootstrap_interval(values, rng, samples=2000):
    if len(values) == 0:
        return None, None
    draws = rng.choice(np.asarray(values), size=(samples, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def paired_table(rows, names, references):
    by_controller = {}
    for row in rows:
        by_controller.setdefault(row["controller"], {})[row["scenario_id"]] = row["nIAE_rad"]
    output = []
    rng = np.random.default_rng(20261031)
    for reference in references:
        for name in names:
            if name == reference:
                continue
            keys = sorted(set(by_controller[name]) & set(by_controller[reference]))
            delta = np.array([by_controller[name][k]-by_controller[reference][k] for k in keys])
            low, high = bootstrap_interval(delta, rng)
            output.append(dict(reference=reference, controller=name, n_pairs=len(keys),
                               mean_delta_nIAE=float(np.mean(delta)),
                               sd_delta_nIAE=float(np.std(delta, ddof=1)) if len(delta) > 1 else "",
                               fraction_better=float(np.mean(delta < 0)),
                               ci95_low=low, ci95_high=high))
    return output


def plot_training(history, path):
    if not history:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = {}
    for row in history:
        groups.setdefault((row["kind"], int(row["model_seed"])), []).append(row)
    for (kind, seed), rows in groups.items():
        ax.plot([float(r["epoch"]) for r in rows], [float(r["loss"]) for r in rows],
                label=f"{kind} seed={seed}")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch (one full-batch BPTT update)")
    ax.set_ylabel("Training objective")
    ax.set_title("Phase 2 trainable controllers: identical budget")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_family_bars(summary, path):
    kinds = ["pid", "dual", "leadlag", "lqr", "bio_phase1", "bio", "mlp", "gru"]
    families = ["step", "tracking", "disturbance"]
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8/len(kinds)
    x = np.arange(len(families))
    for index, kind in enumerate(kinds):
        values = []
        for family in families:
            candidates = [r for r in summary if kind_of(r["controller"]) == kind
                          and r["family"] == family]
            values.append(float(np.mean([r["nIAE_rad"] for r in candidates])))
        ax.bar(x+index*width-width*len(kinds)/2, values, width, label=kind)
    ax.set_xticks(x)
    ax.set_xticklabels(families)
    ax.set_ylabel("Development nIAE (rad)")
    ax.set_title("Paired development worlds: error by task family")
    ax.grid(alpha=.25, axis="y")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def kind_of(name):
    for prefix in ("bio_phase1", "bio", "mlp", "gru", "leadlag", "lqr", "dual", "pid"):
        if name == prefix or name.startswith(prefix+"_s"):
            return prefix
    return name


def plot_world(path, j, traces, worlds, title):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    t = worlds["t"]
    target = np.unwrap(worlds["target"][:, j])-worlds["initial"][j]
    axes[0, 0].plot(t, np.rad2deg(target), "k--", label="target")
    for name, trace in traces.items():
        axes[0, 0].plot(t, np.rad2deg(np.unwrap(trace["theta"][:, j])-worlds["initial"][j]),
                        label=name)
        axes[0, 1].plot(t, np.rad2deg(trace["error"][:, j]), label=name)
        axes[1, 0].plot(t, trace["command"][:, j], label=name+" command")
        axes[1, 0].plot(t, trace["executed"][:, j], alpha=.5, linestyle=":")
        axes[1, 1].plot(t, trace["omega"][:, j], label=name)
        axes[2, 0].plot(trace["x"][:, j], trace["y"][:, j], label=name)
    focus = next((v for k, v in traces.items() if k.startswith("bio")), next(iter(traces.values())))
    for key in ["fast", "slow", "right", "left"]:
        axes[2, 1].plot(t, focus[key][:, j], label=key)
    for ax, ylabel in zip(axes.flat, ["Heading change (deg)", "Error (deg)",
                                      "Command / executed", "Yaw rate (rad/s)",
                                      "y (m)", "Bio / hidden activity"]):
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=.25)
    axes[2, 0].set_xlabel("x (m)")
    axes[2, 0].axis("equal")
    axes[0, 0].legend(fontsize=7)
    axes[2, 1].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[20261031, 20261032, 20261033])
    parser.add_argument("--iterations", type=int, default=18)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--smoke", action="store_true",
                        help="short engineering check only; never use its numbers as results")
    parser.add_argument("--replay", type=Path,
                        help="re-evaluate frozen classical parameters and weights from an existing run")
    parser.add_argument("--classical", type=Path,
                        help="load frozen classical parameters from an earlier run; skip tuning")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = min(args.epochs, 8)
        args.model_seeds = args.model_seeds[:1]
        args.iterations = min(args.iterations, 3)
        args.population = min(args.population, 4)

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out/"plots").mkdir()
    (out/"trajectories").mkdir()
    (out/"trained").mkdir()
    source = Path(__file__).parent
    snapshot = out/"source"
    snapshot.mkdir()
    for file in source.glob("*.py"):
        shutil.copy2(file, snapshot/file.name)

    c = Config()
    w_train = scenarios(seed=TRAIN_SEED, per_family=16, config=c)
    w_dev = scenarios(seed=DEV_SEED, per_family=16, config=c)
    save_json(out/"scenarios_train.json", {k: v.tolist() if isinstance(v, np.ndarray) else v
                                            for k, v in w_train.items()})
    save_json(out/"scenarios_dev.json", {k: v.tolist() if isinstance(v, np.ndarray) else v
                                          for k, v in w_dev.items()})

    protocol = dict(
        version=VERSION, phase="Phase 2 development only", smoke=bool(args.smoke),
        train_seed=TRAIN_SEED, dev_seed=DEV_SEED, final_test_opened=False,
        train_worlds=len(w_train["ids"]), dev_worlds=len(w_dev["ids"]),
        bio_initialization="functional structural prior DEFAULT_BIO; not Phase 1 development-fitted values",
        config=w_dev["config"], trainable=TRAINABLE, classical=CLASSICAL,
        model_seeds=args.model_seeds, epochs=args.epochs, learning_rate=args.lr,
        training_batch_worlds=len(w_train["ids"])//4,
        optimizer_updates_per_epoch=4,
        optimizer="Adam; 4 fixed world minibatches per epoch; gradient clip 5",
        loss="mean|e| + .01 mean(u^2) + .001 mean((du/dt)^2) + .1 mean(step overshoot)",
        classical_budget=dict(iterations=args.iterations, population=args.population,
                              seed=args.seed),
        classical_source=str(args.classical) if args.classical else None,
        replay_of=str(args.replay) if args.replay else None,
        date=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        software=dict(python=platform.python_version(), numpy=np.__version__,
                      scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                      torch=torch.__version__))
    save_json(out/"protocol.json", protocol)

    names = []
    traces = {}
    rows = []
    evaluation_cost = []
    tuning_history = []
    tuning_cost = []
    history = []
    model_index = {}

    if args.replay:
        source_run = args.replay
        source_protocol = json.loads((source_run/"protocol.json").read_text(encoding="utf-8"))
        args.epochs = source_protocol.get("epochs", args.epochs)
        args.model_seeds = source_protocol.get("model_seeds", args.model_seeds)
        classical = json.loads((source_run/"classical_parameters.json").read_text(encoding="utf-8"))
        model_index = json.loads((source_run/"model_index.json").read_text(encoding="utf-8"))
        save_json(out/"classical_parameters.json", classical)
        save_json(out/"model_index.json", model_index)
        for kind, entries in model_index.items():
            for entry in entries:
                shutil.copy2(source_run/"trained"/entry["weight"],
                             out/"trained"/entry["weight"])
        for name in ["classical_tuning_history.csv", "classical_tuning_cost.json",
                     "training_history.csv"]:
            if (source_run/name).exists():
                shutil.copy2(source_run/name, out/name)
        for kind in CLASSICAL:
            names.append(kind)
            policy = Controller(kind, classical[kind]["values"], len(w_dev["ids"]), c)
            evaluate_policy(kind, policy, w_dev, c, rows, traces, evaluation_cost)
        if (source_run/"training_history.csv").exists():
            with (source_run/"training_history.csv").open(encoding="utf-8") as f:
                history = list(csv.DictReader(f))
    else:
        classical = {}
        if args.classical:
            classical = json.loads(args.classical.read_text(encoding="utf-8"))
            for kind in CLASSICAL:
                if kind not in classical:
                    raise ValueError(f"missing {kind} in {args.classical}")
            save_json(out/"classical_parameters.json", classical)
            for name in ["classical_tuning_history.csv", "classical_tuning_cost.json"]:
                if (args.classical.parent/name).exists():
                    shutil.copy2(args.classical.parent/name, out/name)
        else:
            for kind in CLASSICAL:
                started = time.perf_counter()
                fitted, calls = tune_classical(kind, w_train, c, args.seed,
                                               args.iterations, args.population)
                elapsed = time.perf_counter()-started
                classical[kind] = fitted
                tuning_history.extend(calls)
                tuning_cost.append(dict(controller=kind, objective_evaluations=len(calls),
                                        simulation_steps=len(calls)*len(w_train["ids"])*len(w_train["t"]),
                                        wall_seconds=elapsed))
                save_json(out/"classical_parameters.json", classical)
                save_csv(out/"classical_tuning_history.csv", tuning_history)
                save_json(out/"classical_tuning_cost.json", tuning_cost)
            save_json(out/"classical_parameters.json", classical)

        bio_init = dict(DEFAULT_BIO)
        worlds_t = split_worlds(w_train, 4, c)
        for kind in TRAINABLE:
            model_index[kind] = []
            for model_seed in args.model_seeds:
                print(f"training {kind} seed={model_seed} ...", flush=True)
                model, current, wall = train_one(kind, model_seed, worlds_t, c,
                                                 args.epochs, args.lr, bio_init)
                history.extend(current)
                weight = out/"trained"/f"{kind}_s{model_seed}.pt"
                torch.save(model.state_dict(), weight)
                entry = dict(seed=model_seed, weight=weight.name, kind=kind,
                             hidden=getattr(model, "hidden_size", None),
                             parameter_count=parameter_count(model),
                             final_loss=current[-1]["loss"], wall_seconds=wall,
                             epochs=args.epochs)
                if kind == "bio":
                    entry["parameters"] = model.parameters_for_report()
                model_index[kind].append(entry)
                save_json(out/"model_index.json", model_index)
                save_csv(out/"training_history.csv", history)
                print(f"  final loss={current[-1]['loss']:.6f}, wall={wall:.1f}s", flush=True)

    # Phase 1 Bio is a reference only: it was tuned on the Phase 1 development set.
    if PHASE1.exists():
        p1 = json.loads(PHASE1.read_text(encoding="utf-8"))
        names.append("bio_phase1")
        policy = Controller("bio", p1["bio"]["values"], len(w_dev["ids"]), c)
        evaluate_policy("bio_phase1", policy, w_dev, c, rows, traces, evaluation_cost)

    for kind in CLASSICAL:
        if kind in traces:
            continue
        names.append(kind)
        policy = Controller(kind, classical[kind]["values"], len(w_dev["ids"]), c)
        evaluate_policy(kind, policy, w_dev, c, rows, traces, evaluation_cost)

    for kind in TRAINABLE:
        entries = model_index.get(kind, [])
        for entry in entries:
            name = f"{kind}_s{entry['seed']}"
            names.append(name)
            model = build_model(kind, init=phase1_bio_init() if kind == "bio" else None,
                                hidden=entry.get("hidden") or 16, seed=None, dt=c.dt)
            weight = (args.replay/"trained"/entry["weight"]) if args.replay else out/"trained"/entry["weight"]
            model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
            adapter = TorchAdapter(model, len(w_dev["ids"]))
            evaluate_policy(name, adapter, w_dev, c, rows, traces, evaluation_cost)

    for name in names:
        if name not in traces:
            continue
        np.savez_compressed(out/"trajectories"/(name+".npz"), **traces[name])

    save_json(out/"evaluation_cost.json", evaluation_cost)
    save_csv(out/"metrics.csv", rows)
    summary = summarize(rows, names)
    save_csv(out/"summary.csv", summary)

    references = ["pid"]
    classical_overall = {r["controller"]: r["nIAE_rad"] for r in summary
                         if r["family"] == "all" and r["controller"] in CLASSICAL}
    best_classical = min(classical_overall, key=classical_overall.get)
    references = sorted(set(references+[best_classical]))
    paired = paired_table(rows, names, references)
    save_csv(out/"paired_differences.csv", paired)
    save_json(out/"failures.json", [r for r in rows if r["failure"]])

    # Aggregate per controller kind (neural kinds: mean/sd across model seeds).
    aggregate = []
    for kind in ["pid", "dual", "leadlag", "lqr", "bio_phase1", "bio", "mlp", "gru"]:
        instances = [r for r in summary if r["family"] == "all"
                     and kind_of(r["controller"]) == kind]
        if not instances:
            continue
        aggregate.append(dict(controller=kind, instances=len(instances),
                              parameters=(model_index[kind][0]["parameter_count"]
                                          if model_index.get(kind)
                                          else len(NAMES.get("bio" if kind == "bio_phase1"
                                                             else kind, []))),
                              nIAE_rad=float(np.mean([r["nIAE_rad"] for r in instances])),
                              nIAE_seed_sd=(float(np.std([r["nIAE_rad"] for r in instances], ddof=1))
                                            if len(instances) > 1 else ""),
                              action_TV=float(np.mean([r["action_TV"] for r in instances])),
                              failures=int(sum(r["failures"] for r in instances))))
    save_csv(out/"summary_by_kind.csv", aggregate)

    plot_training(history, out/"plots"/"training_loss.png")
    plot_family_bars(summary, out/"plots"/"family_nIAE.png")
    first_seed = {kind: model_index[kind][0]["seed"] for kind in TRAINABLE
                  if model_index.get(kind)}
    for family in ["step", "tracking", "disturbance"]:
        j = int(np.flatnonzero(w_dev["family"] == family)[0])
        selected = {name: traces[name] for name in
                    ["pid", best_classical, "bio_phase1"]
                    + [f"{kind}_s{first_seed[kind]}" for kind in TRAINABLE if kind in first_seed]
                    if name in traces}
        plot_world(out/"plots"/f"{family}.png", j, selected, w_dev,
                   f"Development {family} | {w_dev['ids'][j]} | Phase 2")

    lines = ["# Phase 2 实际开发结果", "",
             f"代码版本：{VERSION}。训练世界 seed={TRAIN_SEED}；开发验证世界 seed={DEV_SEED}；最终测试集未生成、未打开。",
             f"可训练模型（Bio/MLP/GRU）使用相同观测、相同目标、相同 Adam/BPTT 预算：{args.epochs} epoch × "
             f"{len(w_train['ids'])} worlds × {len(w_train['t'])} steps，模型种子 {args.model_seeds}。",
             "经典基线（PID/dual/lead-lag/LQR）只在训练世界整定，开发验证世界用于报告。Phase 1 Bio 参数曾在该开发集整定，仅作参考。", "",
             "| 控制器 | 实例数 | 参数量 | 开发 nIAE (rad) | 种子间 SD | 动作 TV | 失败数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        sd = row["nIAE_seed_sd"]
        sd_text = f"{sd:.6f}" if sd != "" else "—"
        lines.append(f"| {row['controller']} | {row['instances']} | {row['parameters']} | "
                     f"{row['nIAE_rad']:.6f} | "
                     f"{sd_text} | {row['action_TV']:.3f} | {row['failures']} |")
    lines += ["", "## 分任务族（各实例，不跨种子合并）", "",
              "| 控制器 | 任务 | nIAE (rad) | 超调 (rad) | 稳定/恢复 (s) | 失败/总数 |",
              "|---|---|---:|---:|---:|---:|"]
    for row in summary:
        if row["family"] == "all":
            continue
        overshoot = f"{row['overshoot_rad']:.4f}" if row["overshoot_rad"] != "" else "—"
        settle = f"{row['settle_or_recovery_s']:.3f}" if row["settle_or_recovery_s"] != "" else "—"
        lines.append(f"| {row['controller']} | {row['family']} | {row['nIAE_rad']:.6f} | "
                     f"{overshoot} | {settle} | {row['failures']}/{row['n']} |")
    lines += ["", "## 配对差异（开发世界，负值表示该控制器误差更低）", "",
              "| 参照 | 控制器 | 配对世界 | 平均 ΔnIAE | 95% bootstrap 区间 | 改善比例 |",
              "|---|---|---:|---:|---|---:|"]
    for row in paired:
        lines.append(f"| {row['reference']} | {row['controller']} | {row['n_pairs']} | "
                     f"{row['mean_delta_nIAE']:+.6f} | "
                     f"[{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}] | "
                     f"{row['fraction_better']:.2f} |")
    lines += ["", "## 声明与边界", "",
              "- 所有数值是工程闭环仿真的实际执行结果，不是动物观测，也不是 MaleCNS 连接组权重。",
              "- 已训练网络的权重、每个种子的训练曲线、随机种子、场景数组与完整轨迹均保存在本目录。",
              "- 开发集成绩不能证明泛化；Phase 3 才会在全新场景与动力学区间上做一次性确认。",
              "- LQR 使用标称模型 J=0.24, b=1.0, k=1.0，不读取真实隐藏参数或延迟；它是模型式参照，不是同等信息对照。",
              "- 本阶段未做去快/去慢/去竞争消融，也未做 MaleCNS 拓扑重连；不得从本表宣称机制优越或连接组价值。",
              "- Bio 的可训练版本仍受结构约束（快增益≥慢增益、快时间常数<慢时间常数），但无权声称等同于真实 DNa01/DNa02。"]
    if args.smoke:
        lines.insert(2, "**这是 smoke 工程短跑，不是正式结果；不得引用其数值作科学结论。**")
    (out/"result.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
