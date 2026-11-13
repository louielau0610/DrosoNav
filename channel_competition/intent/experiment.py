"""Bounded mechanism training and comparisons: python -m ...intent.experiment.

Writes protocol before sampling, preserves every search attempt and checkpoint.
This is a mechanism development study, not independent navigation acceptance.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from .models import GRUMemory, RateMemory, OrdinaryMemory, select_checked, FEATURES
from .sequences import generate, save
from .author_mechanism import run as author_run


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def neural_rollout(model, data, gradients=False):
    f = torch.as_tensor(data["features"])
    distance = torch.as_tensor(data["distance"])
    state = model.initial(len(f))
    logits, records = [], {k: [] for k in ("H", "P", "release", "memory")}
    with torch.set_grad_enabled(gradients):
        for step in range(f.shape[1]):
            score, state, info = model.step(f[:, step], state, distance, data["dt"])
            logits.append(score)
            if not gradients:
                for key in records:
                    records[key].append(info[key].detach().numpy())
        output = torch.stack(logits, 1)
    return output, {k: np.stack(v, 1) for k, v in records.items() if v}


def ordinary_rollout(data, parameters, legacy=False):
    model = OrdinaryMemory(parameters, legacy)
    outputs, releases = [], []
    for frame in data["features"].transpose(1, 0, 2, 3):
        score, info = model.step(frame, data["dt"])
        outputs.append(score); releases.append(info["release"])
    return np.stack(outputs, 1), dict(release=np.stack(releases, 1))


def metrics(logits, data):
    logits = np.asarray(logits)
    memory = logits.argmax(-1)
    n, steps = memory.shape
    _, actions, reason = select_checked(logits.reshape(-1, logits.shape[-1]),
                                        data["checks"].reshape(-1, logits.shape[-1]))
    actions, reason = actions.reshape(n, steps), reason.reshape(n, steps)
    correct = np.take_along_axis(data["target"], memory[..., None], -1)[..., 0]
    episodes = []
    for i, meta in enumerate(data["metadata"]):
        kind = meta["kind"]
        stable = data["time"] >= 1.
        transient = kind in ("missing", "fluctuation", "planned_turn")
        wrong = stable & ~correct[i]
        delay, failed = None, None
        previous = np.flatnonzero(data['time'] < meta['onset_s'])[-1]
        already_valid_alternative = kind == 'blocked_pair' and memory[i, previous] == meta['new']
        if not transient and not already_valid_alternative:
            new = memory[i] == meta["new"]
            valid = np.flatnonzero((data["time"] >= meta["onset_s"]) & new &
                                  np.r_[new[1:], False] & np.r_[new[2:], False, False])
            failed = len(valid) == 0
            delay = float((data["time"][valid[0]] if len(valid) else steps*data["dt"])-meta["onset_s"])
        episodes.append(dict(**meta, unnecessary_revocation=bool(wrong.any()) if transient else None,
                             wrong_seconds=float(wrong.sum()*data["dt"]),
                             necessary_delay_s=delay, switch_censored=failed,
                             already_valid_alternative=bool(already_valid_alternative),
                             incorrect_fraction=float((~correct[i, stable]).mean()),
                             unknown_overrides=int((reason[i] == "unknown").sum()),
                             conflict_overrides=int((reason[i] == "conflict").sum()),
                             all_unavailable_s=float((actions[i] < 0).sum()*data["dt"])))
    nuisance = [r for r in episodes if r["unnecessary_revocation"] is not None]
    change = [r for r in episodes if r["necessary_delay_s"] is not None]
    paired_change = [r for r in episodes if r['kind'] in ('reversal', 'goal_change')]
    return dict(episode_count=n,
                unnecessary_revocation_rate=float(np.mean([r["unnecessary_revocation"] for r in nuisance])),
                necessary_delay_mean_s=float(np.mean([r["necessary_delay_s"] for r in change])),
                necessary_change_episodes=len(change),
                paired_change_delay_mean_s=float(np.mean([r['necessary_delay_s'] for r in paired_change])),
                paired_change_episodes=len(paired_change),
                switch_censored_count=sum(r["switch_censored"] for r in change),
                incorrect_fraction=float(np.mean([r["incorrect_fraction"] for r in episodes])),
                episodes=episodes), dict(memory=memory, action=actions, override=reason)


def selection_loss(score, data):
    # Selection surrogate only. Separate primary metrics are always reported.
    target = data["target"]
    choice = np.asarray(score).argmax(-1)
    correct = np.take_along_axis(target, choice[..., None], -1)[..., 0]
    return float((~correct[:, data["time"] >= .5]).mean())


def train_model(name, train, dev, folder, epochs, rates):
    trials, best_loss, best_state = [], float("inf"), None
    started = time.perf_counter()
    for attempt, rate in enumerate(rates):
        torch.manual_seed(2701+attempt)
        model = GRUMemory(geometry_context=name == 'gru_geometry') if name in ('gru', 'gru_geometry') else RateMemory(name)
        optimizer = torch.optim.Adam(model.parameters(), lr=rate)
        target = torch.as_tensor(train["target"])
        history = []
        for epoch in range(epochs):
            optimizer.zero_grad()
            score, _ = neural_rollout(model, train, gradients=True)
            logp = torch.log_softmax(score, -1)
            # Set-valued target: either legitimate passage can be correct.
            loss = -torch.logsumexp(logp.masked_fill(~target, -1e4), -1)[:, 5:].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            row = dict(epoch=epoch+1, train_loss=float(loss.detach()))
            if (epoch+1) % 8 == 0 or epoch+1 == epochs:
                prediction, _ = neural_rollout(model, dev)
                value = selection_loss(prediction.numpy(), dev)
                row["development_error"] = value
                torch.save(model.state_dict(), folder/f"{name}_trial{attempt}_epoch{epoch+1}.pt")
                if value < best_loss:
                    best_loss, best_state = value, copy.deepcopy(model.state_dict())
                    selected = dict(attempt=attempt, epoch=epoch+1, lr=rate)
            history.append(row)
        trials.append(dict(attempt=attempt, lr=rate, history=history))
        print(f"{name} trial {attempt} complete, development error {value:.4f}", flush=True)
    model.load_state_dict(best_state)
    torch.save(best_state, folder/f"{name}.pt")
    record = dict(trials=trials, selected=selected, development_error=best_loss,
                  training_wall_s=time.perf_counter()-started,
                  unique_sequences=len(train["features"]),
                  sequence_presentations=len(train["features"])*epochs*len(rates),
                  gradient_updates=epochs*len(rates), budget=model.budget())
    if isinstance(model, RateMemory):
        record["learned_physical_parameters"] = {k: float(v.detach()) for k, v in model.values().items()}
    write_json(folder/f"{name}_training.json", record)
    return model, record


def tune_ordinary(train, dev, folder, attempts=32, legacy=False):
    rng = np.random.default_rng(2701)
    trials, best, loss = [], None, float("inf")
    start = time.perf_counter()
    for attempt in range(attempts):
        p = dict(tau=float(rng.uniform(.12, .8)), margin=float(rng.uniform(.04, .6)),
                 fluctuation=float(rng.uniform(0., 1.)), trend=float(rng.uniform(0., .2)),
                 evidence=float(rng.uniform(.15, 1.5)), risk=float(rng.uniform(1., 3.)))
        if attempt == 0:
            p = OrdinaryMemory().p
        prediction, _ = ordinary_rollout(train, p, legacy)
        training_error = selection_loss(prediction, train)
        prediction, _ = ordinary_rollout(dev, p, legacy)
        error = selection_loss(prediction, dev)
        detail, _ = metrics(prediction, dev)
        trials.append(dict(parameters=p, training_error=training_error, development_error=error,
                           unnecessary_revocation_rate=detail["unnecessary_revocation_rate"],
                           necessary_delay_mean_s=detail["necessary_delay_mean_s"]))
        if error < loss:
            loss, best = error, p
    record = dict(trials=trials, selected=best, development_error=loss,
                  training_wall_s=time.perf_counter()-start, gradient_updates=0,
                  unique_sequences=len(train["features"]),
                  sequence_presentations=len(train["features"])*attempts,
                  budget=dict(tuned_parameters=6, dynamic_scalars=37, activity_scalars=0))
    write_json(folder/("legacy_training.json" if legacy else "ordinary_training.json"), record)
    return best, record


def latency(model, data, legacy=False):
    f = data["features"][:1]
    times = []
    if isinstance(model, dict):
        selector = OrdinaryMemory(model, legacy)
        for frame in f.transpose(1, 0, 2, 3):
            tick = time.perf_counter()
            selector.step(frame, data["dt"])
            times.append((time.perf_counter()-tick)*1000)
    else:
        state = model.initial(1)
        distance = torch.as_tensor(data["distance"][:1])
        with torch.no_grad():
            for frame in torch.as_tensor(f).transpose(0, 1):
                tick = time.perf_counter()
                _, state, _ = model.step(frame, state, distance, data["dt"])
                times.append((time.perf_counter()-tick)*1000)
    return dict(mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times, 95)),
                worst_ms=float(np.max(times)), samples_ms=times,
                scope="single episode memory update, CPU; excludes common planner and sensing")


def figures(folder, data, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    colors = {"legacy": "gray", "ordinary": "black", "gru": "tab:green", "single": "tab:orange", "split": "tab:blue"}
    for i, ax in enumerate(axes.flat):
        meta = data["metadata"][i]
        for name, color in colors.items():
            record = np.load(folder/f"{name}_probe.npz")
            choices = record["memory"][i]
            relative = np.where(choices == meta["old"], 0, np.where(choices == meta["new"], 1, 2))
            ax.plot(data["time"], relative, label=name, color=color, alpha=.8)
        ax.axvline(meta["onset_s"], color="red", ls=":")
        ax.set(title=meta["kind"], yticks=[0, 1, 2], yticklabels=["old", "alternative", "other"])
        ax.grid(alpha=.2)
    axes[0, 0].legend(ncol=3, fontsize=8)
    fig.supxlabel("time (s)"); fig.tight_layout(); fig.savefig(folder/"mechanism_choices.png", dpi=150); plt.close(fig)
    record = np.load(folder/"split_probe.npz")
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    i = 2
    for ax, field in zip(axes, ("H", "P", "release")):
        ax.imshow(record[field][i].T, origin="lower", aspect="auto", extent=[0, 8, 0, 12])
        ax.set_ylabel(field)
    axes[-1].set_xlabel("time (s), persistent contrary evidence")
    fig.tight_layout(); fig.savefig(folder/"split_dynamics.png", dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="channel_competition/results/intent_memory_01")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--models", nargs="+", default=["gru", "gru_geometry", "single", "split", "no_recurrence", "no_gate", "no_slow", "bound_gates"])
    args = parser.parse_args()
    folder = Path(args.output); folder.mkdir(parents=True, exist_ok=True)
    if (folder/'protocol.json').exists():
        parser.error('Existing experiment evidence: choose a new --output directory.')
    torch.set_num_threads(1)
    protocol = dict(purpose="mechanism development, not navigation acceptance",
                    train_seed=28110, development_seed=28111, probe_seed=28112,
                    counts=[96, 24, 48], seconds=8., dt_s=.1, neural_substep_max_s=.02,
                    units=12, features=FEATURES, epochs=args.epochs, learning_rates=[.01, .03],
                    ordinary_attempts=32, models=args.models,
                    selection="minimum development set-valued memory error; report revocation and delay separately",
                    information="offline annotations excluded from online feature tensors",
                    physical_rollouts=0, currency_cost=None, source_cost="author model inspected, no pretrained intent model",
                    limitations="synthetic feature process, no collision or arrival outcome; no real-time claim")
    write_json(folder/"protocol.json", protocol)
    author = author_run(folder)
    write_json(folder/"author_mechanism.json", author)
    train, dev, probe = [generate(seed, count) for seed, count in zip(
        [protocol["train_seed"], protocol["development_seed"], protocol["probe_seed"]], protocol["counts"])]
    for name, data in [("train", train), ("development", dev), ("probe", probe)]:
        save(folder/f"{name}_inputs.npz", data)
        write_json(folder/f"{name}_events.json", data["metadata"])
    results = {}
    for name in ["legacy", "ordinary"]+args.models:
        if name in ("legacy", "ordinary"):
            model, training = tune_ordinary(train, dev, folder, legacy=name == "legacy")
            output, internal = ordinary_rollout(probe, model, legacy=name == "legacy")
        else:
            model, training = train_model(name, train, dev, folder, args.epochs, protocol["learning_rates"])
            output, internal = neural_rollout(model, probe)
            output = output.numpy()
        report, discrete = metrics(output, probe)
        # Preserve both the activity readout and selected identity.
        if "memory" in internal:
            internal["memory_activity"] = internal.pop("memory")
        stored = dict(logits=output, **internal, **discrete)
        np.savez_compressed(folder/f"{name}_probe.npz", **stored)
        report.update(training=training, latency=latency(model, probe, name == "legacy"))
        results[name] = report
        write_json(folder/"results.json", results)
        print(name, {k: v for k, v in report.items() if k not in ("episodes", "training", "latency")}, flush=True)
    if all(name in results for name in ("gru", "single", "split")):
        figures(folder, probe, results)


if __name__ == "__main__":
    main()
