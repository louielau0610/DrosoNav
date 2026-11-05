"""E1 matched training, teacher/objective causal isolation and independent confirmation."""
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .control import Go2Plant, ReferencePolicy
from .e0_world import NumpyPolicy
from .e0_models import OrdinaryGRU, reset_model, tensor_data, sample_windows, weights_numpy
from .e1_world import (
    ResponsiveReferencePolicy,
    e1_worlds,
    e1_confirmation_worlds,
    e1_rollout,
)
from ..policy import InterfacePolicy

PLANT = None

# (kind, supervision_mode, teacher_kind, es_objective)
E1_METHODS = {
    "functional_e0_control": ("functional_memory", "self", "e0_original", "task_cost"),
    "functional_teacher_only": ("functional_memory", "self", "responsive", "task_cost"),
    "functional_repaired": ("functional_memory", "self", "responsive", "response_cost"),
    "generic_repaired": ("generic_memory", "self", "responsive", "response_cost"),
    "functional_ff": ("functional_state", "self", "responsive", "response_cost"),
    "generic_gru": ("gru", "self", "responsive", "response_cost"),
}

SUPERVISED_GROUPS = {
    "e0_original": ["functional_e0_control"],
    "responsive": ["functional_repaired", "generic_repaired", "functional_ff", "generic_gru"],
}

DATA_KEYS = (
    "global_obs",
    "local_obs",
    "teacher",
    "teacher_history",
    "behavior_history",
    "raw_activity",
    "applied_activity",
    "filtered_before",
    "filtered_after",
    "cosine_pair",
    "ramp",
    "valid",
    "body",
    "joints",
    "joint_velocity",
    "torque",
    "qref",
    "contact",
    "normal_force",
    "positive_work",
)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def cached_plant():
    global PLANT
    if PLANT is None:
        PLANT = Go2Plant()
    return PLANT


def model_for(method, seeds, device="cpu"):
    kind = E1_METHODS[method][0]
    model = OrdinaryGRU(seeds) if kind == "gru" else InterfacePolicy(kind, seeds, 4)
    model.to(device)
    model.side = model.side.to(device)
    if hasattr(model, "role"):
        model.role = model.role.to(device)
    return model


def portable_weights(model, index):
    return {name: value.detach().cpu() for name, value in model.single_weights(index).items()}


def flatten(weights):
    names = list(weights)
    shapes = {k: weights[k].shape for k in names}
    return np.concatenate([weights[k].ravel() for k in names]).astype(np.float64), names, shapes


def unflatten(vector, names, shapes):
    weights = {}
    start = 0
    for name in names:
        size = int(np.prod(shapes[name]))
        weights[name] = vector[start : start + size].reshape(shapes[name]).astype(np.float32)
        start += size
    return weights


def run_e1_collection(args):
    out, corpus_tag, label, case, method, seed, weights, teacher_kind = args
    teacher = ReferencePolicy() if teacher_kind == "e0_original" else ResponsiveReferencePolicy()
    if method == "reference":
        actor = teacher
    else:
        actor = NumpyPolicy(E1_METHODS[method][0], weights)
    metric, trace = e1_rollout(actor, case, plant=cached_plant(), collect=True, teacher_policy=teacher)
    data_dir = Path(out) / f"data_{corpus_tag}"
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f'{label}_{method}_{seed}_{case["id"]}.npz'
    np.savez_compressed(
        path,
        **{k: trace[k].astype(np.float32) for k in DATA_KEYS},
        time=trace["time"],
        sample_time=trace["sample_time"],
        body_before=trace["body_before"],
        error=trace["error"],
        speed_error=trace["speed_error"],
        resolved_events=np.asarray(json.dumps(trace["resolved_events"])),
    )
    return dict(
        path=path.name,
        corpus=corpus_tag,
        case_id=case["id"],
        method=method,
        seed=seed,
        stage=label,
        **metric,
    )


def collect_reference_corpora(out, workers):
    out = Path(out)
    cases = json.loads((out / "train_worlds.json").read_text(encoding="utf-8"))
    tasks = []
    for corpus_tag in ("e0_original", "responsive"):
        for case in cases:
            tasks.append((str(out), corpus_tag, "reference", case, "reference", 0, None, corpus_tag))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_e1_collection, tasks))
    save(out / "reference_collection.json", rows)
    return rows


def load_corpus(out, corpus_tag):
    arrays = {k: [] for k in DATA_KEYS}
    files = []
    for path in sorted((Path(out) / f"data_{corpus_tag}").glob("*.npz")):
        with np.load(path) as z:
            for k in DATA_KEYS:
                arrays[k].append(z[k])
        files.append(path.name)
    raw = {k: np.stack(v) for k, v in arrays.items()}
    return raw, raw["valid"].sum(1).astype(int), files


def seed_corpora(files, seeds):
    """Share adaptive student trajectories only within the same seed."""
    return {
        seed: np.asarray(
            [
                i
                for i, name in enumerate(files)
                if name.startswith("reference_") or int(re.search(r"_(\d+)_e1_", name).group(1)) == seed
            ]
        )
        for seed in seeds
    }


def sequence_loss(model, data, lengths, step, batch=32, burn=20, learn=30, eligible=None):
    device = data["global_obs"].device
    episodes, starts = sample_windows(lengths, model.seeds, step, batch, burn + learn, eligible)
    e = torch.as_tensor(episodes, device=device)
    times = torch.as_tensor(starts, device=device)
    reset_model(model, batch, device)
    filtered = data["filtered_before"][e, times].clone()
    teacher_filter = filtered.clone()
    neutral = torch.tensor([1.0, 0.0], device=device)
    rate = 1.0 - np.exp(-0.01 / 0.08)
    total = torch.zeros(model.nseeds, device=device)
    denom = torch.zeros_like(total)
    previous = model.state
    for i in range(burn + learn):
        ti = (times + i).clamp(max=data["global_obs"].shape[1] - 1)
        g = data["global_obs"][e, ti]
        local = data["local_obs"][e, ti]
        target = data["teacher"][e, ti]
        ramp = data["ramp"][e, ti][..., None, None]
        model((g.reshape(-1, 7), local.reshape(-1, 4, 5)))
        raw = model.state
        applied = (1.0 - ramp) * neutral + ramp * raw
        target_applied = (1.0 - ramp) * neutral + ramp * target
        pair = data["cosine_pair"][e, ti]
        step_loss = torch.zeros(model.nseeds, batch, device=device)
        for half in range(2):
            filtered = filtered + rate * (applied - filtered)
            teacher_filter = teacher_filter + rate * (target_applied - teacher_filter)
            short, extend = filtered.unbind(-1)
            sref, pref = teacher_filter.unbind(-1)
            cosine = pair[..., half, :]
            command = -0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * cosine
            desired = -0.03 * sref + (0.03 - 0.03 * sref + 0.04 * pref) * cosine
            step_loss += 0.5 * ((command - desired) / 0.06).square().mean(-1)
        step_loss += 0.002 * (raw - previous).square().mean((-1, -2))
        if i >= burn:
            valid = data["valid"][e, ti]
            total += (step_loss * valid).sum(1)
            denom += valid.sum(1)
        if i == burn - 1:
            model.state = model.state.detach()
            if model.kind == "gru":
                model.hidden = model.hidden.detach()
            filtered = filtered.detach()
            teacher_filter = teacher_filter.detach()
        previous = model.state
    return total / denom.clamp_min(1.0)


def supervised_e1(out, seeds, updates, workers, device="cuda"):
    out = Path(out)
    torch.set_num_threads(1)
    start = time.perf_counter()
    stages = [updates // 2, updates]
    timings = []
    collections = []

    for corpus_tag, methods in SUPERVISOR_GROUPS_ITEMS():
        models = {m: model_for(m, seeds, device) for m in methods}
        optimizers = {m: torch.optim.Adam(models[m].parameters(), lr=0.003) for m in methods}
        histories = {m: [] for m in methods}
        previous = 0
        for stage in stages:
            raw, lengths, files = load_corpus(out, corpus_tag)
            eligible = seed_corpora(files, seeds)
            data = tensor_data(raw, device)
            for method in methods:
                model = models[method]
                opt = optimizers[method]
                tick = time.perf_counter()
                for step in range(previous + 1, stage + 1):
                    loss = sequence_loss(model, data, lengths, step, eligible=eligible)
                    opt.zero_grad(set_to_none=True)
                    loss.sum().backward()
                    model.clip_gradients()
                    opt.step()
                    if step == previous + 1 or step % 100 == 0 or step == stage:
                        vals = loss.detach().cpu().tolist()
                        for s, val in zip(seeds, vals):
                            histories[method].append(
                                dict(update=step, seed=s, training_loss=val, corpus_episodes=len(files))
                            )
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed_stage = time.perf_counter() - tick
                timings.append(dict(method=method, corpus=corpus_tag, stage=stage, updates=stage - previous, seconds=elapsed_stage))
                for index, seed in enumerate(seeds):
                    dest = out / "models" / method / str(seed)
                    dest.mkdir(parents=True, exist_ok=True)
                    payload = dict(
                        weights=portable_weights(model, index),
                        optimizer=opt.state_dict(),
                        optimizer_seed_axis=seeds,
                        selected_seed=seed,
                        updates=stage,
                        method=method,
                        elapsed_seconds=time.perf_counter() - start,
                    )
                    torch.save(payload, dest / f"supervised_{stage}.pt")
                    if method == "functional_repaired":
                        # functional_teacher_only shares the exact supervised initialization of functional_repaired
                        dest_to = out / "models" / "functional_teacher_only" / str(seed)
                        dest_to.mkdir(parents=True, exist_ok=True)
                        payload_to = dict(payload, method="functional_teacher_only")
                        torch.save(payload_to, dest_to / f"supervised_{stage}.pt")
                pd.DataFrame(histories[method]).to_csv(out / "models" / method / "supervised_history.csv", index=False)
                if method == "functional_repaired":
                    pd.DataFrame(histories[method]).to_csv(
                        out / "models" / "functional_teacher_only" / "supervised_history.csv", index=False
                    )
                print(
                    f"E1 supervised {method} ({corpus_tag}) {stage}/{updates}: loss={np.mean(vals):.6f}, {elapsed_stage:.1f}s",
                    flush=True,
                )
            del data
            if device == "cuda":
                torch.cuda.empty_cache()
            if stage != updates:
                cases = json.loads((out / "train_worlds.json").read_text(encoding="utf-8"))
                chosen = [cases[(stage // (updates // 2) + j * 5) % len(cases)] for j in range(2)]
                tasks = []
                for method in methods:
                    for index, seed in enumerate(seeds):
                        w_np = weights_numpy(models[method].single_weights(index))
                        for case in chosen:
                            tasks.append((str(out), corpus_tag, f"dagger{stage}", case, method, seed, w_np, corpus_tag))
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    rows = list(pool.map(run_e1_collection, tasks))
                collections.extend(rows)
                save(out / "dagger_collection.json", collections)
            previous = stage

    save(out / "supervised_timings.json", timings)
    save(
        out / "supervised_complete.json",
        dict(
            methods=list(E1_METHODS),
            seeds=seeds,
            updates_per_fit=updates,
            device=device,
            elapsed_wall_seconds=time.perf_counter() - start,
            dagger_episodes=len(collections),
            independent_seed_data=True,
        ),
    )


def SUPERVISOR_GROUPS_ITEMS():
    return SUPERVISOR_GROUPS.items()


SUPERVISOR_GROUPS = SUPERVISED_GROUPS


def _score_cases(kind, weights, cases, objective_field):
    rows = []
    for case in cases:
        actor = NumpyPolicy(kind, weights)
        metric, _ = e1_rollout(actor, case, plant=cached_plant(), collect=False)
        rows.append(dict(case_id=case["id"], **metric))
    return float(np.mean([r[objective_field] for r in rows])), rows


def closed_loop_e1_fit(args):
    out, method, seed, rounds, supervised_updates, directions, weights = args
    out = Path(out)
    start = time.perf_counter()
    dest = out / "models" / method / str(seed)
    kind, _, _, objective_field = E1_METHODS[method]
    vector, names, shapes = flatten(weights)
    m = np.zeros_like(vector)
    v = np.zeros_like(vector)
    train = json.loads((out / "train_worlds.json").read_text(encoding="utf-8"))
    dev = json.loads((out / "dev_worlds.json").read_text(encoding="utf-8"))

    best, dev_rows = _score_cases(kind, weights, dev, objective_field)
    best_vector = vector.copy()
    best_step = 0
    all_rows = [dict(stage="development", round=0, **r) for r in dev_rows]
    history = [
        dict(
            round=0,
            objective=objective_field,
            dev_score=best,
            best_dev=best,
            dev_yaw15=float(np.nanmean([r["directed_yaw_15"] for r in dev_rows])),
            dev_delay=float(np.nanmean([r["response_delay"] for r in dev_rows])),
            elapsed=time.perf_counter() - start,
        )
    ]
    best_optimizer = dict(m=m.copy(), v=v.copy(), step=0)
    checkpoint_interval = max(1, rounds // 2)

    def checkpoint(step):
        payload = dict(
            weights={k: np.asarray(x) for k, x in unflatten(best_vector, names, shapes).items()},
            last_weights={k: np.asarray(x) for k, x in unflatten(vector, names, shapes).items()},
            optimizer={k: np.asarray(x) if isinstance(x, np.ndarray) else x for k, x in best_optimizer.items()},
            last_optimizer=dict(m=np.asarray(m), v=np.asarray(v), step=step),
            method=method,
            seed=seed,
            objective=objective_field,
            budget_rounds=step,
            selected_round=best_step,
            best_dev_score=best,
            elapsed_seconds=time.perf_counter() - start,
        )
        arrays = {("w_" + k): x for k, x in payload["weights"].items()}
        arrays.update({("last_" + k): x for k, x in payload["last_weights"].items()})
        arrays.update(
            opt_m=payload["optimizer"]["m"],
            opt_v=payload["optimizer"]["v"],
            last_m=m,
            last_v=v,
            meta=np.asarray(
                json.dumps({k: x for k, x in payload.items() if k not in ("weights", "last_weights", "optimizer", "last_optimizer")})
            ),
        )
        np.savez_compressed(dest / f"closed_{step}.npz", **arrays)

    checkpoint(0)
    for step in range(1, rounds + 1):
        case_rng = np.random.default_rng(seed * 100000 + step)
        batch = [train[i] for i in case_rng.choice(len(train), 2, replace=False)]
        rng = np.random.default_rng(seed * 200000 + step)
        noise = rng.normal(size=(directions, len(vector)))
        fraction = step / rounds
        sigma = 0.02 * (1.0 - fraction / 2.0)
        costs = []
        for direction in range(directions):
            pair = []
            for sign in (1, -1):
                candidate = unflatten(vector + sign * sigma * noise[direction], names, shapes)
                score, rows = _score_cases(kind, candidate, batch, objective_field)
                pair.append(score)
                all_rows.extend(dict(stage="candidate", round=step, direction=direction, sign=sign, **r) for r in rows)
            costs.append(pair)
        costs = np.asarray(costs)
        gradient = np.mean((costs[:, 0] - costs[:, 1])[:, None] * noise, 0) / (2.0 * sigma)
        gradient *= min(1.0, 2.0 / (np.linalg.norm(gradient) + 1e-8))
        m = 0.9 * m + 0.1 * gradient
        v = 0.999 * v + 0.001 * (gradient**2)
        lr = 0.008 * (1.0 - 0.75 * fraction)
        vector -= lr * (m / (1.0 - 0.9**step)) / (np.sqrt(v / (1.0 - 0.999**step)) + 1e-8)

        if step % checkpoint_interval == 0 or step == rounds:
            score, rows = _score_cases(kind, unflatten(vector, names, shapes), dev, objective_field)
            all_rows.extend(dict(stage="development", round=step, **r) for r in rows)
            if score < best:
                best = score
                best_vector = vector.copy()
                best_step = step
                best_optimizer = dict(m=m.copy(), v=v.copy(), step=step)
            checkpoint(step)
            best_weights = unflatten(best_vector, names, shapes)
            _, best_rows = _score_cases(kind, best_weights, dev, objective_field) if best_step != step else (score, rows)
            history.append(
                dict(
                    round=step,
                    objective=objective_field,
                    dev_score=score,
                    best_dev=best,
                    dev_yaw15=float(np.nanmean([r["directed_yaw_15"] for r in best_rows])),
                    dev_delay=float(np.nanmean([r["response_delay"] for r in best_rows])),
                    elapsed=time.perf_counter() - start,
                )
            )
            pd.DataFrame(history).to_csv(dest / "closed_history.csv", index=False)
            pd.DataFrame(all_rows).to_csv(dest / "physical_training.csv", index=False)
            print(
                f"E1 physics {method}/{seed} {step}/{rounds} ({objective_field}): dev={score:.3f}, best={best:.3f}, yaw15={history[-1]['dev_yaw15']:.3f}",
                flush=True,
            )

    save(
        dest / "complete.json",
        dict(
            method=method,
            seed=seed,
            objective=objective_field,
            rounds=rounds,
            supervised_updates=supervised_updates,
            parameter_count=len(vector),
            candidate_episodes=sum(r["stage"] == "candidate" for r in all_rows),
            development_episodes=sum(r["stage"] == "development" for r in all_rows),
            physical_steps=sum(r["physical_steps"] for r in all_rows),
            episode_wall_seconds=sum(r["wall_seconds"] for r in all_rows),
            elapsed_wall_seconds=time.perf_counter() - start,
            selected_round=best_step,
            best_dev_score=best,
        ),
    )
    return dict(method=method, seed=seed, best_dev=best)


def search_e1(out, methods, seeds, rounds, updates, workers, directions=4):
    out = Path(out)
    start = time.perf_counter()
    tasks = []
    for method in methods:
        for seed in seeds:
            payload = torch.load(
                out / "models" / method / str(seed) / f"supervised_{updates}.pt",
                map_location="cpu",
                weights_only=True,
            )
            tasks.append((str(out), method, seed, rounds, updates, directions, weights_numpy(payload["weights"])))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(closed_loop_e1_fit, tasks))

    for method in methods:
        for seed in seeds:
            for path in (out / "models" / method / str(seed)).glob("closed_*.npz"):
                with np.load(path) as z:
                    payload = json.loads(str(z["meta"]))
                    payload.update(
                        weights={k[2:]: torch.tensor(z[k]) for k in z.files if k.startswith("w_")},
                        last_weights={
                            k[5:]: torch.tensor(z[k])
                            for k in z.files
                            if k.startswith("last_") and k not in ("last_m", "last_v")
                        },
                        optimizer=dict(
                            m=torch.tensor(z["opt_m"]),
                            v=torch.tensor(z["opt_v"]),
                            step=payload["selected_round"],
                        ),
                        last_optimizer=dict(
                            m=torch.tensor(z["last_m"]),
                            v=torch.tensor(z["last_v"]),
                            step=payload["budget_rounds"],
                        ),
                    )
                torch.save(payload, path.with_suffix(".pt"))
    save(
        out / "closed_loop_complete.json",
        dict(fits=rows, rounds=rounds, workers=workers, elapsed_wall_seconds=time.perf_counter() - start),
    )


def _confirm_e1_fit(args):
    out, method, seed, budgets, weight_sets = args
    out = Path(out)
    worlds_ = json.loads((out / "confirmation/worlds.json").read_text(encoding="utf-8"))
    rows = []
    kind = E1_METHODS[method][0]
    for budget in budgets:
        weights = weight_sets[budget]
        for case in worlds_:
            if budget != budgets[-1] and case["condition"] != "nominal":
                continue
            metric, _ = e1_rollout(NumpyPolicy(kind, weights), case, plant=cached_plant(), collect=False)
            rows.append(
                dict(
                    method=method,
                    seed=seed,
                    budget=budget,
                    case_id=case["id"],
                    base_id=case["base_id"],
                    family=case["family"],
                    condition=case["condition"],
                    mirror=case["mirror"],
                    phase_pair=case["phase_pair"],
                    **metric,
                )
            )
    pd.DataFrame(rows).to_csv(out / "confirmation" / f"{method}_{seed}.csv", index=False)
    print(f"E1 confirmation {method}/{seed}: {len(rows)} episodes", flush=True)
    return rows


def confirm_e1(out, methods, seeds, budgets, workers):
    out = Path(out)
    for method in methods:
        for seed in seeds:
            json.loads((out / "models" / method / str(seed) / "complete.json").read_text(encoding="utf-8"))
    save(out / "frozen.json", dict(methods=methods, seeds=seeds, budgets=budgets, test_not_generated=True))
    dest = out / "confirmation"
    dest.mkdir(exist_ok=False)
    save(dest / "worlds.json", e1_confirmation_worlds(843301))
    start = time.perf_counter()
    tasks = []
    for method in methods:
        for seed in seeds:
            weights = {
                budget: weights_numpy(
                    torch.load(
                        out / "models" / method / str(seed) / f"closed_{budget}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )["weights"]
                )
                for budget in budgets
            }
            tasks.append((str(out), method, seed, budgets, weights))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for bundle in pool.map(_confirm_e1_fit, tasks) for r in bundle]
    pd.DataFrame(rows).to_csv(dest / "metrics.csv", index=False)
    save(
        dest / "complete.json",
        dict(
            methods=methods,
            seeds=seeds,
            budgets=budgets,
            independent_base_worlds=10,
            paired_scenarios=160,
            episodes=len(rows),
            physical_steps=sum(r["physical_steps"] for r in rows),
            elapsed_wall_seconds=time.perf_counter() - start,
            opened=True,
            no_post_test_selection=True,
        ),
    )
