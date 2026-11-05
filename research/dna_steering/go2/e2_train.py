"""E2 Stage 1 physical probe, Stage 2 matched training, and Stage 3 confirmation & causal ablations."""
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .control import Go2Plant
from .e0_world import NumpyPolicy
from .e0_models import tensor_data, sample_windows, weights_numpy
from .e1_train import E1_METHODS
from .e2_world import (
    AdaptiveEfficacyTeacher,
    e2_diagnostic_worlds,
    e2_confirmation_worlds,
    e2_rollout,
)
from .e2_models import (
    E2_METHODS,
    E2NumpyPolicy,
    make_e2_model,
    reset_e2_model,
)

PLANT = None
HERE = Path(__file__).parent
E1_FROZEN_DIR = HERE.parent / "results" / "go2_e1_response_20261103_01" / "formal" / "models"
E1_SEEDS = [2301, 2302, 2303, 2304, 2305]

FROZEN_E1_BASELINES = {
    "e1_functional_ff_frozen": ("functional_ff", "functional_state"),
    "e1_functional_repaired_frozen": ("functional_repaired", "functional_memory"),
    "e1_generic_repaired_frozen": ("generic_repaired", "generic_memory"),
    "e1_generic_gru_frozen": ("generic_gru", "gru"),
}

TER_ABLATIONS = {
    "ter_no_eta": "no_eta",
    "ter_scrambled_leg": "scrambled_leg",
    "ter_healthy_clamped": "healthy_clamped",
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
    "eta_s",
    "eta_p",
    "ramp",
    "valid",
    "body",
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


def load_frozen_e1_weights(e1_method, e1_seed, budget=16):
    path = E1_FROZEN_DIR / e1_method / str(e1_seed) / f"closed_{budget}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return weights_numpy(payload["weights"])


# ---------------------------------------------------------------------------
# Stage 1: 3D Physical & Control Probe on Diagnostic Worlds
# ---------------------------------------------------------------------------

def _probe_worker(args):
    actor_name, actor_type, mode_or_kind, seed, weights, case = args
    if actor_type == "teacher":
        actor = AdaptiveEfficacyTeacher(mode=mode_or_kind)
    else:
        actor = E2NumpyPolicy(mode_or_kind, weights)
    metric, _ = e2_rollout(actor, case, plant=cached_plant(), collect=False)
    return {
        **metric,
        "actor": actor_name,
        "actor_type": actor_type,
        "seed": seed,
        "case_id": case["id"],
        "base_id": case["base_id"],
        "family": case["family"],
        "condition": case["condition"],
        "fault_leg": case["fault_leg"],
        "mirror": case["mirror"],
    }


def run_stage1_probe(out, workers=10):
    """Run Stage 1 physical & control probe on 80 diagnostic scenarios (seed 910101)."""
    out = Path(out)
    probe_dir = out / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    worlds = e2_diagnostic_worlds(910101)
    save(probe_dir / "diagnostic_worlds.json", worlds)

    tasks = []
    # 1. Five analytical teacher modes to isolate fault severity and cross-leg compensation capacity
    for mode in ("uncompensated", "fault_only", "healthy_only", "full", "oracle"):
        for case in worlds:
            tasks.append((f"teacher_{mode}", "teacher", mode, 0, None, case))

    # 2. Frozen E1 neural baselines across all 5 E1 seeds (2301..2305)
    for baseline_name in ("e1_functional_ff_frozen", "e1_functional_repaired_frozen"):
        e1_method, kind = FROZEN_E1_BASELINES[baseline_name]
        for e1_seed in E1_SEEDS:
            w = load_frozen_e1_weights(e1_method, e1_seed, budget=16)
            for case in worlds:
                tasks.append((baseline_name, "frozen_e1", kind, e1_seed, w, case))

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_probe_worker, tasks))

    df = pd.DataFrame(rows)
    df.to_csv(probe_dir / "probe_metrics.csv", index=False)

    summary_cols = [
        "response_cost",
        "task_cost",
        "directed_yaw_05",
        "directed_yaw_15",
        "response_delay",
        "speed_mae",
        "pre_event_yaw_drift",
        "fault_S",
        "fault_P",
        "partner_S",
        "partner_P",
        "contra_S",
        "contra_P",
        "eta_fault_mean",
        "eta_healthy_mean",
        "eta_separation",
        "eta_id_correct",
        "eta_id_delay",
        "fall",
    ]
    by_cond = df.groupby(["condition", "actor"])[summary_cols].mean().reset_index()
    by_cond.to_csv(probe_dir / "probe_summary_by_condition.csv", index=False)

    turn_df = df[df.family != "speed_switch"]
    by_cond_turn = turn_df.groupby(["condition", "actor"])[summary_cols].mean().reset_index()
    by_cond_turn.to_csv(probe_dir / "probe_turning_by_condition.csv", index=False)

    save(
        probe_dir / "probe_complete.json",
        dict(
            scenarios=len(worlds),
            episodes=len(rows),
            elapsed_wall_seconds=time.perf_counter() - start,
        ),
    )
    print(f"Stage 1 physical probe complete: {len(rows)} episodes in {time.perf_counter() - start:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Stage 2: Matched Supervised + DAgger + Closed-Loop ES Training
# ---------------------------------------------------------------------------

def run_e2_collection(args):
    out, label, case, method, seed, weights = args
    teacher = AdaptiveEfficacyTeacher(mode="full")
    if method == "reference":
        actor = teacher
    else:
        actor = E2NumpyPolicy(E2_METHODS[method][0], weights)
    metric, trace = e2_rollout(actor, case, plant=cached_plant(), collect=True, teacher_policy=teacher)
    data_dir = Path(out) / "data_adaptive"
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
    return {
        **metric,
        "path": path.name,
        "case_id": case["id"],
        "condition": case["condition"],
        "method": method,
        "seed": seed,
        "stage": label,
    }


def collect_e2_reference_corpus(out, workers):
    out = Path(out)
    cases = json.loads((out / "train_worlds.json").read_text(encoding="utf-8"))
    tasks = [(str(out), "reference", case, "reference", 0, None) for case in cases]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_e2_collection, tasks))
    save(out / "reference_collection.json", rows)
    return rows


def load_e2_corpus(out):
    arrays = {k: [] for k in DATA_KEYS}
    files = []
    for path in sorted((Path(out) / "data_adaptive").glob("*.npz")):
        with np.load(path) as z:
            for k in DATA_KEYS:
                arrays[k].append(z[k])
        files.append(path.name)
    raw = {k: np.stack(v) for k, v in arrays.items()}
    return raw, raw["valid"].sum(1).astype(int), files


def seed_e2_corpora(files, seeds, method):
    """Share reference trajectories plus only this method and seed's own DAgger trajectories."""
    return {
        seed: np.asarray(
            [
                i
                for i, name in enumerate(files)
                if name.startswith("reference_")
                or (f"_{method}_{seed}_e2_" in name)
            ]
        )
        for seed in seeds
    }


def sequence_loss_e2(model, data, lengths, step, batch=32, burn=20, learn=30, eligible=None):
    device = data["global_obs"].device
    episodes, starts = sample_windows(lengths, model.seeds, step, batch, burn + learn, eligible)
    e = torch.as_tensor(episodes, device=device)
    times = torch.as_tensor(starts, device=device)
    reset_e2_model(model, batch, device)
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
        if model.kind == "ter":
            es = data["eta_s"][e, ti]
            ep = data["eta_p"][e, ti]
            model((g.reshape(-1, 7), local.reshape(-1, 4, 5)), eta_s=es, eta_p=ep)
        else:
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
        # Direct S/P channel supervision ensures unambiguous S vs P separation across all gait phases
        step_loss += 0.04 * (applied - target_applied).square().mean((-1, -2))
        step_loss += 0.002 * (raw - previous).square().mean((-1, -2))
        if i >= burn:
            valid = data["valid"][e, ti]
            total += (step_loss * valid).sum(1)
            denom += valid.sum(1)
        if i == burn - 1:
            model.state = model.state.detach()
            if model.kind in ("gru", "cross_gru"):
                model.hidden = model.hidden.detach()
            filtered = filtered.detach()
            teacher_filter = teacher_filter.detach()
        previous = model.state
    return total / denom.clamp_min(1.0)


def supervised_e2(out, methods, seeds, updates, workers, device="cuda"):
    out = Path(out)
    torch.set_num_threads(1)
    start = time.perf_counter()
    stages = [updates // 2, updates]
    timings = []
    collections = []

    models = {m: make_e2_model(m, seeds, device) for m in methods}
    optimizers = {m: torch.optim.Adam(models[m].parameters(), lr=0.003) for m in methods}
    histories = {m: [] for m in methods}
    previous = 0

    for stage in stages:
        raw, lengths, files = load_e2_corpus(out)
        data = tensor_data(raw, device)
        for method in methods:
            eligible = seed_e2_corpora(files, seeds, method)
            model = models[method]
            opt = optimizers[method]
            tick = time.perf_counter()
            for step in range(previous + 1, stage + 1):
                loss = sequence_loss_e2(model, data, lengths, step, eligible=eligible)
                opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                model.clip_gradients()
                opt.step()
                if step == previous + 1 or step % 100 == 0 or step == stage:
                    vals = loss.detach().cpu().tolist()
                    for s, val in zip(seeds, vals):
                        histories[method].append(
                            dict(update=step, seed=s, training_loss=val, corpus_episodes=int(len(eligible[s])))
                        )
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed_stage = time.perf_counter() - tick
            timings.append(dict(method=method, stage=stage, updates=stage - previous, seconds=elapsed_stage))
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
            pd.DataFrame(histories[method]).to_csv(out / "models" / method / "supervised_history.csv", index=False)
            print(
                f"E2 supervised {method} {stage}/{updates}: loss={np.mean(vals):.6f}, {elapsed_stage:.1f}s",
                flush=True,
            )
        del data
        if device == "cuda":
            torch.cuda.empty_cache()
        if stage != updates:
            cases = json.loads((out / "train_worlds.json").read_text(encoding="utf-8"))
            # Pick 4 cases covering all 4 conditions (nominal, prop_loss, brake_loss, joint_paralysis)
            chosen = [cases[j] for j in (0, 1, 2, 3)]
            tasks = []
            for method in methods:
                for index, seed in enumerate(seeds):
                    w_np = weights_numpy(models[method].single_weights(index))
                    for case in chosen:
                        tasks.append((str(out), f"dagger{stage}", case, method, seed, w_np))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(run_e2_collection, tasks))
            collections.extend(rows)
            save(out / "dagger_collection.json", collections)
        previous = stage

    save(out / "supervised_timings.json", timings)
    save(
        out / "supervised_complete.json",
        dict(
            methods=list(methods),
            seeds=seeds,
            updates_per_fit=updates,
            device=device,
            elapsed_wall_seconds=time.perf_counter() - start,
            dagger_episodes=len(collections),
            independent_seed_data=True,
        ),
    )


def _score_e2_cases(kind, weights, cases, objective_field="response_cost"):
    rows = []
    for case in cases:
        actor = E2NumpyPolicy(kind, weights)
        metric, _ = e2_rollout(actor, case, plant=cached_plant(), collect=False)
        rows.append(dict(case_id=case["id"], **metric))
    return float(np.mean([r[objective_field] for r in rows])), rows


def closed_loop_e2_fit(args):
    out, method, seed, rounds, supervised_updates, directions, weights = args
    out = Path(out)
    start = time.perf_counter()
    dest = out / "models" / method / str(seed)
    kind = E2_METHODS[method][0]
    objective_field = "response_cost"
    vector, names, shapes = flatten(weights)
    m = np.zeros_like(vector)
    v = np.zeros_like(vector)
    train = json.loads((out / "train_worlds.json").read_text(encoding="utf-8"))
    dev = json.loads((out / "dev_worlds.json").read_text(encoding="utf-8"))

    best, dev_rows = _score_e2_cases(kind, weights, dev, objective_field)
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
                json.dumps(
                    {k: x for k, x in payload.items() if k not in ("weights", "last_weights", "optimizer", "last_optimizer")}
                )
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
                score, rows = _score_e2_cases(kind, candidate, batch, objective_field)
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
            score, rows = _score_e2_cases(kind, unflatten(vector, names, shapes), dev, objective_field)
            all_rows.extend(dict(stage="development", round=step, **r) for r in rows)
            if score < best:
                best = score
                best_vector = vector.copy()
                best_step = step
                best_optimizer = dict(m=m.copy(), v=v.copy(), step=step)
            checkpoint(step)
            best_weights = unflatten(best_vector, names, shapes)
            _, best_rows = _score_e2_cases(kind, best_weights, dev, objective_field) if best_step != step else (score, rows)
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
                f"E2 physics {method}/{seed} {step}/{rounds}: dev={score:.3f}, best={best:.3f}, yaw15={history[-1]['dev_yaw15']:.3f}",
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


def search_e2(out, methods, seeds, rounds, updates, workers, directions=4):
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
        rows = list(pool.map(closed_loop_e2_fit, tasks))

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


# ---------------------------------------------------------------------------
# Stage 3: Independent Confirmation & Causal Mechanism Ablations
# ---------------------------------------------------------------------------

def _confirm_e2_fit(args):
    out, method, kind, intervention, seed, budgets, weight_sets = args
    out = Path(out)
    worlds_ = json.loads((out / "confirmation/worlds.json").read_text(encoding="utf-8"))
    rows = []
    for budget in budgets:
        weights = weight_sets[budget]
        for case in worlds_:
            actor = E2NumpyPolicy(kind, weights, intervention=intervention)
            metric, _ = e2_rollout(actor, case, plant=cached_plant(), collect=False)
            rows.append(
                {
                    **metric,
                    "method": method,
                    "seed": seed,
                    "budget": budget,
                    "case_id": case["id"],
                    "base_id": case["base_id"],
                    "family": case["family"],
                    "condition": case["condition"],
                    "fault_leg": case["fault_leg"],
                    "mirror": case["mirror"],
                    "phase_pair": case["phase_pair"],
                }
            )
    pd.DataFrame(rows).to_csv(out / "confirmation" / f"{method}_{seed}.csv", index=False)
    print(f"E2 confirmation {method}/{seed}: {len(rows)} episodes", flush=True)
    return rows


def confirm_e2(out, methods, seeds, budgets, workers):
    out = Path(out)
    for method in methods:
        for seed in seeds:
            json.loads((out / "models" / method / str(seed) / "complete.json").read_text(encoding="utf-8"))
    save(out / "frozen.json", dict(methods=methods, seeds=seeds, budgets=budgets, test_not_generated=True))
    dest = out / "confirmation"
    dest.mkdir(exist_ok=False)
    save(dest / "worlds.json", e2_confirmation_worlds(943301))

    start = time.perf_counter()
    tasks = []
    final_budget = budgets[-1]

    # 1. All 7 trained E2 methods across budgets [0, rounds//2, rounds]
    for method in methods:
        kind = E2_METHODS[method][0]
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
            tasks.append((str(out), method, kind, None, seed, budgets, weights))

    # 2. Three causal mechanism ablations on ter_efficacy_recruitment at final_budget
    for abl_name, intervention in TER_ABLATIONS.items():
        for seed in seeds:
            w_final = weights_numpy(
                torch.load(
                    out / "models" / "ter_efficacy_recruitment" / str(seed) / f"closed_{final_budget}.pt",
                    map_location="cpu",
                    weights_only=True,
                )["weights"]
            )
            tasks.append((str(out), abl_name, "ter", intervention, seed, [final_budget], {final_budget: w_final}))

    # 3. Four frozen E1 baselines (mapped to seed indices 3301..3305 for paired comparison)
    for baseline_name, (e1_method, kind) in FROZEN_E1_BASELINES.items():
        for idx, seed in enumerate(seeds):
            e1_seed = E1_SEEDS[idx]
            w_e1 = load_frozen_e1_weights(e1_method, e1_seed, budget=16)
            tasks.append((str(out), baseline_name, kind, None, seed, [final_budget], {final_budget: w_e1}))

    all_evaluated_methods = list(methods) + list(TER_ABLATIONS) + list(FROZEN_E1_BASELINES)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for bundle in pool.map(_confirm_e2_fit, tasks) for r in bundle]
    pd.DataFrame(rows).to_csv(dest / "metrics.csv", index=False)
    save(
        dest / "complete.json",
        dict(
            trained_methods=methods,
            ter_ablations=list(TER_ABLATIONS),
            frozen_e1_baselines=list(FROZEN_E1_BASELINES),
            all_methods=all_evaluated_methods,
            seeds=seeds,
            budgets=budgets,
            independent_base_worlds=8,
            paired_scenarios=128,
            episodes=len(rows),
            physical_steps=sum(r["physical_steps"] for r in rows),
            elapsed_wall_seconds=time.perf_counter() - start,
            opened=True,
            no_post_test_selection=True,
        ),
    )
