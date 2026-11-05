"""E4 bounded action branches: potential hidden-state information value, not a memory proof."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np
import pandas as pd
from .e3_adaptation import make_actor
from .e4_world import (TransientFaultPlant, e4_worlds, demand, scheduled_faults,
                       capture, restore, settle, advance, state_record)

ROOT = Path(__file__).resolve().parents[1]
E2 = ROOT/"results/go2_e2_adaptation_20261104_01/formal/models"
E3 = ROOT/"results/go2_e3_recovery_adaptation_study_20261104_01"
CALIBRATION = ROOT/"results/go2_e3_phase_calibration_20261104_01/calibration.json"


def baseline():
    return make_actor("functional_ff_adapted", E2, 3301,
                      calibration_path=CALIBRATION, adapted_root=E3).actor


def action_offsets(amplitude):
    offsets = [np.zeros((4, 2))]
    for vector in np.eye(8).reshape(8, 4, 2):
        offsets.extend([amplitude*vector, -amplitude*vector])
    return np.asarray(offsets)


def branch(plant, anchor, world, start, offset, pulse, horizon=1.50):
    """A bounded initial policy correction followed by identical feedback continuation."""
    actor = restore(plant, anchor)
    records = []
    work = 0.
    for step in range(round(horizon/.02)):
        t = start+step*.02
        heading, speed = demand(world, t)
        obs = plant.observe(heading, speed, t)
        raw = actor(obs).copy()
        if step*.02 < pulse-1e-9:
            raw = np.clip(raw+offset, 0., 1.)
        advance(plant, raw, t)
        body, error, speed_error, fall = state_record(plant, heading, speed)
        work += .02*float(np.maximum(plant.torque[plant.act]*plant.data.qvel[plant.vadr], 0).sum())
        records.append(np.r_[body, error, speed_error, fall, raw.ravel()])
        if fall:
            break
    values = np.asarray(records)
    observed = len(values)*.02
    heading_iae = .02*np.abs(values[:, 12]).sum() + (horizon-observed)*np.pi
    speed_iae = .02*np.abs(values[:, 13]).sum() + (horizon-observed)*.5
    result = dict(heading_iae=float(heading_iae), speed_iae=float(speed_iae),
                  loss=float(heading_iae+1.5*speed_iae+20*bool(values[-1, 14])),
                  early_heading_iae=float(.02*np.abs(values[:15, 12]).sum()),
                  fall=bool(values[-1, 14]), observed_seconds=observed, work=work)
    return result, values, plant.data.qpos.copy()


def source_anchors(plant, actor, world, damaged=False):
    settle(plant, actor, world["phase0"])
    plant.faults = scheduled_faults(world, damaged)
    history = []
    anchors = []
    previous = np.tile([1., 0.], (4, 1))
    indices = {round(t/.02) for t in world["anchor_times"]}
    for step in range(max(indices)+1):
        t = step*.02
        heading, speed = demand(world, t)
        obs = plant.observe(heading, speed, t)
        if step in indices:
            anchor = capture(plant, actor)
            anchor.update(time=t, history=np.asarray(history[-32:]),
                          observation=np.r_[obs[0].ravel(), obs[1].ravel()],
                          previous=previous.copy())
            anchors.append(anchor)
        raw = actor(obs).copy()
        ramp = min(t/.8, 1.)
        applied = (1-ramp)*np.tile([1., 0.], (4, 1))+ramp*raw
        history.append(np.r_[obs[0].ravel(), obs[1].ravel(), raw.ravel()])
        advance(plant, applied, t)
        previous = raw
    return anchors


def probe_worker(task):
    world, out_string, amplitude, pulse, natural = task
    out = Path(out_string)
    plant, actor = TransientFaultPlant([]), baseline()
    offsets = action_offsets(amplitude)
    rows, datasets = [], {}
    validation = None
    for state in (0, 1) if natural else (0,):
        anchors = source_anchors(plant, actor, world, damaged=bool(state))
        for index, anchor in enumerate(anchors):
            for hidden in (state,) if natural else (0, 1):
                plant.faults = scheduled_faults(world, bool(hidden), static=not natural)
                initial = restore(plant, anchor)
                intended = initial(plant.observe(*demand(world, anchor["time"]), anchor["time"])).copy()
                effective = np.clip(intended[None]+offsets, 0, 1)-intended[None]
                costs, traces = [], []
                for action_id, offset in enumerate(offsets):
                    result, trace, qpos = branch(plant, anchor, world, anchor["time"], offset, pulse)
                    if validation is None and world["base_id"] == 0 and action_id == 0:
                        _, _, repeated_qpos = branch(plant, anchor, world, anchor["time"], offset, pulse)
                        validation = float(np.max(np.abs(qpos-repeated_qpos)))
                    rows.append(dict(base_id=world["base_id"], anchor=index, hidden=hidden,
                        mode=world["mode"], severity=world["severity"], profile=world["profile"],
                        family=world["family"], leg=world["leg"], sign=world["sign"],
                        action=action_id, unique_initial_actions=len(np.unique(effective.reshape(17, 8), axis=0)),
                        **result))
                    costs.append([result[k] for k in ("loss", "heading_iae", "speed_iae")])
                    padded = np.full((75, 23), np.nan)
                    padded[:len(trace)] = trace
                    traces.append(padded)
                key = f"a{index}_z{hidden}"
                integration = np.empty(mujoco.mj_stateSize(plant.model, mujoco.mjtState.mjSTATE_INTEGRATION))
                mujoco.mj_getState(plant.model, anchor["data"], integration, mujoco.mjtState.mjSTATE_INTEGRATION)
                datasets.update({key+"_costs":np.asarray(costs), key+"_traces":np.asarray(traces),
                    key+"_observation":anchor["observation"], key+"_history":anchor["history"],
                    key+"_previous":anchor["previous"], key+"_integration":integration,
                    key+"_eta":np.r_[initial.tracker.eta_s, initial.tracker.eta_p],
                    key+"_filtered":anchor["filtered"], key+"_torque":anchor["torque"],
                    key+"_qref":anchor["qref"], key+"_time":np.asarray(anchor["time"]),
                    key+"_effective_offsets":effective})
    np.savez_compressed(out/"branches"/f"world_{world['base_id']:03d}.npz", **datasets)
    return rows, validation


def information_values(frame):
    """Equal hidden-state prior at exactly cloned physical states, same candidate set."""
    rows = []
    for (base, anchor), group in frame.groupby(["base_id", "anchor"]):
        costs = group.pivot(index="hidden", columns="action", values="loss").to_numpy()
        heading = group.pivot(index="hidden", columns="action", values="heading_iae").to_numpy()
        speed = group.pivot(index="hidden", columns="action", values="speed_iae").to_numpy()
        common = int(np.argmin(costs.mean(0)))
        oracle = np.argmin(costs, axis=1)
        ix = np.arange(2)
        rows.append(dict(base_id=base, anchor=anchor, mode=group.iloc[0]["mode"],
            family=group.iloc[0]["family"], common_action=common,
            healthy_action=int(oracle[0]), damaged_action=int(oracle[1]),
            information_value=float(costs[:, common].mean()-costs[ix, oracle].mean()),
            heading_benefit=float(heading[:, common].mean()-heading[ix, oracle].mean()),
            speed_benefit=float(speed[:, common].mean()-speed[ix, oracle].mean()),
            same_best_action=bool(oracle[0] == oracle[1])))
    return pd.DataFrame(rows)


def run_probe(out, seed=1142201, count=16, amplitude=.10, pulse=.10, workers=8, natural=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"branches").mkdir()
    worlds = e4_worlds(seed, count)
    protocol = dict(stage="natural_history_branches" if natural else "cloned_state_information",
        seed=seed, base_worlds=count, anchors_per_world=2, hidden_states=2, candidates=17,
        amplitude=amplitude, pulse=pulse, horizon=1.5, baseline="E3 adapted functional FF seed3301",
        loss="heading_iae + 1.5*speed_iae + 20*fall", new_physics=False,
        history_seconds=.64, history_length=32,
        practical_heading_value=.002, threshold_origin="approximately 5% of E3 FF excess fault heading IAE",
        permitted_single_revision=dict(amplitude=.25, pulse=.30),
        note="Cloned-state probe is not evidence that natural history identifies hidden state.")
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out/"worlds.json").write_text(json.dumps(worlds, indent=2), encoding="utf-8")
    started = time.perf_counter()
    rows, validations = [], []
    tasks = [(w, str(out), amplitude, pulse, natural) for w in worlds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for results, validation in pool.map(probe_worker, tasks):
            rows.extend(results)
            if validation is not None:
                validations.append(validation)
            print(f"Completed {len(rows)} / {count*68} branches in {time.perf_counter()-started:.1f}s", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"branches.csv", index=False)
    if not natural:
        values = information_values(frame)
        values.to_csv(out/"information_value.csv", index=False)
        values.groupby("mode").mean(numeric_only=True).to_csv(out/"information_by_mode.csv")
        print(values.groupby("mode")[["information_value", "heading_benefit", "speed_benefit", "same_best_action"]].mean().to_string(), flush=True)
    summary = dict(branches=len(frame), branch_falls=int(frame.fall.sum()),
        continuation_max_qpos_difference=max(validations), validation_extra_branches=len(validations),
        wall_seconds=time.perf_counter()-started)
    (out/"complete.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return frame
