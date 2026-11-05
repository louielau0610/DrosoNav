"""E6 matched-capacity observation/action and causal-efficacy control."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e5_control import RecruitmentPolicy
from .e5_recruitment import worlds, coordinated_offsets
from .e4_world import TransientFaultPlant, demand, scheduled_faults, settle, advance, state_record

ROOT = Path(__file__).resolve().parents[1]/"results"
E5 = ROOT/"go2_e5_frozen_study_20261104_01"
METHODS = ("hold_action", "hold_eta", "closed_action", "closed_eta")


def features(observation, previous, eta, information):
    """43 allocated inputs; action-only condition masks the final eight channels."""
    return np.r_[observation, np.asarray(previous).ravel(),
                 eta if information == "eta" else np.zeros(8)]


class E6Policy(RecruitmentPolicy):
    """Same 12-unit decision head and 33 offsets; no hidden schedules are available."""
    def __init__(self, method, seed, model_root=None):
        base_seed = 3501+(seed-3601)%5
        super().__init__("current", base_seed, E5)
        self.method = method
        self.information = "eta" if method.endswith("eta") else "action"
        self.e5_source = method == "e5_current"
        if not self.e5_source:
            with np.load(Path(model_root)/"models"/method/f"{seed}.npz") as z:
                self.weights = {k:z[k].copy() for k in z.files}

    def reset(self, n=1):
        super().reset(n)
        self.policy_seconds = 0.
        self.tracker_seconds = 0.
        self.calls = 0

    def __call__(self, obs, forced_action=None):
        started = time.perf_counter()
        raw = self.base(obs).copy()
        tracker_start = time.perf_counter()
        es, ep = self.tracker.update_from_obs(obs)
        self.eta = np.r_[es, ep]
        self.tracker_seconds += time.perf_counter()-tracker_start
        current = np.r_[obs[0].ravel(), obs[1].ravel()]
        if self.step >= 42 and self.step%5 == 0:
            x = current if self.e5_source else features(current, self.previous, self.eta, self.information)
            w = self.weights
            x = (x-w["mean"])/w["std"]
            logits = np.tanh(x@w["w1"].T+w["b1"])@w["w2"].T+w["b2"]
            self.action = int(np.argmax(logits)) if forced_action is None else int(forced_action)
            self.correction = self.offsets[self.action].copy()
        if self.step >= 42:
            raw = np.clip(raw+self.correction, 0., 1.)
        self.tracker.record_command(obs, raw)
        self.previous = raw.copy()
        self.step += 1
        self.calls += 1
        self.policy_seconds += time.perf_counter()-started
        return raw


def actor_for(method, seed, model_root):
    if method.removeprefix("guard_") in METHODS or method == "e5_current":
        return E6Policy(method, seed, model_root)
    return RecruitmentPolicy(method.removeprefix("e5_"), 3501+(seed-3601)%5, E5)


def rollout(method, seed, w, hidden, model_root, zero_after_release=False):
    actor = actor_for(method, seed, model_root)
    plant = TransientFaultPlant(scheduled_faults(w, bool(hidden)))
    settle(plant, actor, w["phase0"])
    rows = []
    work = 0.
    started = time.perf_counter()
    for step in range(320):
        t = step*.02
        heading, speed = demand(w, t)
        obs = plant.observe(heading, speed, t)
        raw = actor(obs,forced_action=0 if t>=w["release"] else None) if zero_after_release else actor(obs)
        ramp = min(t/.8, 1.)
        advance(plant, (1-ramp)*np.tile([1., 0.], (4, 1))+ramp*raw, t)
        body, error, ve, fall = state_record(plant, heading, speed)
        work += .02*float(np.maximum(plant.torque[plant.act]*plant.data.qvel[plant.vadr], 0).sum())
        rows.append(dict(time=t+.02, observation=np.r_[obs[0].ravel(), obs[1].ravel()],
            body=body, error=error, speed_error=ve, raw=raw.copy(), eta=actor.eta.copy(),
            filtered=plant.filtered_activity.copy(), excitation=actor.tracker.excitation.copy(),
            action=actor.action, correction=actor.correction.copy(), fall=fall))
        if fall:
            break
    trace = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    errors, speed_errors = np.full(320, np.pi), np.full(320, .5)
    errors[:len(rows)] = np.abs(trace["error"])
    speed_errors[:len(rows)] = np.abs(trace["speed_error"])
    times = (np.arange(320)+1)*.02
    metric = dict(method=method, seed=seed, base_id=w["base_id"], hidden=hidden,
        family=w["family"], mode=w["mode"], severity=w["severity"], profile=w["profile"],
        leg=w["leg"], fall=bool(rows[-1]["fall"]), observed_seconds=len(rows)*.02,
        work=work, max_tilt=float(np.abs(trace["body"][:, 3:5]).max()),
        policy_us=1e6*getattr(actor, "policy_seconds", np.nan)/320,
        tracker_us=1e6*getattr(actor, "tracker_seconds", np.nan)/320,
        rollout_wall_seconds=time.perf_counter()-started)
    windows = dict(pre=(.84, w["onset"]), fault=(w["onset"], w["release"]),
        recovery=(w["release"], 6.4), early=(w["onset"], w["onset"]+.5))
    for name, (a, b) in windows.items():
        mask = (times>=a)&(times<b)
        metric[name+"_heading_iae"] = float(.02*errors[mask].sum())
        metric[name+"_speed_iae"] = float(.02*speed_errors[mask].sum())
    metric["selection_changes"] = int(np.count_nonzero(np.diff(trace["action"])))
    metric["saturation_fraction"] = float(((trace["raw"]<=1e-6)|(trace["raw"]>=1-1e-6)).mean())
    return metric, trace


def evaluation_worker(task):
    method, seed, w, hidden, model_root, out = task
    metric, trace = rollout(method, seed, w, hidden, model_root)
    dest = Path(out)/"traces"/method/str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/f"{w['base_id']:03d}_{hidden}.npz", **trace)
    return metric


def evaluate(out, model_root, world_seed, count=16, seeds=(3601,3602),
             methods=METHODS+("e5_current", "heuristic"), workers=8):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cases = worlds(world_seed, count)
    protocol = dict(world_seed=world_seed, base_worlds=count, model_seeds=list(seeds),
        methods=list(methods), model_root=str(model_root), policy_dt=.02, decision_dt=.10,
        horizon=6.4, privileged_policy_inputs=False,
        timing_note="Common base includes inherited unused tracker; outer calibrated tracker runs in both E6 groups, masked from action-only decision.")
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out/"worlds.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    tasks = [(m,s,w,h,str(model_root),str(out)) for m in methods for s in seeds for w in cases for h in (0,1)]
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(evaluation_worker, tasks):
            rows.append(r)
            if len(rows)%64 == 0:
                print(f"E6 continuous {len(rows)}/{len(tasks)}; {time.perf_counter()-started:.1f}s", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"episodes.csv", index=False)
    (out/"complete.json").write_text(json.dumps(dict(episodes=len(frame), falls=int(frame.fall.sum()),
        simulated_seconds=float(frame.observed_seconds.sum()+len(frame)),
        wall_seconds=time.perf_counter()-started), indent=2), encoding="utf-8")
    print(frame[frame.hidden==1].groupby("method")[["fault_heading_iae", "recovery_heading_iae", "fault_speed_iae", "recovery_speed_iae"]].mean().to_string(), flush=True)

