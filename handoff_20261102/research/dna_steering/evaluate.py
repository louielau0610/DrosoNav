"""Paired causal rollout and explicitly defined development metrics."""
import numpy as np
from .envs import HeadingPlant, wrap
from .controllers import Controller


def rollout(kind, parameters, worlds, config):
    policy = Controller(kind, parameters, len(worlds["ids"]), config)
    return rollout_policy(policy, worlds, config)


def rollout_policy(policy, worlds, config):
    """Paired causal rollout for any object exposing act(observation)."""
    plant = HeadingPlant(worlds, config)
    keys = ["theta", "omega", "error", "raw", "command", "executed", "fast", "slow", "right", "left", "x", "y"]
    trace = {k: np.empty_like(worlds["target"]) for k in keys}
    trace["observation"] = np.empty(worlds["target"].shape+(5,))
    for i in range(len(worlds["t"])):
        obs = plant.observe(i)
        raw = policy.act(obs)
        trace["observation"][i] = obs
        trace["theta"][i], trace["omega"][i] = plant.theta, plant.omega
        trace["error"][i] = wrap(worlds["target"][i]-plant.theta)
        trace["x"][i], trace["y"][i] = plant.xy.T
        trace["raw"][i] = raw
        trace["executed"][i] = plant.step(raw, i)
        trace["command"][i] = plant.command
        for k in ("fast", "slow", "right", "left"):
            trace[k][i] = getattr(policy, k, 0.0)
    return trace


def objective(trace, config):
    """Same fixed engineering objective for all Phase 1 parameter searches."""
    e, u = trace["error"], trace["command"]
    return float(np.mean(np.abs(e)) + 0.01*np.mean(u*u) +
                 0.001*np.mean((np.diff(u, axis=0)/config.dt)**2))


def objective_v2(trace, worlds, config, overshoot_weight=0.1):
    """Phase 2 objective: Phase 1 terms plus a step-family overshoot penalty."""
    is_step = (worlds["family"] == "step").astype(float)
    overshoot = (np.maximum(0.0, -np.sign(worlds["amplitude"])[None, :]*trace["error"])
                 * is_step[None, :])
    return objective(trace, config) + overshoot_weight*float(np.mean(overshoot))


def settle_time(error, start, dt, tolerance):
    """First sample after last violation, requiring >=0.5 s remaining coverage."""
    bad = np.flatnonzero(np.abs(error[start:]) > tolerance)
    index = start + (int(bad[-1])+1 if len(bad) else 0)
    return (index-start)*dt if len(error)-index >= round(0.5/dt) else None


def longest_true(mask, dt):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return float(np.max(boundaries[1::2]-boundaries[::2], initial=0)*dt)


def metrics(trace, worlds, config, kind):
    rows = []
    for j, sid in enumerate(worlds["ids"]):
        e, u = trace["error"][:,j], trace["command"][:,j]
        tail = e[-round(2/config.dt):]
        beyond = tail[np.abs(tail) > config.tolerance]
        crossings = int(np.sum(np.diff(np.sign(beyond)) != 0))
        saturation = np.abs(u) >= config.u_max*0.99
        saturated_s = longest_true(saturation, config.dt)
        oscillation = bool(crossings >= 4)
        divergence = bool(not np.all(np.isfinite(trace["omega"][:,j])) or np.max(np.abs(trace["omega"][:,j])) > 20)
        steady = float(np.mean(np.abs(tail)))
        start = round(worlds["event_end"][j]/config.dt)
        settled = settle_time(e, start, config.dt, config.tolerance) if worlds["family"][j] != "tracking" else None
        overshoot, rise = None, None
        if worlds["family"][j] == "step":
            a = worlds["amplitude"][j]
            # Unwrapped displacement avoids a false overshoot near the pi boundary.
            progress = np.sign(a)*(np.unwrap(trace["theta"][:,j])-worlds["initial"][j])
            overshoot = float(max(0, np.max(progress[start:])-abs(a)))
            crossings10 = np.flatnonzero(progress[start:] >= 0.1*abs(a))
            crossings90 = np.flatnonzero(progress[start:] >= 0.9*abs(a))
            if len(crossings10) and len(crossings90):
                rise = float((crossings90[0]-crossings10[0])*config.dt)
        failure = divergence or oscillation or saturated_s >= 2.0
        if worlds["family"][j] == "tracking":
            failure |= float(np.mean(np.abs(e))) > 0.35
        else:
            failure |= settled is None
        rows.append(dict(controller=kind, scenario_id=sid, family=worlds["family"][j],
            subtype=worlds["subtype"][j], nIAE_rad=float(np.mean(np.abs(e))),
            overshoot_rad=overshoot, rise_10_90_s=rise, settle_or_recovery_s=settled,
            steady_MAE_rad=steady, action_TV=float(np.sum(np.abs(np.diff(np.r_[0,u])))),
            action_RMS=float(np.sqrt(np.mean(u*u))), saturation_fraction=float(np.mean(saturation)),
            longest_saturation_s=saturated_s, oscillation=oscillation, divergence=divergence,
            failure=bool(failure)))
    return rows
