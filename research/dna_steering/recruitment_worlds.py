"""Proposed synthetic benchmark. No biological recordings or real robot data.

The six conditions are balanced. Test worlds are instantiated only by the explicit
confirmation command, after freezing models and selection rules.
"""
import numpy as np
from .envs import Config, scenarios, wrap

CONDITIONS = ("step_hold", "tracking", "repeated_impulse", "bias_release",
              "dynamics_switch", "reversal_compound")
SPLITS = {"train": (110101, 8, False), "dev": (110201, 12, False),
          "test_id": (110301, 24, False), "test_ood": (110401, 24, True)}


def worlds(split, config=None, per_condition=None):
    c = config or Config()
    seed, count, ood = SPLITS[split]
    count = count if per_condition is None else per_condition
    w = scenarios(seed=seed, per_family=2*count, config=c)
    rng = np.random.default_rng(seed+1000)
    n, t = len(w["ids"]), w["t"]
    w["ids"] = [f"recruitment_{split}_{seed}_{j:03d}" for j in range(n)]
    w["condition"] = np.repeat(CONDITIONS, count)
    w["subtype"] = w["condition"].copy()
    w["family"] = np.full(n, "disturbance", dtype="U16")
    w["target"] = np.tile(w["initial"], (len(t), 1))
    w["disturbance"][:] = 0.
    w["gain_scale"][:] = w["damping_scale"][:] = 1.
    w["event_end"][:] = 1.
    # Latent event starts support event-aligned evaluation, never policy inputs.
    w["event_start"] = np.full(n, 1.)
    if ood:
        side = rng.integers(0, 2, n)
        w["J"] = np.where(side == 0, rng.uniform(.14, .18, n), rng.uniform(.30, .36, n))
        w["k"] = rng.uniform(.70, 1.30, n)
        w["delay"] = rng.integers(3, 7, n)
        w["heading_noise"] *= 2
        w["omega_noise"] *= 2
    for j, condition in enumerate(w["condition"]):
        sign = 1 if j % 2 == 0 else -1
        angle = sign*rng.uniform(.35, 2.95)
        event = rng.uniform(3.5, 4.5)
        w["amplitude"][j] = angle
        if condition == "step_hold":
            w["family"][j] = "step"
            w["target"][t >= 1., j] += angle
        elif condition == "tracking":
            w["family"][j] = "tracking"
            q = np.maximum(t-1., 0.)
            f = rng.uniform(.05, .30) if not ood else rng.uniform(.30, .42)
            w["target"][:, j] += sign*(.7*np.sin(2*np.pi*f*q)+.2*np.sin(2*np.pi*.37*f*q))
        else:
            w["target"][t >= 1., j] += angle
            w["event_start"][j] = event
            if condition == "repeated_impulse":
                for start, direction in [(event, sign), (event+3., -sign)]:
                    w["disturbance"][(t >= start) & (t < start+.2), j] = direction*rng.uniform(4., 8.)
                w["event_end"][j] = event+3.2
            elif condition == "bias_release":
                w["disturbance"][(t >= event) & (t < event+3.), j] = sign*rng.uniform(.5, 1.)
                w["event_end"][j] = event+3.
            elif condition == "dynamics_switch":
                w["gain_scale"][t >= event, j] = rng.uniform(.45, .75) if not ood else rng.uniform(.30, .45)
                w["damping_scale"][t >= event, j] = rng.uniform(1.2, 1.8)
                w["disturbance"][t >= event, j] = sign*.5
                w["event_end"][j] = event
            else:
                w["target"][t >= event, j] -= 1.5*angle
                w["gain_scale"][t >= event, j] = .65 if not ood else .40
                w["disturbance"][(t >= event+2.) & (t < event+2.2), j] = sign*6.
                w["event_end"][j] = event+2.2
    w["target"] = wrap(w["target"])
    return w


def repeat_worlds(w, repetitions):
    """Candidate-major copies for identical exogenous realizations across policies."""
    n, length = len(w["ids"]), len(w["t"])
    result = {}
    for key, value in w.items():
        if key == "t":
            result[key] = value
        elif isinstance(value, np.ndarray) and value.shape == (length, n):
            result[key] = np.tile(value, (1, repetitions))
        elif isinstance(value, np.ndarray) and value.shape == (n,):
            result[key] = np.tile(value, repetitions)
        elif key == "ids":
            result[key] = value*repetitions
        else:
            result[key] = value
    return result
