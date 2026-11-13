"""Physically timed, causal feature sequences with offline event annotations.

These are a controlled identification task, not navigation trajectories.
Duration, quality and evidence transition rate vary continuously. The hidden
event identity and desired memory labels never enter online model features.
"""
import numpy as np
from .models import UNITS, FEATURES


KINDS = ("fluctuation", "missing", "reversal", "goal_change", "planned_turn", "blocked_pair")


def generate(seed, count, seconds=8., dt=.1):
    rng = np.random.default_rng(seed)
    steps = round(seconds/dt)
    time = np.arange(steps)*dt
    features = np.zeros((count, steps, UNITS, len(FEATURES)), dtype=np.float32)
    target = np.zeros((count, steps, UNITS), dtype=bool)
    checks = np.ones((count, steps, UNITS), dtype=np.int8)
    distance = np.zeros((count, UNITS, UNITS), dtype=np.float32)
    metadata, poses = [], []
    for e in range(count):
        kind = KINDS[e % len(KINDS)]
        order = rng.permutation(UNITS)
        old, new = order[:2]
        quality = rng.uniform(.55, 1.)
        onset = rng.uniform(2.1, 3.4)
        duration = rng.uniform(.15, 1.4)
        ramp_s = rng.uniform(.05, .8)
        noise = rng.uniform(.04, .18)
        f = features[e]
        f[:, :, 0] = -.85+rng.normal(0, noise, (steps, UNITS))
        f[:, :, 1] = quality
        f[:, :, 6] = .8
        f[:, :, 7] = 1-quality
        f[:, old, 0] = .65+rng.normal(0, noise, steps)
        f[:, new, 0] = .05+rng.normal(0, noise, steps)
        target[e, :, old] = True
        pulse = (time >= onset)&(time < onset+duration)
        phase = np.clip((time-onset)/ramp_s, 0, 1)
        if kind == "fluctuation":
            f[pulse, old, 0] -= .7
            f[pulse, new, 0] += .7
        elif kind == "missing":
            f[pulse, :, 1] = 0.
            f[pulse, :, 0] = rng.normal(0, .5, (pulse.sum(), UNITS))
            f[pulse, :, 3] = 1.
            f[pulse, :, 7] = 1.
            checks[e, pulse] = 0
        elif kind in ("reversal", "goal_change", "blocked_pair"):
            f[:, old, 0] -= 1.25*phase
            f[:, new, 0] += .8*phase
            if kind == "goal_change":
                f[:, old, 5] = -.8*phase
                f[:, new, 5] = .8*phase
            if kind == "blocked_pair":
                f[:, new, 0] += .55*(1-phase)
                target[e, time < onset, new] = True
                blocked = time >= onset+ramp_s
                f[blocked, old, 2] = 1.
                f[blocked, old, 6] = -.5
                checks[e, blocked, old] = -1
            # No oracle demands anticipation. During the initial ambiguous
            # evidence interval either intent is an acceptable label.
            ambiguous = (time >= onset)&(time < onset+ramp_s+.5)
            target[e, ambiguous, new] = True
            target[e, time >= onset+ramp_s+.5, old] = False
            target[e, time >= onset+ramp_s+.5, new] = True
        elif kind == "planned_turn":
            # Utility nuisance during ordinary turns, no tracking error.
            f[:, old, 0] += .12*np.sin(3*time)
        f[:, :, 4] = rng.uniform(0., .05, (steps, UNITS))
        # World-space lane geometry, then randomize slots. No artificial ring
        # adjacency between unrelated integer identities.
        descriptors = np.c_[np.repeat([-1., 1.], 6), np.tile(np.linspace(-1., 1., 6), 2)]
        descriptors = descriptors[rng.permutation(UNITS)]
        distance[e] = np.linalg.norm(descriptors[:, None]-descriptors[None], axis=-1)
        # Store estimated turns/reference shifts for the common representation
        # check; they are not a covert memory-reset or event input.
        yaw = 1.2*np.sin(time) if kind == "planned_turn" else .1*np.sin(time)
        poses.append(np.c_[.3*time, .5*np.sin(time), yaw])
        metadata.append(dict(kind=kind, old=int(old), new=int(new), onset_s=float(onset),
                             duration_s=float(duration), ramp_s=float(ramp_s),
                             quality=float(quality), noise=float(noise)))
    return dict(features=features, target=target, checks=checks, distance=distance,
                pose=np.asarray(poses), time=time, metadata=metadata, seed=seed, dt=dt)


def save(path, data):
    np.savez_compressed(path, **{k: v for k, v in data.items() if k != "metadata"})
