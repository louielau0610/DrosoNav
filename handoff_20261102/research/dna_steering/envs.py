"""Engineering yaw plant, causal observations and paired development worlds."""
from dataclasses import dataclass, asdict
import numpy as np


def wrap(angle):
    """Angles in (-pi, pi]; exact antipodes deterministically choose +pi."""
    return np.pi - (np.pi - np.asarray(angle)) % (2 * np.pi)


@dataclass
class Config:
    dt: float = 0.02
    duration: float = 12.0
    u_max: float = 3.0
    slew: float = 20.0
    speed: float = 0.2
    tolerance: float = np.deg2rad(3.0)


def scenarios(seed=4100, per_family=16, config=None):
    """Only development worlds. All latent arrays stay outside the policy API."""
    c = config or Config()
    rng = np.random.default_rng(seed)
    n = per_family * 3
    t = np.arange(round(c.duration / c.dt)) * c.dt
    family = np.repeat(["step", "tracking", "disturbance"], per_family)
    initial = rng.uniform(-np.pi, np.pi, n)
    target = np.tile(initial, (len(t), 1))
    disturbance = np.zeros_like(target)
    gain_scale = np.ones_like(target)
    damping_scale = np.ones_like(target)
    amp = np.zeros(n)
    subtype = []
    event_end = np.full(n, 1.0)
    for j, f in enumerate(family):
        i = j % per_family
        direction = 1 if (i // 4) % 2 == 0 else -1
        if f == "step":
            amp[j] = direction * np.deg2rad([20, 60, 100, 170][i % 4])
            target[t >= 1, j] += amp[j]
            subtype.append("step")
        elif f == "tracking":
            amp[j] = rng.uniform(0.4, 1.2)
            frequency = [0.06, 0.12, 0.2, 0.3][i % 4]
            q = np.maximum(t - 1, 0)
            target[:, j] += direction * amp[j] * (0.75*np.sin(2*np.pi*frequency*q) + 0.25*np.sin(2*np.pi*frequency*0.37*q))
            subtype.append("multisine")
        else:
            if i % 3 == 0:
                disturbance[(t >= 3) & (t < 3.2), j] = direction * rng.uniform(4, 7)
                event_end[j] = 3.2
                subtype.append("impulse")
            elif i % 3 == 1:
                disturbance[(t >= 3) & (t < 6), j] = direction * rng.uniform(0.5, 1.0)
                event_end[j] = 6
                subtype.append("bias_release")
            else:
                target[t >= 1, j] += direction * 0.8
                gain_scale[t >= 3, j] = 0.6
                damping_scale[t >= 3, j] = 1.5
                disturbance[t >= 3, j] = direction * 0.6
                event_end[j] = 3
                subtype.append("gain_damping_bias")
    return dict(seed=seed, ids=[f"dev_{seed}_{j:03d}" for j in range(n)],
        family=family, subtype=np.array(subtype), initial=initial, target=wrap(target),
        disturbance=disturbance, gain_scale=gain_scale, damping_scale=damping_scale,
        J=rng.uniform(0.18, 0.30, n), b=rng.uniform(0.8, 1.2, n), k=rng.uniform(0.85, 1.15, n),
        delay=rng.integers(0, 5, n), heading_noise=rng.normal(0, 0.003, target.shape),
        omega_noise=rng.normal(0, 0.02, target.shape), amplitude=amp, event_end=event_end,
        t=t, config=asdict(c))


class HeadingPlant:
    def __init__(self, worlds, config):
        self.w, self.c = worlds, config
        self.theta = worlds["initial"].copy()
        self.omega = np.zeros_like(self.theta)
        self.command = np.zeros_like(self.theta)
        self.xy = np.zeros((len(self.theta), 2))
        self.queue = np.zeros((int(max(worlds["delay"])) + 1, len(self.theta)))

    def observe(self, i):
        e = wrap(self.w["target"][i] - self.theta - self.w["heading_noise"][i])
        return np.column_stack((np.sin(e), np.cos(e), self.omega + self.w["omega_noise"][i],
                                self.command, np.full(len(e), self.c.speed)))

    def step(self, raw, i):
        c, w = self.c, self.w
        limited = np.clip(raw, -c.u_max, c.u_max)
        self.command = self.command + np.clip(limited-self.command, -c.slew*c.dt, c.slew*c.dt)
        self.queue[1:] = self.queue[:-1].copy()
        self.queue[0] = self.command
        executed = self.queue[w["delay"], np.arange(len(raw))].copy()
        # Explicit Euler: theta uses omega_t, not omega_{t+1}.
        self.xy += c.dt*c.speed*np.column_stack((np.cos(self.theta), np.sin(self.theta)))
        self.theta = wrap(self.theta + c.dt*self.omega)
        self.omega += c.dt*((w["k"]*w["gain_scale"][i]*executed - w["b"]*w["damping_scale"][i]*self.omega)/w["J"] + w["disturbance"][i])
        return executed
