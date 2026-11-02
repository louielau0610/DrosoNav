"""Differentiable Phase 2 controllers and a torch mirror of the engineering yaw plant.

This module is deliberately separate from the Phase 1 numpy controllers.  The
torch mirror is used only for gradient training; every reported closed-loop
result is produced by the same numpy plant used in Phase 1 (through
``evaluate.rollout_policy``), so training and evaluation cannot drift apart
silently.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .envs import Config

DTYPE = torch.float32
torch.set_default_dtype(DTYPE)


def wrap(angle):
    """Torch equivalent of envs.wrap; (-pi, pi] with +pi at the antipode."""
    return torch.pi - torch.remainder(torch.pi - angle, 2*torch.pi)


def straight_through_clamp(value, low, high):
    """Exact hard clip in the forward pass, identity gradient in the backward."""
    return value + (torch.clamp(value, low, high) - value).detach()


def softplus_inverse(value):
    return float(np.log(np.expm1(value)))


def sigmoid_inverse(value):
    return float(np.log(value/(1.0-value)))


DEFAULT_BIO = dict(tau_fast=0.03, gap=0.12, gain_slow=6.0, extra=6.0,
                   damping=0.15, competition=0.25)


class TorchBio(nn.Module):
    """Phase 1 Bio structure with unconstrained parameters mapped to its bounds.

    Constraints are architectural, not cosmetic: the fast gain is
    ``gain_slow + extra`` with ``extra >= 0``, so the optimizer cannot turn the
    fast pathway into a copy of the slow one.  ``tau_slow = tau_fast + gap`` and
    ``gap > 0`` preserve the two timescales.
    """
    def __init__(self, init=None, dt=0.02):
        super().__init__()
        init = dict(DEFAULT_BIO if init is None else init)
        self.dt = float(dt)
        self.raw = nn.Parameter(torch.tensor([
            sigmoid_inverse((init["tau_fast"]-0.02)/0.10),
            sigmoid_inverse((init["gap"]-0.02)/0.46),
            softplus_inverse(init["gain_slow"]),
            softplus_inverse(init["extra"]),
            softplus_inverse(init["damping"]),
            sigmoid_inverse(min(max(init["competition"]/0.8, 1e-4), 1-1e-4)),
        ], dtype=DTYPE))
        self.reset(1)

    def parameters_for_report(self):
        with torch.no_grad():
            tf, gap, gs, extra, damping, competition = self._transformed()
            return dict(tau_fast=float(tf), tau_slow=float(tf+gap), gap=float(gap),
                        gain_slow=float(gs), gain_fast_extra=float(extra),
                        gain_fast=float(gs+extra), damping=float(damping),
                        competition=float(competition))

    def _transformed(self):
        tf = 0.02 + 0.10*torch.sigmoid(self.raw[0])
        gap = 0.02 + 0.46*torch.sigmoid(self.raw[1])
        gain_slow = F.softplus(self.raw[2])
        extra = F.softplus(self.raw[3])
        damping = F.softplus(self.raw[4])
        competition = 0.8*torch.sigmoid(self.raw[5])
        return tf, gap, gain_slow, extra, damping, competition

    def reset(self, batch, device=None):
        device = device or self.raw.device
        self.s0 = torch.zeros(batch, dtype=DTYPE, device=device)
        self.s1 = torch.zeros(batch, dtype=DTYPE, device=device)
        self.fast = torch.zeros(batch, dtype=DTYPE, device=device)
        self.slow = torch.zeros(batch, dtype=DTYPE, device=device)
        self.right = torch.zeros(batch, dtype=DTYPE, device=device)
        self.left = torch.zeros(batch, dtype=DTYPE, device=device)

    def step(self, observation):
        e = torch.atan2(observation[:, 0], observation[:, 1])
        omega = observation[:, 2]
        tf, gap, gain_slow, extra, damping, competition = self._transformed()
        drive = e - damping*omega
        self.s0 = self.s0 + (1-torch.exp(-self.dt/tf))*(drive-self.s0)
        self.s1 = self.s1 + (1-torch.exp(-self.dt/(tf+gap)))*(drive-self.s1)
        self.fast = (gain_slow+extra)*(self.s0-self.s1)
        self.slow = gain_slow*self.s1
        right = torch.clamp(self.fast, min=0)+torch.clamp(self.slow, min=0)
        left = torch.clamp(-self.fast, min=0)+torch.clamp(-self.slow, min=0)
        self.right = torch.clamp(right-competition*left, min=0)
        self.left = torch.clamp(left-competition*right, min=0)
        return self.right-self.left


class MLP(nn.Module):
    """Memoryless 5-input controller; same observation as every other method."""
    def __init__(self, hidden=16, u_scale=6.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1))
        self.u_scale = float(u_scale)
        self.reset(1)

    def reset(self, batch, device=None):
        device = device or next(self.parameters()).device
        self.fast = torch.zeros(batch, dtype=DTYPE, device=device)
        self.slow = torch.zeros(batch, dtype=DTYPE, device=device)
        self.right = torch.zeros(batch, dtype=DTYPE, device=device)
        self.left = torch.zeros(batch, dtype=DTYPE, device=device)

    def step(self, observation):
        x = observation.clone()
        x[:, 2] = x[:, 2]*0.5
        x[:, 3] = x[:, 3]/3.0
        return self.u_scale*torch.tanh(self.net(x).squeeze(-1))


class GRU(nn.Module):
    """Recurrent 5-input controller with a 16-unit GRU cell."""
    def __init__(self, hidden=16, u_scale=6.0):
        super().__init__()
        self.cell = nn.GRUCell(5, hidden)
        self.head = nn.Linear(hidden, 1)
        self.hidden_size = int(hidden)
        self.u_scale = float(u_scale)
        self.reset(1)

    def reset(self, batch, device=None):
        device = device or next(self.parameters()).device
        self.h = torch.zeros(batch, self.hidden_size, dtype=DTYPE, device=device)
        self.fast = torch.zeros(batch, dtype=DTYPE, device=device)
        self.slow = torch.zeros(batch, dtype=DTYPE, device=device)
        self.right = torch.zeros(batch, dtype=DTYPE, device=device)
        self.left = torch.zeros(batch, dtype=DTYPE, device=device)

    def step(self, observation):
        x = observation.clone()
        x[:, 2] = x[:, 2]*0.5
        x[:, 3] = x[:, 3]/3.0
        self.h = self.cell(x, self.h)
        self.fast = self.h.mean(dim=1)
        self.slow = self.h.norm(dim=1)
        return self.u_scale*torch.tanh(self.head(self.h).squeeze(-1))


def build_model(kind, init=None, hidden=16, seed=None, dt=0.02):
    if seed is not None:
        torch.manual_seed(seed)
    if kind == "bio":
        model = TorchBio(init=init, dt=dt)
    elif kind == "mlp":
        model = MLP(hidden=hidden)
    elif kind == "gru":
        model = GRU(hidden=hidden)
    else:
        raise ValueError(f"unknown trainable controller {kind}")
    return model


def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters()))


class TorchWorlds:
    """Tensor copy of one numpy scenario dictionary; never adds information."""
    def __init__(self, worlds, config, device="cpu"):
        self.c = config
        self.device = device
        def tensor(value, dtype=DTYPE):
            return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)
        self.target = tensor(worlds["target"])
        self.heading_noise = tensor(worlds["heading_noise"])
        self.omega_noise = tensor(worlds["omega_noise"])
        self.disturbance = tensor(worlds["disturbance"])
        self.gain_scale = tensor(worlds["gain_scale"])
        self.damping_scale = tensor(worlds["damping_scale"])
        self.initial = tensor(worlds["initial"])
        self.J, self.b, self.k = tensor(worlds["J"]), tensor(worlds["b"]), tensor(worlds["k"])
        self.delay = torch.as_tensor(np.asarray(worlds["delay"]), dtype=torch.long, device=device)
        self.amplitude = tensor(worlds["amplitude"])
        self.step_mask = tensor(np.asarray(worlds["family"]) == "step")
        self.T, self.B = self.target.shape
        self.D = int(np.max(worlds["delay"]))
        self.arange = torch.arange(self.B, device=device)


def rollout(model, worlds, config, collect=True):
    """Differentiable rollout mirroring envs.HeadingPlant.step exactly."""
    w, c = worlds, config
    B, T, device = w.B, w.T, w.device
    model.reset(B, device=device)
    theta = w.initial.clone()
    omega = torch.zeros(B, dtype=DTYPE, device=device)
    command = torch.zeros(B, dtype=DTYPE, device=device)
    queue = torch.zeros(w.D+1, B, dtype=DTYPE, device=device)
    xy = torch.zeros(B, 2, dtype=DTYPE, device=device)
    keys = ["theta", "omega", "error", "raw", "command", "executed",
            "x", "y", "fast", "slow", "right", "left"]
    record = {k: [] for k in keys}
    observations = []
    for i in range(T):
        error = wrap(w.target[i]-theta)
        observed_error = wrap(error-w.heading_noise[i])
        observation = torch.stack([
            torch.sin(observed_error), torch.cos(observed_error), omega+w.omega_noise[i],
            command, torch.full_like(error, c.speed)], dim=1)
        raw = model.step(observation)
        limited = straight_through_clamp(raw, -c.u_max, c.u_max)
        command = command + straight_through_clamp(limited-command, -c.slew*c.dt, c.slew*c.dt)
        queue = torch.cat([command.unsqueeze(0), queue[:-1]], dim=0)
        executed = queue[w.delay, w.arange]
        if collect:
            observations.append(observation)
            for key, value in (("theta", theta), ("omega", omega), ("error", error),
                               ("raw", raw), ("command", command), ("executed", executed),
                               ("x", xy[:, 0]), ("y", xy[:, 1])):
                record[key].append(value)
            for key in ("fast", "slow", "right", "left"):
                record[key].append(getattr(model, key))
        xy = xy + c.dt*c.speed*torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)
        theta = wrap(theta + c.dt*omega)
        omega = omega + c.dt*((w.k*w.gain_scale[i]*executed
                               - w.b*w.damping_scale[i]*omega)/w.J + w.disturbance[i])
    if not collect:
        return None
    result = {k: torch.stack(v, dim=0) for k, v in record.items()}
    result["observation"] = torch.stack(observations, dim=0)
    return result


def phase2_loss(record, worlds, config, overshoot_weight=0.1):
    """Shared Phase 2 objective: same first three terms as Phase 1 plus overshoot."""
    e, u = record["error"], record["command"]
    value = (e.abs().mean() + 0.01*(u*u).mean()
             + 0.001*((u[1:]-u[:-1])/config.dt).pow(2).mean())
    overshoot = (torch.relu(-torch.sign(worlds.amplitude)[None, :]*e)
                 * worlds.step_mask[None, :])
    return value + overshoot_weight*overshoot.mean()


class TorchAdapter:
    """Batch adapter so torch policies run on the numpy evaluation plant."""
    def __init__(self, model, count, device="cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self.count = int(count)
        self.model.reset(self.count, device=device)
        self.fast = np.zeros(self.count)
        self.slow = np.zeros(self.count)
        self.right = np.zeros(self.count)
        self.left = np.zeros(self.count)

    def act(self, observation):
        with torch.no_grad():
            obs = torch.as_tensor(observation, dtype=DTYPE, device=self.device)
            raw = self.model.step(obs).detach().cpu().numpy()
        for key in ("fast", "slow", "right", "left"):
            value = getattr(self.model, key)
            setattr(self, key, value.detach().cpu().numpy())
        return raw
