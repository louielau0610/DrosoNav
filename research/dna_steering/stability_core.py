"""New stability study and morphology boundary; historical modules remain unchanged."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .primitive_core import Config, Plant
from .replication_core import SeedPolicy, physics, subset, repeat_worlds
from .coordination_core import worlds as task_worlds

SEEDS = [601, 602, 603, 604, 605]
VERSION = "primitive-stability-v1"


@dataclass(frozen=True)
class Morphology:
    x: tuple = (.16, 0., -.16, .16, 0., -.16)
    y: tuple = (.12, .12, .12, -.12, -.12, -.12)
    phase: tuple = (0., np.pi, 0., np.pi, 0., np.pi)

    @property
    def legs(self):
        return len(self.x)


HEXAPOD = Morphology()
QUADRUPED = Morphology((.16, -.16, .16, -.16), (.12, .12, -.12, -.12),
                      (0., np.pi, np.pi, 0.))


class MorphologyPlant(Plant):
    """Planar contact adapter; shared policy has no gait or geometry constants."""
    def __init__(self, w, c):
        super().__init__(w, c)
        self.morphology = QUADRUPED if w.get("legs", 6) == 4 else HEXAPOD
        n, legs = len(w["ids"]), self.morphology.legs
        self.x, self.y = torch.tensor(self.morphology.x), torch.tensor(self.morphology.y)
        self.q = torch.zeros(n, legs)
        self.slip, self.previous = torch.zeros_like(self.q), torch.zeros_like(self.q)
        self.force = torch.zeros(n, legs, 2)

    def geometry(self, i):
        phase = (self.w["phase0"][:, None]+torch.tensor(self.morphology.phase)
                 +2*torch.pi*self.w["frequency"][:, None]*(i*self.c.dt))
        return phase, (torch.sin(phase) >= 0).float()*self.w["available"][i]

    def step(self, target, i):
        _, contact = self.geometry(i)
        w = self.w
        # physics uses mg/3; scaling friction by 6/L gives the same coefficient
        # times mg/(L/2), with no change to the dissipative contact equation.
        self.body, self.q, self.slip, self.force, slip, work = physics(
            self.body, self.q, target, contact, w["mass"], w["inertia"],
            w["friction"]*(6/self.morphology.legs), w["stiffness"],
            w["motor_tau"], self.x, self.y)
        self.previous = target
        return dict(slip_power=slip, servo_work=work)


class InterfacePolicy(SeedPolicy):
    """Same shared S/P cells with a variable leg axis and matched artificial controls."""
    def __init__(self, kind, seeds, legs=6):
        parent = {"functional_memory": "functional_state", "generic_memory": "generic_state"}.get(kind, kind)
        super().__init__(parent, seeds)
        self.kind, self.legs = kind, legs
        self.side = torch.tensor([1.]*(legs//2)+[-1.]*(legs//2))[None, None, :, None]
        if kind in ("functional_memory", "generic_memory"):
            self.feedforward = False
            weights = [[], [], [], []]
            for seed in seeds:
                torch.manual_seed(seed)
                first, last = nn.Linear(16, 10), nn.Linear(10, 1)
                for group, value in zip(weights, (first.weight, first.bias, last.weight, last.bias)):
                    group.append(value.detach().clone())
            self.w1, self.b1, self.w2, self.b2 = [nn.Parameter(torch.stack(v)) for v in weights]

    def reset(self, n):
        self.batch = n//self.nseeds
        self.state = torch.zeros(self.nseeds, self.batch, self.legs, 2)

    def forward(self, obs):
        g = obs[0].reshape(self.nseeds, self.batch, 7)
        local = obs[1].reshape(self.nseeds, self.batch, self.legs, 5)
        if self.kind == "ca":
            side = self.side.expand(self.nseeds, self.batch, -1, -1)
            x = torch.cat([g[:, :, None].expand(-1, -1, self.legs, -1), local, self.state, side], -1)
            values = self.net(x)
        else:
            shape = (self.nseeds, self.batch, self.legs, 2)
            side, role = self.side.expand(shape), self.role.expand(shape)
            expand = lambda a: a[:, :, None, None].expand(shape)
            loc = local[:, :, :, None].expand(-1, -1, -1, 2, -1)
            slip, contact = loc[..., 1], loc[..., 2]
            if self.kind == "no_local" or self.intervention == "no_local":
                slip, contact = torch.zeros_like(slip), torch.zeros_like(contact)
            aligned = self.kind not in ("generic", "generic_state", "generic_memory")
            direction = -side*role if aligned else 1.
            features = [expand(g[..., 0])*direction, expand(g[..., 4])*direction,
                        expand(g[..., 6])*(role if aligned else 1.), expand(g[..., 1]),
                        slip, contact, loc[..., 3], loc[..., 4], side, role]
            if self.kind in ("functional_state", "generic_state", "functional_memory", "generic_memory"):
                features += [loc[..., 0], expand(g[..., 2]), expand(g[..., 5]), expand(g[..., 3])]
            if not self.feedforward:
                previous = torch.zeros_like(self.state) if self.intervention == "no_history" else self.state
                features += [previous, previous.flip(-1)]
            values = self.net(torch.stack(features, -1)).squeeze(-1)
        if self.intervention == "fixed_activity":
            values = self.fixed_activity.expand_as(values)
        self.state = values
        self.activity = values.reshape(-1, self.legs, 2)
        short, extend = values.unbind(-1)
        return (-.03*short+(.03-.03*short+.04*extend)*local[..., 4]).reshape(-1, self.legs)


def pool(seed, repeats=2, covered=False, legs=6, development=False):
    """Task-balanced synthetic pool; identical latent/task draws across coverage arms."""
    original = task_worlds(seed, repeats)
    n = len(original["ids"])
    rng = np.random.default_rng(seed+31)
    # Select a four-leg geometry's fore/hind servos, retaining comparable marginals.
    if legs == 4:
        for key in ("friction", "stiffness", "motor_tau"):
            original[key] = original[key][:, [0, 2, 3, 5]].clone()
        original["available"] = original["available"][:, :, [0, 2, 3, 5]].clone()
    original["legs"] = legs
    original["ids"] = [f"stability_{seed}_{j:04d}" for j in range(n)]
    original["base_ids"] = original["ids"].copy()
    if development:
        original = repeat_worlds(original, 3)
    n = len(original["ids"])
    if covered or development:
        original["available"][:] = 1.
        t = torch.arange(300)*.02
        regimes, faults = rng.permutation(n) % 3, rng.permutation(n) % 3
        for j in range(n):
            regime = j//(n//3) if development else regimes[j]
            if regime == 1:
                original["motor_tau"][j] = float(rng.uniform(.07, .095))
            elif regime == 2:
                original["motor_tau"][j] = torch.tensor(rng.uniform(.05, .10, legs), dtype=torch.float32)
            fault = faults[j]
            if fault:
                leg = int(rng.integers(legs))
                active = (t >= 2.6) & (t < (4.4 if fault == 1 else 6.))
                original["available"][active, j, leg] = 0.
    original["ids"] = [f"stability_{seed}_{j:04d}" for j in range(n)]
    return original


def nested_large(small, large):
    """Keep the exact small corpus as the first block of the larger corpus."""
    n = len(small["ids"])
    for key, value in small.items():
        if isinstance(value, torch.Tensor):
            if key in ("target", "speed", "available", "noise"):
                large[key][:, :n] = value
            else:
                large[key][:n] = value
        elif isinstance(value, list) and len(value) == n:
            large[key][:n] = value
    return large


def test_worlds(seed=346301, legs=6, unseen=False):
    base = pool(seed, repeats=4, legs=legs)
    indices = [j for j, (a, v, _) in enumerate(base["tasks"]) if a != 0 and v == .18]
    base = subset(base, indices)
    base["available"][:] = 1.
    base["base_ids"] = [f"test_{seed}_{j:03d}" for j in range(48)]
    rng = np.random.default_rng(seed+63)
    if unseen:
        base["target"] = torch.sign(base["target"])*torch.where(base["target"].abs() > .8, 1.15, .75)
        for j in range(48):
            demand = .15 if (j//12) % 2 else .20
            base["speed"][:, j] = torch.where(base["speed"][:, j] > .12, demand, .12)
            angle, _, timing = base["tasks"][j]
            base["tasks"][j] = (np.sign(angle)*(1.15 if abs(angle) > .8 else .75), demand, timing)
    heterogeneous = torch.tensor(rng.uniform(.085, .12, (48, legs)), dtype=torch.float32)
    faults = rng.integers(legs, size=48)
    cases = {}
    names = ["unseen_tasks"] if unseen else ["nominal", "slow", "slower", "heterogeneous", "fault", "recovery", "low_nominal", "low_slow"]
    for name in names:
        w = dict(base)
        w["motor_tau"] = torch.full_like(base["motor_tau"], .045 if name in ("nominal", "low_nominal") else (.11 if name == "slower" else .085))
        if name == "heterogeneous":
            w["motor_tau"] = heterogeneous.clone()
        w["available"] = base["available"].clone()
        w["speed"] = base["speed"].clone()
        if name.startswith("low_"):
            w["speed"][:] = .12
            w["tasks"] = [(a, .12, t) for a, _, t in base["tasks"]]
        if name in ("fault", "recovery"):
            for j, leg in enumerate(faults):
                w["available"][130:(220 if name == "recovery" else 300), j, leg] = 0.
        w["ids"] = [f"{bid}_{name}" for bid in base["base_ids"]]
        w.update(condition=name, fault_legs=faults.tolist())
        cases[name] = w
    return cases


def rollout(model, w, backward=False, collect=False, chunk=50):
    # The historical rollout is reused verbatim except for the injected plant.
    # Its module-local plant name is deliberately untouched: this copy owns the
    # new morphology boundary and permits the same objective on both morphologies.
    plant = MorphologyPlant(w, Config())
    model.reset(len(w["ids"]))
    total = torch.zeros(model.nseeds, dtype=torch.float64)
    partial = 0.
    keys = ("body", "q", "action", "activity", "error", "speed_error", "slip_power", "servo_work", "force")
    records = {k: [] for k in keys}
    steps = len(w["target"])
    for i in range(steps):
        action = model(plant.observe(i))
        delta = action-plant.previous
        mechanical = plant.step(action, i)
        error = torch.atan2(torch.sin(w["target"][i]-plant.body[:, 2]), torch.cos(w["target"][i]-plant.body[:, 2]))
        speed_error = plant.body[:, 3]-w["speed"][i]
        cost = (2*(1-error.cos())/.15**2+speed_error.square()/.03**2+plant.body[:, 4].square()/.03**2
                +.002*mechanical["servo_work"]+.002*mechanical["slip_power"]+.02*(delta/.02).square().mean(-1))
        loss = cost.reshape(model.nseeds, -1).mean(1)/steps
        total += loss.detach()
        if backward:
            partial = partial+loss.sum()
            if (i+1) % chunk == 0 or i+1 == steps:
                partial.backward(); partial = 0.
                plant.detach(); model.detach()
        if collect:
            values = dict(body=plant.body, q=plant.q, action=action, activity=model.activity,
                          error=error, speed_error=speed_error, force=plant.force, **mechanical)
            for key in keys:
                records[key].append(values[key].detach().numpy().copy())
    return total.numpy(), {k: np.asarray(v) for k, v in records.items()} if collect else None
