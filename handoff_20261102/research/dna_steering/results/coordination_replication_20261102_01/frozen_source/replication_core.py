"""Five-seed replication: unchanged control domain, vectorized independent policies."""
import numpy as np
import torch
from torch import nn
from .primitive_core import Config, Plant
from .coordination_core import BASE, worlds as old_worlds, subset as old_subset, metrics as old_metrics

VERSION = "coordination-replication-v1"
METHODS = ["roles", "generic", "roles_ff", "functional_ff", "generic_ff", "no_local", "ca", "central", "functional_state", "generic_state"]
SEEDS = [501, 502, 503, 504, 505]


@torch.jit.script
def physics(body, q, target, contact, mass, inertia, friction, stiffness, tau, xleg, yleg):
    """Same horizontal equations as Plant.step, in one scripted operation."""
    dq = 1.5*torch.tanh((target-q)/(tau*1.5))
    foot_vx = body[:, 3, None]-body[:, 5, None]*yleg+dq
    foot_vy = body[:, 4, None]+body[:, 5, None]*(xleg+q)
    velocity = torch.stack([foot_vx, foot_vy], -1)
    cap = friction*(mass[:, None]*9.81/3)
    linear = stiffness[..., None]*velocity
    norm = torch.sqrt((linear*linear).sum(-1)+1e-12)
    force = -contact[..., None]*linear*(cap*torch.tanh(norm/cap)/norm)[..., None]
    torque = ((xleg+q)*force[..., 1]-yleg*force[..., 0]).sum(-1)
    fx, fy = force.sum(1).unbind(-1)
    vx, vy, omega, theta = body[:, 3], body[:, 4], body[:, 5], body[:, 2]
    next_body = torch.stack([body[:, 0]+.02*(vx*theta.cos()-vy*theta.sin()),
        body[:, 1]+.02*(vx*theta.sin()+vy*theta.cos()), theta+.02*omega,
        vx+.02*((fx-.3*vx)/mass+omega*vy),
        vy+.02*((fy-.3*vy)/mass-omega*vx),
        omega+.02*(torque-.01*omega)/inertia], -1)
    return next_body, q+.02*dq, foot_vx, force, -(force*velocity).sum((-1, -2)), torch.abs(force[..., 0]*dq).sum(-1)


class FastPlant(Plant):
    def step(self, target, i):
        _, contact = self.geometry(i)
        w = self.w
        self.body, self.q, self.slip, self.force, slip_power, power = physics(
            self.body, self.q, target, contact, w["mass"], w["inertia"], w["friction"],
            w["stiffness"], w["motor_tau"], self.x, self.y)
        self.previous = target
        return dict(slip_power=slip_power, servo_work=power)


def subset(w, indices):
    result = old_subset(w, indices)
    for key in ("base_ids", "fault_legs"):
        if key in w:
            result[key] = [w[key][i] for i in indices]
    return result


def training_worlds(seed, repeats=2):
    w = old_worlds(seed, repeats)
    w["ids"] = [f"rep_train_{seed}_{j:03d}" for j in range(len(w["ids"]))]
    return w


def seed_batch(w, seeds, step, batch=15):
    indices = []
    for seed in seeds:
        rng = np.random.default_rng(100000*seed+step)
        indices.extend(rng.choice(len(w["ids"]), batch, replace=False).tolist())
    return subset(w, indices)


def repeat_worlds(w, count):
    return subset(w, list(range(len(w["ids"])))*count)


def primary_worlds(seed=245301):
    # 4 nonzero headings x 3 timings x 5 independent physical replicates = 60 bases.
    original = old_worlds(seed, 5)
    indices = [j for j, (angle, speed, _) in enumerate(original["tasks"]) if angle != 0. and speed == .18]
    base = subset(original, indices)
    base["available"][:] = 1.
    base["base_ids"] = [f"primary_{seed}_{j:03d}" for j in range(60)]
    cases = {}
    for speed in (.12, .18):
        for tau in (.045, .085):
            w = dict(base)
            w["speed"] = base["speed"].clone()
            w["speed"][w["speed"] > .12] = speed
            w["motor_tau"] = torch.full_like(base["motor_tau"], tau)
            name = f"speed{speed:.2f}_tau{tau:.3f}"
            w["ids"] = [f"{bid}_{name}" for bid in base["base_ids"]]
            w["tasks"] = [(angle, speed, timing) for angle, _, timing in base["tasks"]]
            w.update(condition=name, demand=speed, servo_tau=tau, ood=tau > .055,
                     shift="servo" if tau > .055 else "id")
            cases[name] = w
    actuator_draw = np.random.default_rng(seed+10).uniform(0., 1., (60, 6))
    for name, low, width in [("matched_nominal", .035, .02), ("matched_slow", .065, .025)]:
        w = dict(cases["speed0.18_tau0.045"])
        w["motor_tau"] = torch.tensor(low+width*actuator_draw, dtype=torch.float32)
        w["ids"] = [f"{bid}_{name}" for bid in base["base_ids"]]
        w.update(condition=name, servo_tau=None, servo_range=[low, low+width],
                 ood=name == "matched_slow", shift=name)
        cases[name] = w
    return cases


def generalization_worlds(seed=245401):
    # 48 physical draws: 4 headings x 2 unseen speeds x 3 timings x 2 repeats.
    original = old_worlds(seed, 2)
    base = subset(original, list(range(48)))
    rng = np.random.default_rng(seed+101)
    t = torch.arange(300)*.02
    base["target"] = torch.zeros_like(base["target"])
    base["speed"] = torch.full_like(base["speed"], .12)
    base["available"][:] = 1.
    tasks = []
    specifications = [(angle, demand, timing) for _ in range(2) for angle in (-1.2, -.8, .8, 1.2)
                      for demand in (.15, .21) for timing in range(3)]
    for j, (angle, demand, timing) in enumerate(specifications):
        heading_time = float(rng.uniform(1.15, 1.35))
        speed_time = heading_time+[-.5, 0., .7][timing]
        base["target"][t >= heading_time, j] = angle
        base["speed"][t >= speed_time, j] = demand
        base["event"][j] = max(heading_time, speed_time)
        tasks.append((angle, demand, timing))
    base["tasks"] = tasks
    base["base_ids"] = [f"general_{seed}_{j:03d}" for j in range(48)]
    cases = {}
    nominal_tau = base["motor_tau"].clone()
    slow_tau = torch.tensor(rng.uniform(.065, .105, (48, 6)), dtype=torch.float32)
    legs = rng.integers(6, size=48)
    for name in ("unseen_tasks", "continuous_servo", "persistent_contact", "contact_recovery"):
        w = dict(base)
        w["motor_tau"] = nominal_tau.clone() if name == "unseen_tasks" else slow_tau.clone()
        w["available"] = base["available"].clone()
        if name in ("persistent_contact", "contact_recovery"):
            for j, leg in enumerate(legs):
                active = (t >= 2.6) & (t < (6. if name == "persistent_contact" else 4.4))
                w["available"][active, j, leg] = 0.
        w["ids"] = [f"{bid}_{name}" for bid in base["base_ids"]]
        w.update(condition=name, fault_legs=legs.tolist(), ood=True, shift=name)
        cases[name] = w
    return cases


class SeedPolicy(nn.Module):
    """All parameters have a leading seed axis; no cross-seed computation/learning."""
    def __init__(self, kind, seeds):
        super().__init__()
        self.kind, self.seeds, self.nseeds = kind, list(seeds), len(seeds)
        self.feedforward = kind in ("roles_ff", "functional_ff", "generic_ff", "functional_state", "generic_state")
        if kind in ("functional_state", "generic_state"):
            inputs, hidden, outputs = 14, 10, 1
        elif kind == "ca":
            inputs, hidden, outputs = 15, 10, 2
        elif kind == "central":
            inputs, hidden, outputs = 49, 12, 12
        else:
            inputs = 10 if self.feedforward else 12
            hidden = 14 if kind in ("functional_ff", "generic_ff") else 12
            outputs = 1
        weights = [[], [], [], []]
        for seed in seeds:
            torch.manual_seed(seed)
            first, last = nn.Linear(inputs, hidden), nn.Linear(hidden, outputs)
            for group, value in zip(weights, [first.weight, first.bias, last.weight, last.bias]):
                group.append(value.detach().clone())
        self.w1, self.b1, self.w2, self.b2 = [nn.Parameter(torch.stack(values)) for values in weights]
        self.side = torch.tensor([1., 1., 1., -1., -1., -1.])[None, None, :, None]
        self.role = torch.tensor([-1., 1.])[None, None, None, :]
        self.state = None
        self.intervention = None

    def reset(self, n):
        self.batch = n//self.nseeds
        self.state = torch.zeros(self.nseeds, self.batch, 6, 2)

    def detach(self):
        self.state = self.state.detach()

    def net(self, x):
        shape = x.shape
        x = x.reshape(self.nseeds, -1, shape[-1])
        hidden = torch.tanh(torch.bmm(x, self.w1.transpose(1, 2))+self.b1[:, None])
        values = torch.sigmoid(torch.bmm(hidden, self.w2.transpose(1, 2))+self.b2[:, None])
        return values.reshape(*shape[:-1], self.w2.shape[1])

    def forward(self, obs):
        g = obs[0].reshape(self.nseeds, self.batch, 7)
        local = obs[1].reshape(self.nseeds, self.batch, 6, 5)
        if self.kind == "central":
            x = torch.cat([g, local.flatten(2), self.state.flatten(2)], -1)
            values = self.net(x).reshape(self.nseeds, self.batch, 6, 2)
        elif self.kind == "ca":
            side = self.side.expand(self.nseeds, self.batch, -1, -1)
            x = torch.cat([g[:, :, None].expand(-1, -1, 6, -1), local, self.state, side], -1)
            values = self.net(x)
        else:
            shape = (self.nseeds, self.batch, 6, 2)
            side, role = self.side.expand(shape), self.role.expand(shape)
            direction = -side*role
            expand = lambda a: a[:, :, None, None].expand(shape)
            loc = local[:, :, :, None].expand(-1, -1, -1, 2, -1)
            slip, contact = loc[..., 1], loc[..., 2]
            if self.kind == "no_local" or self.intervention == "no_local":
                slip, contact = torch.zeros_like(slip), torch.zeros_like(contact)
            aligned = self.kind not in ("generic", "generic_ff", "generic_state")
            features = [expand(g[..., 0])*(direction if aligned else 1.),
                expand(g[..., 4])*(direction if aligned else 1.),
                expand(g[..., 6])*(role if aligned else 1.), expand(g[..., 1]),
                slip, contact, loc[..., 3], loc[..., 4], side, role]
            if self.kind in ("functional_state", "generic_state"):
                features += [loc[..., 0], expand(g[..., 2]), expand(g[..., 5]), expand(g[..., 3])]
            if not self.feedforward:
                previous = torch.zeros_like(self.state) if self.intervention == "no_history" else self.state
                features += [previous, previous.flip(-1)]
            values = self.net(torch.stack(features, -1)).squeeze(-1)
        self.state = values
        self.activity = values.reshape(-1, 6, 2)
        short, extend = values.unbind(-1)
        center = -BASE*short
        amplitude = BASE+center+.04*extend
        return (center+amplitude*local[..., 4]).reshape(-1, 6)

    def clip_gradients(self, maximum=2.):
        norm = torch.sqrt(sum(p.grad.flatten(1).square().sum(1) for p in self.parameters()))
        scale = (maximum/(norm+1e-6)).clamp(max=1.)
        for parameter in self.parameters():
            parameter.grad.mul_(scale.reshape(-1, *([1]*(parameter.ndim-1))))

    def single_weights(self, index):
        return {name: parameter.detach()[index:index+1].clone() for name, parameter in self.named_parameters()}


def rollout(model, w, backward=False, collect=False, chunk=50):
    plant = FastPlant(w, Config())
    model.reset(len(w["ids"]))
    seeds = model.nseeds
    total = torch.zeros(seeds, dtype=torch.float64)
    partial = 0.
    records = {k: [] for k in ("body", "q", "action", "activity", "error", "speed_error", "slip_power", "servo_work")}
    steps = len(w["target"])
    for i in range(steps):
        action = model(plant.observe(i))
        delta = action-plant.previous
        mechanical = plant.step(action, i)
        error = torch.atan2(torch.sin(w["target"][i]-plant.body[:, 2]), torch.cos(w["target"][i]-plant.body[:, 2]))
        speed_error = plant.body[:, 3]-w["speed"][i]
        cost = (2*(1-error.cos())/.15**2+speed_error.square()/.03**2+plant.body[:, 4].square()/.03**2
            +.002*mechanical["servo_work"]+.002*mechanical["slip_power"]+.02*(delta/.02).square().mean(-1))
        loss = cost.reshape(seeds, -1).mean(1)/steps
        total += loss.detach()
        if backward:
            partial = partial+loss.sum()
            if (i+1) % chunk == 0 or i+1 == steps:
                partial.backward()
                partial = 0.
                plant.detach(); model.detach()
        if collect:
            values = dict(body=plant.body, q=plant.q, action=action, activity=model.activity,
                error=error, speed_error=speed_error, slip_power=mechanical["slip_power"], servo_work=mechanical["servo_work"])
            for key, value in values.items():
                records[key].append(value.detach().numpy().copy())
    return total.numpy(), {key: np.asarray(value) for key, value in records.items()} if collect else None


def metrics(trace, w, seeds):
    rows = old_metrics(trace, w)
    n = len(w["ids"])//len(seeds)
    for j, row in enumerate(rows):
        row["seed"] = seeds[j//n]
        row["base_id"] = w.get("base_ids", w["ids"])[j]
        for label, window in (("fault", slice(140, 220)), ("recovery", slice(225, 300))):
            heading = float(np.abs(trace["error"][window, j]).mean())
            speed = float(np.abs(trace["speed_error"][window, j]).mean())
            row[f"{label}_heading"] = heading
            row[f"{label}_speed"] = speed
            row[f"{label}_pass"] = bool(heading <= .15 and speed <= .03)
        row["short_mean"] = float(trace["activity"][:, j, :, 0].mean())
        row["extend_mean"] = float(trace["activity"][:, j, :, 1].mean())
    return rows
