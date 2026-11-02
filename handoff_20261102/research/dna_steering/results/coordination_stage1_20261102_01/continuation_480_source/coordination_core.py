"""Stage-one coordination experiment; synthetic mechanics inherited from v2.2."""
import numpy as np
import torch
from torch import nn
from .primitive_core import Config, Plant, NeuralPolicy, decode, make_worlds, select_worlds

VERSION = "coordination-stage1-v1"
BASE = .03
ANGLES = [0., -.6, .6, -1., 1.]
SPEEDS = [.06, .12, .18]


@torch.jit.script
def projected_allocation(matrix, offset, desired, previous):
    """Same 12 projected-gradient steps, scripted to reduce Python dispatch cost."""
    action = previous
    lipschitz = matrix.square().sum((1, 2))+.0022
    for _ in range(12):
        residual = (matrix@action[..., None]).squeeze(-1)+offset-desired
        gradient = (matrix.transpose(1, 2)@residual[..., None]).squeeze(-1)
        gradient = gradient+.002*(action-previous)+.0002*action
        action = torch.clamp(action-gradient/lipschitz[:, None], 0., 1.)
    return action


def worlds(seed, repeats=1, shift="id", oracle=False):
    c = Config()
    tasks = [(angle, speed, timing) for _ in range(repeats) for angle in ANGLES
             for speed in SPEEDS for timing in ([1] if oracle else range(3))]
    n = len(tasks)
    w = select_worlds(make_worlds(seed, (n+3)//4, config=c), list(range(n)))
    rng = np.random.default_rng(seed+7)
    t = torch.arange(len(w["target"]))*c.dt
    w["available"][:] = 1.
    w["target"][:] = 0.
    w["speed"][:] = .12
    w["event"], w["family"] = [], []
    for j, (angle, speed, timing) in enumerate(tasks):
        heading_time = float(rng.uniform(1.15, 1.35))
        speed_time = heading_time + [-.5, 0., .7][timing]
        w["target"][t >= heading_time, j] = angle
        w["speed"][t >= speed_time, j] = speed
        w["event"].append(max(heading_time, speed_time))
        w["family"].append(["speed_first", "simultaneous", "heading_first"][timing])
        if not oracle and rng.random() < .25:
            w["available"][(t >= 2.8) & (t < 4.2), j, int(rng.integers(6))] = 0.
    if shift in ("friction", "combined"):
        w["friction"] = torch.tensor(rng.uniform(.25, .4, (n, 6)), dtype=torch.float32)
    if shift in ("servo", "combined"):
        w["motor_tau"] = torch.tensor(rng.uniform(.065, .09, (n, 6)), dtype=torch.float32)
    if shift in ("contact", "combined"):
        for j in range(n):
            leg = int(rng.integers(6))
            w["available"][(t >= 2.5) & (t < 4.5), j, leg] = 0.
    w.update(ids=[f"coord_{seed}_{shift}_{j:03d}" for j in range(n)], seed=seed,
             shift=shift, tasks=tasks, config=c.__dict__, ood=shift != "id")
    return w


def subset(w, index):
    out = select_worlds(w, index)
    out["tasks"] = [w["tasks"][j] for j in index]
    return out


class LocalCA(nn.Module):
    """Ordinary center/amplitude policy, with exactly the same feasible action set."""
    def __init__(self, central=False):
        super().__init__()
        self.central = central
        self.net = (nn.Sequential(nn.Linear(49, 12), nn.Tanh(), nn.Linear(12, 12)) if central else
                    nn.Sequential(nn.Linear(15, 10), nn.Tanh(), nn.Linear(10, 2)))
        self.state = None

    def reset(self, n):
        self.state = torch.zeros(n, 6, 2)

    def detach(self):
        self.state = self.state.detach()

    def forward(self, obs):
        g, local = obs
        n = len(g)
        if self.central:
            x = torch.cat([g, local.flatten(1), self.state.flatten(1)], -1)
            values = torch.sigmoid(self.net(x)).reshape(n, 6, 2)
        else:
            side = torch.tensor([1., 1., 1., -1., -1., -1.])[None, :, None].expand(n, -1, -1)
            x = torch.cat([g[:, None].expand(-1, 6, -1), local, self.state, side], -1)
            values = torch.sigmoid(self.net(x))
        center = -BASE*values[..., 0]
        amplitude = BASE+center+.04*values[..., 1]
        self.state = values
        self.activity = values  # equivalent S/P coordinates, for common diagnostics
        return center+amplitude*local[..., 4]


class Allocation(nn.Module):
    """Nominal-model box-constrained quadratic contact allocation (12 PG steps).

    Four tuned outer gains; no true per-world mass, friction or actuator constants.
    Linear longitudinal foot-servo/force model; the actual simulator remains nonlinear.
    """
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor([1., 1., 1., -1.]))
        self.y = torch.tensor([.12, .12, .12, -.12, -.12, -.12])

    def reset(self, n):
        self.state = torch.full((n, 6, 2), .5)
        self.integral = torch.zeros(n)

    def detach(self):
        self.state, self.integral = self.state.detach(), self.integral.detach()

    def forward(self, obs):
        g, local = obs
        kv, kp, kd, ki = torch.nn.functional.softplus(self.raw)
        self.integral = torch.clamp(self.integral+.02*g[:, 6]*.2, -.2, .2)
        fx = 2.*(kv*g[:, 6]*.2+ki*self.integral)+.3*g[:, 2]*.2
        torque = .035*(kp*g[:, 0]-kd*g[:, 4])+.01*g[:, 4]
        desired = torch.stack([fx/19.62, torque/(19.62*.12)], -1)
        cosine, contact = local[..., 4], local[..., 2]
        q = local[..., 0]*.06
        foot_v = .2*g[:, 2, None]-g[:, 4, None]*self.y
        f0 = -contact*12.*(foot_v+(BASE*cosine-q)/.045)
        coeff = torch.stack([contact*12.*BASE*(1+cosine)/.045,
                             -contact*12.*.04*cosine/.045], -1)
        force_map = coeff.flatten(1)/19.62
        torque_map = (-self.y[None, :, None]*coeff).flatten(1)/(19.62*.12)
        matrix = torch.stack([force_map, torque_map], 1)
        offset = torch.stack([f0.sum(1)/19.62, (-self.y*f0).sum(1)/(19.62*.12)], -1)
        previous = self.state.flatten(1)
        action = projected_allocation(matrix, offset, desired, previous)
        self.state = action.reshape(-1, 6, 2)
        self.activity = self.state
        return decode(BASE, self.state[..., 0], self.state[..., 1], cosine, Config())


class TrajectoryOracle(nn.Module):
    """Privileged future-aware offline action trajectory; not an online baseline."""
    def __init__(self, n, knots=31):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(knots, n, 6, 2))
        self.knots = knots

    def reset(self, n):
        self.step = 0

    def detach(self):
        pass

    def forward(self, obs):
        position = self.step*(self.knots-1)/299
        k = min(int(position), self.knots-2)
        fraction = position-k
        a = torch.sigmoid((1-fraction)*self.logits[k]+fraction*self.logits[k+1])
        self.step += 1
        self.activity = a
        return decode(BASE, a[..., 0], a[..., 1], obs[1][..., 4], Config())


def build(kind, seed=0):
    torch.manual_seed(seed)
    if kind in ("roles", "generic"):
        model = NeuralPolicy("roles_only" if kind == "roles" else "generic_roles")
        model.base_logit.requires_grad_(False)  # B=.03 for every method, no learned domain
        return model
    if kind == "allocation":
        return Allocation()
    return LocalCA(central=kind == "central")


def rollout(model, w, objective="normalized", backward=False, collect=False, chunk=50):
    c = Config()
    plant = Plant(w, c)
    model.reset(len(w["ids"]))
    records = {k: [] for k in ("body", "q", "action", "activity", "error", "speed_error", "slip_power", "servo_work", "force")}
    total, partial = 0., 0.
    steps = len(w["target"])
    for i in range(steps):
        action = model(plant.observe(i))
        delta = action-plant.previous
        mechanical = plant.step(action, i)
        error = torch.atan2(torch.sin(w["target"][i]-plant.body[:, 2]), torch.cos(w["target"][i]-plant.body[:, 2]))
        speed_error = plant.body[:, 3]-w["speed"][i]
        heading_cost = 2*(1-error.cos())
        if objective == "legacy":
            tracking = heading_cost+8*speed_error.square()+2*plant.body[:, 4].square()
        else:
            tracking = heading_cost/.15**2+speed_error.square()/.03**2+plant.body[:, 4].square()/.03**2
        loss = (tracking+.002*mechanical["servo_work"]+.002*mechanical["slip_power"]
                +.02*(delta/c.dt).square().mean(-1)).mean()/steps
        total += float(loss.detach())
        if backward:
            partial = partial+loss
            if (i+1) % chunk == 0 or i+1 == steps:
                partial.backward()
                partial = 0.
                plant.detach()
                model.detach()
        if collect:
            values = dict(body=plant.body, q=plant.q, action=action, activity=model.activity,
                error=error, speed_error=speed_error, slip_power=mechanical["slip_power"],
                servo_work=mechanical["servo_work"], force=plant.force)
            for key, value in values.items():
                records[key].append(value.detach().numpy().copy())
    return total, {key: np.asarray(value) for key, value in records.items()} if collect else None


def metrics(trace, w):
    rows = []
    for j, sid in enumerate(w["ids"]):
        late = slice(225, None)  # final 1.5 s; transitions also reported over entire episode
        heading = float(np.abs(trace["error"][late, j]).mean())
        speed = float(np.abs(trace["speed_error"][late, j]).mean())
        rows.append(dict(scenario_id=sid, family=w["family"][j], angle=w["tasks"][j][0],
            demand_speed=w["tasks"][j][1], heading_late=heading, speed_late=speed,
            joint_pass=bool(heading <= .15 and speed <= .03),
            heading_all=float(np.abs(trace["error"][:, j]).mean()),
            speed_all=float(np.abs(trace["speed_error"][:, j]).mean()),
            achieved_late=float(trace["body"][late, j, 3].mean()),
            work_J=float(trace["servo_work"][:, j].sum()*.02),
            slip_J=float(trace["slip_power"][:, j].sum()*.02),
            progress_m=float((trace["body"][:, j, 3]*np.cos(trace["error"][:, j])).sum()*.02)))
    return rows
