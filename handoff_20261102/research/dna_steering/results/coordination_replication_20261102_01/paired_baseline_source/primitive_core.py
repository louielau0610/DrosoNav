"""Neural motor-primitive coordination in a reduced planar six-foot robot.

Synthetic mechanics: horizontal rigid body, six longitudinal foot servos, prescribed
tripod lift schedule, dissipative tangential contact. No balance/height simulation.
No target-dependent classical controller is embedded in a neural policy.
"""
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch import nn

VERSION = "primitive-recruitment-v2.2"
LEG_X = [.16, 0., -.16, .16, 0., -.16]
LEG_Y = [.12, .12, .12, -.12, -.12, -.12]
PHASE = [0., np.pi, 0., np.pi, 0., np.pi]
FAMILIES = ["turn_cruise", "turn_slow", "reversal", "contact_loss"]


@dataclass
class Config:
    dt: float = .02
    duration: float = 6.
    amplitude: float = .06
    extension: float = .04
    motor_speed: float = 1.5
    drag: float = .3
    yaw_drag: float = .01


def make_worlds(seed, per_family=6, ood=False, config=None):
    """Task/physics parameters are explicit engineering choices, not fly measurements."""
    c = config or Config()
    rng = np.random.default_rng(seed)
    n = per_family*4
    t = np.arange(round(c.duration/c.dt))*c.dt
    target = np.zeros((len(t), n), dtype=np.float32)
    speed = np.zeros_like(target)
    available = np.ones((len(t), n, 6), dtype=np.float32)
    family = np.repeat(FAMILIES, per_family)
    event = rng.uniform(1., 1.4, n)
    for j, f in enumerate(family):
        direction = 1 if j % 2 == 0 else -1
        angle = direction*rng.uniform(.4, 1.2)
        speed[:, j] = rng.uniform(.10, .19)
        target[t >= event[j], j] = angle
        if f == "turn_slow":
            speed[t >= event[j], j] *= .35
        if f == "reversal":
            target[t >= 3.6, j] = -.6*angle
        if f == "contact_loss":
            leg = int(rng.integers(6))
            available[(t >= 2.5) & (t < 4.5), j, leg] = 0.
            if ood:
                available[(t >= 2.5) & (t < 4.5), j, (leg+2) % 6] = 0.
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32)
    w = {"target": tensor(target), "speed": tensor(speed), "available": tensor(available),
         "mass": tensor(rng.uniform(1.8, 2.2, n) if not ood else rng.uniform(2.4, 2.8, n)),
         "inertia": tensor(rng.uniform(.03, .04, n) if not ood else rng.uniform(.045, .055, n)),
         "friction": tensor(rng.uniform(.45, .75, (n, 6)) if not ood else rng.uniform(.25, .55, (n, 6))),
         "stiffness": tensor(rng.uniform(9., 15., (n, 6))),
         "motor_tau": tensor(rng.uniform(.035, .055, (n, 6)) if not ood else rng.uniform(.06, .09, (n, 6))),
         "frequency": tensor(rng.uniform(1.3, 1.7, n)),
         "phase0": tensor(rng.uniform(0., 2*np.pi, n)),
         "noise": tensor(rng.normal(0., 1., (len(t), n, 3))),
         "ids": [f"primitive_{seed}_{j:03d}" for j in range(n)], "family": family.tolist(),
         "seed": seed, "ood": ood, "config": asdict(c), "event": event.tolist()}
    return w


def select_worlds(w, index):
    n = len(w["ids"])
    result = {}
    for key, value in w.items():
        if isinstance(value, torch.Tensor):
            result[key] = value[:, index] if key in ("target", "speed", "available", "noise") else value[index]
        elif key in ("ids", "family", "event"):
            result[key] = [value[i] for i in index]
        else:
            result[key] = value
    return result


class Plant:
    def __init__(self, w, c):
        self.w, self.c = w, c
        n = len(w["ids"])
        self.body = torch.zeros(n, 6)  # world x/y, heading, body vx/vy, yaw rate
        self.q = torch.zeros(n, 6)
        self.slip = torch.zeros(n, 6)
        self.force = torch.zeros(n, 6, 2)
        self.previous = torch.zeros(n, 6)
        self.x, self.y = torch.tensor(LEG_X), torch.tensor(LEG_Y)

    def geometry(self, i):
        phase = self.w["phase0"][:, None]+torch.tensor(PHASE)+2*torch.pi*self.w["frequency"][:, None]*(i*self.c.dt)
        # Lift/stance phase is known to the low-level oscillator. Availability models
        # missing footholds and is observed only when a foot attempts contact.
        stance = (torch.sin(phase) >= 0).float()
        contact = stance*self.w["available"][i]
        return phase, contact

    def observe(self, i):
        phase, contact = self.geometry(i)
        b, w = self.body, self.w
        error = w["target"][i]-b[:, 2]+.002*w["noise"][i, :, 0]
        vx = b[:, 3]+.003*w["noise"][i, :, 1]
        omega = b[:, 5]+.01*w["noise"][i, :, 2]
        global_obs = torch.stack([torch.sin(error), torch.cos(error), vx/.2,
            b[:, 4]/.2, omega, w["speed"][i]/.2, (w["speed"][i]-vx)/.2], -1)
        local_obs = torch.stack([self.q/.06, self.slip/.4, contact,
                                 torch.sin(phase), torch.cos(phase)], -1)
        return global_obs, local_obs

    def step(self, target, i):
        c, w, b = self.c, self.w, self.body
        _, contact = self.geometry(i)
        dq = c.motor_speed*torch.tanh((target-self.q)/(w["motor_tau"]*c.motor_speed))
        q_next = self.q+c.dt*dq
        foot_vx = b[:, 3, None]-b[:, 5, None]*self.y+dq
        foot_vy = b[:, 4, None]+b[:, 5, None]*(self.x+self.q)
        velocity = torch.stack([foot_vx, foot_vy], -1)
        # Normal loads assume externally maintained body height; no false claim of
        # balance. Lost contacts do not magically redistribute their missing load.
        normal = w["mass"][:, None]*9.81/3
        cap = w["friction"]*normal
        linear = w["stiffness"][..., None]*velocity
        norm = torch.sqrt((linear*linear).sum(-1)+1e-12)
        scale = cap*torch.tanh(norm/cap)/norm
        force = -contact[..., None]*linear*scale[..., None]
        torque = ((self.x+self.q)*force[..., 1]-self.y*force[..., 0]).sum(-1)
        fx, fy = force.sum(1).unbind(-1)
        vx, vy, omega, theta = b[:, 3], b[:, 4], b[:, 5], b[:, 2]
        new_vx = vx+c.dt*((fx-c.drag*vx)/w["mass"]+omega*vy)
        new_vy = vy+c.dt*((fy-c.drag*vy)/w["mass"]-omega*vx)
        new_omega = omega+c.dt*(torque-c.yaw_drag*omega)/w["inertia"]
        self.body = torch.stack([b[:, 0]+c.dt*(vx*theta.cos()-vy*theta.sin()),
            b[:, 1]+c.dt*(vx*theta.sin()+vy*theta.cos()), theta+c.dt*omega,
            new_vx, new_vy, new_omega], -1)
        self.q, self.slip, self.force = q_next, foot_vx, force
        self.previous = target
        return {"slip_power": -(force*velocity).sum((-1, -2)),
                "servo_work": torch.abs(force[..., 0]*dq).sum(-1), "dq": dq}

    def detach(self):
        for key in ("body", "q", "slip", "force", "previous"):
            setattr(self, key, getattr(self, key).detach())


def decode(base, short, extend, phase_cos, c):
    """S reduces anterior endpoint; P extends both endpoints. Same decoder for controls.

The mapped whole-leg gestures are an engineering projection of DNa02/DNg13, not
the cell-specific per-joint anatomy. All task-dependent amplitudes are neural.
"""
    front = base*(1-2*short)+c.extension*extend
    back = -base-c.extension*extend
    return (front+back)/2+(front-back)/2*phase_cos


class NeuralPolicy(nn.Module):
    def __init__(self, kind="recruit", hidden=12, config=None):
        super().__init__()
        self.kind, self.c = kind, config or Config()
        self.common = (nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
                       if kind not in ("roles_only", "generic_roles") else None)
        self.base_logit = nn.Parameter(torch.tensor(0.)) if kind in ("roles_only", "generic_roles") else None
        # Shared cells see 10 local/task/identity features and 2 recurrent rates.
        self.cells = (nn.Sequential(nn.Linear(12, hidden), nn.Tanh(), nn.Linear(hidden, 1))
                      if kind != "central" else None)
        self.central = (nn.Sequential(nn.Linear(37, 8), nn.Tanh(), nn.Linear(8, 12))
                        if kind == "central" else None)
        self.raw_tau = nn.Parameter(torch.tensor(-1.5)) if kind not in ("memoryless", "no_filter", "roles_only", "generic_roles") else None
        self.mix = nn.Parameter(torch.tensor(0.)) if kind == "fixed_mix" else None
        self.state = None
        self.activity = None
        self.intervention = None

    def reset(self, n):
        self.state = torch.zeros(n, 6, 2)

    def detach(self):
        self.state = self.state.detach()

    def forward(self, obs):
        g, l = obs
        n = len(g)
        if self.state is None:
            self.reset(n)
        base = (self.c.amplitude*torch.sigmoid(self.base_logit).expand(n, 1) if self.kind in ("roles_only", "generic_roles") else
                self.c.amplitude*torch.sigmoid(self.common(torch.stack([g[:, 2], g[:, 5], g[:, 6], 1-g[:, 1]], -1))))
        side = torch.tensor([1., 1., 1., -1., -1., -1.])[None, :, None].expand(n, -1, 2)
        role = torch.tensor([-1., 1.])[None, None, :].expand(n, 6, -1)  # S/P forward effect
        direction = -side*role
        expand = lambda x: x[:, None, None].expand(-1, 6, 2)
        loc = l[:, :, None, :].expand(-1, -1, 2, -1)
        if self.kind == "no_local_feedback":
            loc = torch.zeros_like(loc)
        if self.kind == "central":
            target = torch.sigmoid(self.central(torch.cat([g, l.flatten(1)], -1))).reshape(n, 6, 2)
        else:
            aligned = self.kind not in ("generic_local", "generic_roles")
            previous = torch.zeros_like(self.state) if self.kind == "memoryless" else self.state
            features = torch.stack([
                expand(g[:, 0])*(direction if aligned else 1.), expand(g[:, 4])*(direction if aligned else 1.),
                expand(g[:, 6])*(role if aligned else 1.), expand(g[:, 1]),
                loc[..., 1], loc[..., 2], loc[..., 3], loc[..., 4], side, role,
                previous, previous.flip(-1)], -1)
            target = torch.sigmoid(self.cells(features).squeeze(-1))
        alpha = 1. if self.kind in ("memoryless", "no_filter", "roles_only", "generic_roles") else 1-torch.exp(-self.c.dt/(.02+.28*torch.sigmoid(self.raw_tau)))
        self.state = self.state+alpha*(target-self.state)
        short, extend = self.state.unbind(-1)
        if self.kind == "fixed_mix":
            # Couple ipsilateral shortening to contralateral extension with one
            # learned task-independent mixture, while retaining common drive.
            counterpart = torch.tensor([3, 4, 5, 0, 1, 2])
            command = (short+extend[:, counterpart])/2
            weight = torch.sigmoid(self.mix)
            short = weight*command
            extend = (1-weight)*command[:, counterpart]
        if self.intervention == "no_short" or self.kind == "no_short":
            short = torch.zeros_like(short)
        elif self.intervention == "no_extend" or self.kind == "no_extend":
            extend = torch.zeros_like(extend)
        elif self.intervention == "zero_neural":
            base, short, extend = torch.zeros_like(base), torch.zeros_like(short), torch.zeros_like(extend)
        elif self.intervention == "neutral_primitives":
            short, extend = torch.zeros_like(short), torch.zeros_like(extend)
        self.activity = torch.stack([short, extend], -1)
        return decode(base, short, extend, l[..., 4], self.c)


class ClassicalPolicy(nn.Module):
    """Independent tuned speed/heading controller -> symmetric stride amplitudes.

This artificial comparator has no access to latent friction/mass or future targets.
"""
    def __init__(self, config=None):
        super().__init__()
        self.c = config or Config()
        self.raw = nn.Parameter(torch.tensor([0., 0., 0., 0.]))
        self.integral = None
        self.activity = None

    def reset(self, n):
        self.integral = torch.zeros(n)

    def detach(self):
        self.integral = self.integral.detach()

    def forward(self, obs):
        g, l = obs
        kp, kd, kv, ki = torch.nn.functional.softplus(self.raw)
        self.integral = torch.clamp(self.integral+self.c.dt*g[:, 6], -1., 1.)
        common = .025*g[:, 5]+.03*kv*g[:, 6]+.02*ki*self.integral
        turn = .04*(kp*g[:, 0]-kd*g[:, 4])
        side = torch.tensor([1., 1., 1., -1., -1., -1.])
        amplitude = torch.clamp(common[:, None]-side*turn[:, None], 0., .10)
        return amplitude*l[..., 4]


def build(kind, seed=0, config=None):
    torch.manual_seed(seed)
    return ClassicalPolicy(config) if kind == "classical" else NeuralPolicy(kind, config=config)


def rollout(model, w, c=None, backward=False, chunk=50, collect=False):
    c = c or Config()
    plant = Plant(w, c)
    model.reset(len(w["ids"]))
    total = 0.
    loss_chunk = 0.
    records = {key: [] for key in ("body", "q", "action", "activity", "error", "speed_error", "slip_power", "servo_work")}
    steps = len(w["target"])
    for i in range(steps):
        action = model(plant.observe(i))
        delta = action-plant.previous
        mechanical = plant.step(action, i)
        error = torch.atan2(torch.sin(w["target"][i]-plant.body[:, 2]), torch.cos(w["target"][i]-plant.body[:, 2]))
        speed_error = plant.body[:, 3]-w["speed"][i]
        loss = (2*(1-error.cos())+8*speed_error.square()+2*plant.body[:, 4].square()
                +.002*mechanical["servo_work"]+.002*mechanical["slip_power"]
                +.02*(delta/c.dt).square().mean(-1)).mean()/steps
        total += float(loss.detach())
        if backward:
            loss_chunk = loss_chunk+loss
            if (i+1) % chunk == 0 or i+1 == steps:
                loss_chunk.backward()
                loss_chunk = 0.
                plant.detach()
                model.detach()
        if collect:
            values = dict(body=plant.body, q=plant.q, action=action,
                activity=model.activity if model.activity is not None else torch.zeros(len(w["ids"]), 6, 2),
                error=error, speed_error=speed_error, slip_power=mechanical["slip_power"], servo_work=mechanical["servo_work"])
            for key, value in values.items():
                records[key].append(value.detach().numpy().copy())
    return total, {key: np.array(value) for key, value in records.items()} if collect else None
