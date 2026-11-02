"""State-conditioned recruitment candidates; engineering abstractions, not cell fits.

All policies use only the existing five causal observations. Parameters may have
shape (P,) or (P, batch), supporting population optimization without hidden inputs.
"""
import numpy as np
from .controllers import Controller, BOUNDS, INITIAL

VERSION = "recruitment-design-v1"
PID_BOUNDS = BOUNDS["pid"]
# PID backbone, residual gain, velocity anticipation, tau, urgency, self, cross, threshold.
RECRUIT_BOUNDS = PID_BOUNDS + [(0., 8.), (0., 1.), (.02, .4),
                              (0., 3.), (0., .9), (0., .9), (0., 2.)]
RECRUIT_INITIAL = INITIAL["pid"] + [2., .2, .08, 1., .3, .3, .3]
ABLATIONS = {
    "no_urgency": {8: 0.},
    "no_recurrence": {9: 0., 10: 0.},
    "no_competition": {10: 0.},
    "memoryless": {7: .02, 9: 0., 10: 0.},
}
KINDS = ["pid", "bio", "dual", "fixed_residual", "scheduled", "adrc",
         "recruitment", "generic", *ABLATIONS]


def bounds(kind):
    if kind in ("pid", "bio", "dual"):
        return BOUNDS[kind]
    if kind == "adrc":
        # kp, kd, nominal input acceleration, observer bandwidth, disturbance clip.
        return [(1., 40.), (.2, 12.), (2., 8.), (2., 18.), (2., 20.)]
    if kind == "fixed_residual":
        return PID_BOUNDS + [(0., 8.), (0., 1.), (.02, .4)]
    if kind == "scheduled":
        # Shared PID plus scheduled P/D increments, gate bias, e/w/e*w weights, tau.
        return PID_BOUNDS + [(0., 12.), (0., 3.), (-4., 4.),
                             (-4., 4.), (-4., 4.), (-4., 4.), (.02, .4)]
    b = list(RECRUIT_BOUNDS)
    if kind == "generic":
        # Same two rate states and nonlinearities; relax biological sign priors.
        b[6], b[8], b[9], b[10], b[11] = (-1., 1.), (-3., 3.), (-.9, .9), (-.9, .9), (-2., 2.)
    return [v for i, v in enumerate(b) if i not in ABLATIONS.get(kind, {})]


def expand(kind, active):
    """Restore fixed coordinates for retuned ablations; leading axis is parameter."""
    a = np.asarray(active, dtype=float)
    fixed = ABLATIONS.get(kind, {})
    if not fixed:
        return a.copy()
    out = np.empty((12,) + a.shape[1:])
    j = 0
    for i in range(12):
        if i in fixed:
            out[i] = fixed[i]
        else:
            out[i] = a[j]
            j += 1
    return out


def initial(kind):
    if kind in ("pid", "bio", "dual"):
        return np.array(INITIAL[kind])
    if kind == "adrc":
        return np.array([15., 4., 4.167, 8., 10.])
    if kind == "fixed_residual":
        return np.array(INITIAL["pid"] + [2., .2, .08])
    if kind == "scheduled":
        return np.array(INITIAL["pid"] + [2., .2, -1., 1., 0., 0., .08])
    return np.array([v for i, v in enumerate(RECRUIT_INITIAL)
                     if i not in ABLATIONS.get(kind, {})])


def activation(x):
    return np.tanh(np.maximum(x, 0.))


class Recruitment:
    """Bounded bilateral recurrent residual over a common PI/velocity backbone.

`algebraic` is an exact common/differential-coordinate control, not a new fit.
`generic` relaxes parameter constraints but preserves state/parameter counts.
"""
    def __init__(self, kind, parameters, count, config):
        self.kind, self.p, self.c = kind, np.asarray(parameters), config
        self.r = np.zeros((2, count))
        self.common = np.zeros(count)
        self.difference = np.zeros(count)
        self.velocity = np.zeros(count)
        self.integral = np.zeros(count)
        self.last_raw = np.zeros(count)
        self.gate = np.zeros(count)
        self.fast = self.slow = self.right = self.left = np.zeros(count)

    def act(self, obs):
        e, omega, previous = np.arctan2(obs[:, 0], obs[:, 1]), obs[:, 2], obs[:, 3]
        kp, ki, kd, tau_d, kaw = self.p[:5]
        dt = self.c.dt
        self.velocity += -np.expm1(-dt/tau_d)*(omega-self.velocity)
        self.integral += dt*(ki*e+kaw*(previous-self.last_raw))
        self.slow = kp*e+self.integral-kd*self.velocity
        if self.kind == "fixed_residual":
            gain, beta, tau = self.p[5:]
            self.difference += -np.expm1(-dt/tau)*(e-beta*self.velocity-self.difference)
            self.fast = gain*self.difference
        elif self.kind == "scheduled":
            gp, gd, bias, we, ww, wc, tau = self.p[5:]
            value = bias+we*np.abs(e)+ww*np.abs(self.velocity)+wc*e*self.velocity
            target = .5*(1+np.tanh(value/2))
            self.gate += -np.expm1(-dt/tau)*(target-self.gate)
            self.fast = self.gate*(gp*e-gd*self.velocity)
        else:
            gain, beta, tau, urgency, recurrence, competition, threshold = self.p[5:]
            # Heading magnitude is common-mode; signed error and motion set direction.
            self.gate = (1-obs[:, 1])/2
            drive = e-beta*self.velocity
            alpha = 1. if self.kind == "memoryless" else -np.expm1(-dt/tau)
            if self.kind == "algebraic":
                common_input = urgency*self.gate-threshold+(recurrence-competition)*self.common
                differential_input = drive+(recurrence+competition)*self.difference
                positive = activation(common_input+differential_input)
                negative = activation(common_input-differential_input)
                self.common += alpha*((positive+negative)/2-self.common)
                self.difference += alpha*((positive-negative)/2-self.difference)
                self.right, self.left = self.common+self.difference, self.common-self.difference
            else:
                shared = urgency*self.gate-threshold
                # Simultaneous updates: neither side uses the other side's new state.
                targets = np.array([
                    activation(drive+shared+recurrence*self.r[0]-competition*self.r[1]),
                    activation(-drive+shared+recurrence*self.r[1]-competition*self.r[0])])
                self.r += alpha*(targets-self.r)
                self.right, self.left = self.r[0], self.r[1]
            self.fast = gain*(self.right-self.left)
        self.last_raw = self.slow+self.fast
        return self.last_raw.copy()


class ADRC:
    """Linear extended-state observer on measured yaw rate; no latent plant access.

The disturbance state includes drag/model mismatch. Previous issued command is
available; delayed executed command is deliberately unavailable to the observer.
"""
    def __init__(self, parameters, count, config):
        self.p, self.c = np.asarray(parameters), config
        self.rate = np.zeros(count)
        self.disturbance = np.zeros(count)

    def act(self, obs):
        kp, kd, b0, bandwidth, limit = self.p
        innovation = obs[:, 2]-self.rate
        self.rate += self.c.dt*(self.disturbance+b0*obs[:, 3]+2*bandwidth*innovation)
        self.disturbance = np.clip(self.disturbance+self.c.dt*bandwidth**2*innovation, -limit, limit)
        e = np.arctan2(obs[:, 0], obs[:, 1])
        return (kp*e-kd*self.rate-self.disturbance)/b0


def policy(kind, parameters, count, config):
    """Parameters are full coordinates; callers expand active ablation vectors."""
    if kind in ("pid", "bio", "dual"):
        return Controller(kind, parameters, count, config)
    if kind == "adrc":
        return ADRC(parameters, count, config)
    return Recruitment(kind, parameters, count, config)
