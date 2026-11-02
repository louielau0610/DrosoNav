"""Phase 3 interventions and population-batched, exact numpy tuning objective."""
import numpy as np
from .controllers import Controller, BOUNDS, INITIAL, lqr_gain
from .envs import wrap

VERSION = "dna-steering-phase03-v1"
VARIANTS = ["full", "no_fast", "no_slow", "no_competition", "swap"]
# Canonical order: extra fast gain, slow gain, velocity damping, short tau, gap, competition.
BIO_BOUNDS = [(0., 16.), (.1, 16.), (.02, 1.5), (.02, .12), (.02, .48), (0., .8)]


def active_bounds(kind):
    if kind == "no_fast":
        return [BIO_BOUNDS[1], BIO_BOUNDS[2], (.04, .60)]
    if kind == "no_slow":
        return [(.1, 32.), BIO_BOUNDS[2], BIO_BOUNDS[3], BIO_BOUNDS[4]]
    if kind == "no_competition":
        return BIO_BOUNDS[:5]
    return BIO_BOUNDS if kind in VARIANTS else BOUNDS[kind]


def pack(kind, p):
    p = np.asarray(p)
    if kind == "no_fast":
        return np.stack([p[...,1], p[...,2], p[...,3]+p[...,4]], axis=-1)
    if kind == "no_slow":
        return np.stack([p[...,0]+p[...,1], p[...,2], p[...,3], p[...,4]], axis=-1)
    return p[..., :5] if kind == "no_competition" else p.copy()


def unpack(kind, p):
    p = np.asarray(p)
    if kind == "no_fast":
        gs, damping, ts = np.moveaxis(p, -1, 0)
        return np.stack([np.zeros_like(gs), gs, damping, np.full_like(gs,.02), ts-.02, np.zeros_like(gs)], axis=-1)
    if kind == "no_slow":
        gf, damping, tf, gap = np.moveaxis(p, -1, 0)
        return np.stack([gf/2, gf/2, damping, tf, gap, np.zeros_like(gf)], axis=-1)
    if kind == "no_competition":
        return np.concatenate([p, np.zeros(p.shape[:-1]+(1,))], axis=-1)
    return p.copy()


class BioIntervention:
    def __init__(self, variant, parameters, count, config):
        self.variant, self.p, self.c = variant, np.asarray(parameters), config
        self.hf = np.zeros(count)
        self.hs = np.zeros(count)
        self.fast = np.zeros(count)
        self.slow = np.zeros(count)
        self.right = np.zeros(count)
        self.left = np.zeros(count)

    def act(self, obs):
        extra, gs, damping, tf, gap, competition = self.p
        drive = np.arctan2(obs[:,0], obs[:,1]) - damping*obs[:,2]
        self.hf += (1-np.exp(-self.c.dt/tf))*(drive-self.hf)
        self.hs += (1-np.exp(-self.c.dt/(tf+gap)))*(drive-self.hs)
        transient, sustained = self.hf-self.hs, self.hs
        if self.variant == "swap":
            transient, sustained = sustained, transient
        self.fast = (gs+extra)*transient
        self.slow = gs*sustained
        if self.variant == "no_fast":
            self.fast = np.zeros_like(self.fast)
        if self.variant == "no_slow":
            self.slow = np.zeros_like(self.slow)
        if self.variant == "no_competition":
            competition = 0.
        r = np.maximum(self.fast,0) + np.maximum(self.slow,0)
        l = np.maximum(-self.fast,0) + np.maximum(-self.slow,0)
        self.right = np.maximum(r-competition*l,0)
        self.left = np.maximum(l-competition*r,0)
        return self.right-self.left


def policy(kind, parameters, count, config):
    if kind in VARIANTS:
        return BioIntervention(kind, parameters, count, config)
    if kind == "lqr" and np.asarray(parameters).ndim == 2:
        # Gain is installed separately by the batched objective, once per candidate.
        result = Controller("pid", INITIAL["pid"], count, config)
        result.kind = "lqr"
        return result
    return Controller(kind, parameters, count, config)


class PopulationObjective:
    """Identical forward plant/objective to recorded rollout; omits trajectory storage."""
    def __init__(self, kind, worlds, config):
        self.kind, self.w, self.c = kind, worlds, config
        self.cache = {}
        self.history = []

    def __call__(self, candidates):
        x = np.asarray(candidates)
        scalar = x.ndim == 1
        x = x[:,None] if scalar else x
        ps = unpack(self.kind, x.T)
        S, N, T = len(ps), len(self.w["ids"]), len(self.w["t"])
        if S not in self.cache:
            self.cache[S] = {key:np.tile(self.w[key],(1,S)) for key in
                ["target","heading_noise","omega_noise","disturbance","gain_scale","damping_scale"]}
        w, c = self.cache[S], self.c
        theta = np.tile(self.w["initial"],S)
        omega = np.zeros(S*N)
        u = np.zeros(S*N)
        queue = np.zeros((int(max(self.w["delay"]))+1,S*N))
        delay = np.tile(self.w["delay"],S)
        J, b, k = [np.tile(self.w[key],S) for key in ["J","b","k"]]
        index = np.arange(S*N)
        amplitude = np.tile(self.w["amplitude"],S)
        step = np.tile(self.w["family"] == "step",S)
        pol = policy(self.kind, np.repeat(ps.T,N,axis=1), S*N, c)
        if self.kind == "lqr":
            pol.gain = np.repeat(np.array([lqr_gain(p,c) for p in ps]).T,N,axis=1)
        totals = np.zeros((4,S))
        for i in range(T):
            e = wrap(w["target"][i]-theta)
            observed = wrap(e-w["heading_noise"][i])
            obs = np.column_stack([np.sin(observed),np.cos(observed),omega+w["omega_noise"][i],u,np.full(S*N,c.speed)])
            raw = pol.act(obs)
            previous = u
            limited = np.clip(raw,-c.u_max,c.u_max)
            u = u + np.clip(limited-u,-c.slew*c.dt,c.slew*c.dt)
            totals[0] += np.abs(e).reshape(S,N).mean(axis=1)/T
            totals[1] += .01*(u*u).reshape(S,N).mean(axis=1)/T
            if i:
                totals[2] += .001*(((u-previous)/c.dt).reshape(S,N)**2).mean(axis=1)/(T-1)
            totals[3] += .1*(np.maximum(0,-np.sign(amplitude)*e)*step).reshape(S,N).mean(axis=1)/T
            queue[1:] = queue[:-1].copy(); queue[0] = u
            executed = queue[delay,index]
            theta = wrap(theta+c.dt*omega)
            omega += c.dt*((k*w["gain_scale"][i]*executed-b*w["damping_scale"][i]*omega)/J+w["disturbance"][i])
        values = totals.sum(axis=0)
        for p, value in zip(x.T,values):
            self.history.append(dict(evaluation=len(self.history)+1,objective=float(value),active_parameters=p.tolist()))
        return float(values[0]) if scalar else values
