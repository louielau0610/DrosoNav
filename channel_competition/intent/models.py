"""Constrained rate networks and ordinary controls on shared passage identities.

Independent implementation inspired by Lanz et al. (Nature, 2026), equations
1--6; the geometric graph, learned gates and training objective are engineering
extensions. No author source code is copied. See DESIGN.md for the equations.
"""
import math
import numpy as np
import torch
from torch import nn


FEATURES = ("utility", "confidence", "conflict", "unknown", "deviation",
            "goal_support", "nominal_clearance", "uncertainty")
UNITS = 12


def bounded(raw, low, high):
    return low + (high-low)*torch.sigmoid(raw)


def inverse(value, low, high):
    fraction = (value-low)/(high-low)
    return math.log(fraction/(1-fraction))


class RateMemory(nn.Module):
    """Two excitatory populations, second-order synapses, one inhibitory pool.

    `single` is a separately trainable, gated self-recurrent population.
    The other variants change one mechanism and are retrained independently.
    Inputs [batch, hypotheses, features]; graph distances [batch, N, N].
    No feasibility mask clears the memory, except in the explicit bound-gates
    ablation. Time is in seconds, not sequence indices.
    """
    def __init__(self, variant="split", units=UNITS):
        super().__init__()
        self.variant, self.units = variant, units
        self.encoder = nn.Linear(len(FEATURES), 1)
        self.gate = nn.Linear(len(FEATURES)+2, 1)
        with torch.no_grad():
            self.encoder.weight.zero_(); self.encoder.bias.fill_(0.)
            self.encoder.weight[0, 0] = 2.
            self.encoder.weight[0, 2] = -3.
            self.encoder.weight[0, 5] = 1.
            self.gate.weight.zero_(); self.gate.bias.fill_(-1.)
            self.gate.weight[0, 0] = -2.
            self.gate.weight[0, 2] = 4.
            self.gate.weight[0, 4] = 1.
        specs = dict(recurrence=(2.2, .5, 4.), inhibition=(.8, .2, 2.),
                     input_gain=(1.4, .2, 4.), gate_gain=(3., .5, 6.),
                     width=(.35, .12, .9), slow=(.8, .3, 3.),
                     fast_gap=(4., 1., 10.), membrane=(.1, .06, .2),
                     read_mix=(.6, .05, .95), read_scale=(8., 1., 20.))
        self.bounds = {k: (lo, hi) for k, (_, lo, hi) in specs.items()}
        self.raw = nn.ParameterDict({k: nn.Parameter(torch.tensor(inverse(v, lo, hi)))
                                     for k, (v, lo, hi) in specs.items()})

    def values(self):
        return {k: bounded(v, *self.bounds[k]) for k, v in self.raw.items()}

    def initial(self, batch, device=None):
        # r, fast synaptic stage, slow synaptic stage, for H/P/I.
        n = self.units
        return torch.zeros(batch, 3, 2*n+1, device=device)

    def step(self, features, state, distance, dt=.1, valid=None):
        n = self.units
        if valid is None:
            valid = torch.ones_like(features[..., 0])
        p = self.values()
        weights = torch.exp(-distance.square()/(2*p["width"].square()))
        weights = weights*valid[:, None, :]*valid[:, :, None]
        weights = weights/weights.sum(-1, keepdim=True).clamp_min(1e-6)
        confidence = features[..., 1].clamp(0, 1)
        drive = confidence*torch.sigmoid(self.encoder(features).squeeze(-1))*valid
        slow = p["slow"]
        fast = slow+p["fast_gap"]
        if self.variant == "no_slow":
            slow = fast
        rates = torch.cat([fast.expand(n), slow.expand(n), fast.expand(1)])
        gate = None
        count = max(1, math.ceil(dt/.02))
        h = dt/count
        for _ in range(count):
            r, rise, synapse = state.unbind(1)
            rh, rp, ri = r[:, :n], r[:, n:2*n], r[:, -1:]
            sh, sp, si = synapse[:, :n], synapse[:, n:2*n], synapse[:, -1:]
            gate_confidence = confidence
            if self.variant == "task_gate":
                # A known task change is a different evidence source from a
                # missing obstacle observation. No state reset is performed.
                gate_confidence = torch.maximum(confidence, features[..., 5].abs().clamp(0, 1))
            gate = gate_confidence*torch.sigmoid(self.gate(torch.cat(
                [features, sh[..., None], sp[..., None]], -1)).squeeze(-1))
            if self.variant == "no_gate":
                gate = torch.zeros_like(gate)
            if self.variant == "bound_gates":
                # Deliberately conflate absence of action permission and release.
                gate = torch.maximum(gate, features[..., 3])
            recurrence = p["recurrence"] if self.variant != "no_recurrence" else 0.
            exc_h = torch.bmm(weights, sp[..., None]).squeeze(-1)
            exc_p = torch.bmm(weights, sh[..., None]).squeeze(-1)
            target_h = recurrence*exc_h-p["inhibition"]*si-p["gate_gain"]*gate
            target_p = p["input_gain"]*drive+recurrence*exc_p-p["inhibition"]*si
            if self.variant == "single":
                target_p = (p["input_gain"]*drive+recurrence*torch.bmm(
                    weights, sp[..., None]).squeeze(-1)-p["inhibition"]*si-p["gate_gain"]*gate)
                target_h = torch.zeros_like(target_h)
            target_i = .5*(rh.sum(-1, keepdim=True)+rp.sum(-1, keepdim=True))
            if self.variant == "single":
                target_i = rp.sum(-1, keepdim=True)
            target = torch.cat([target_h.clamp(0, 1)*valid,
                                target_p.clamp(0, 1)*valid, target_i], -1)
            # Positive cascade is algebraically the original second-order filter.
            # All stages use the OLD state, so this is explicit Euler, not an
            # accidental sequential-in-place integration scheme.
            new_r = r+h/p["membrane"]*(target-r)
            new_rise = rise+h*25.*(r-rise)
            new_synapse = synapse+h*rates*(rise-synapse)
            state = torch.stack([new_r, new_rise, new_synapse], 1)
        rh, rp = state[:, 0, :n], state[:, 0, n:2*n]
        memory = p["read_mix"]*rh+(1-p["read_mix"])*rp
        if self.variant == "single":
            memory = rp
        logits = (p["read_scale"]*memory).masked_fill(valid == 0, -1e4)
        return logits, state, {"release": gate, "memory": memory,
                               "H": rh, "P": rp, "inhibition": state[:, 0, -1]}

    def budget(self):
        active = self.units+1 if self.variant == "single" else 2*self.units+1
        allocated = 3*(2*self.units+1)
        return dict(trainable_parameters=sum(v.numel() for v in self.parameters()),
                    activity_scalars=active, dynamic_scalars=3*active,
                    allocated_state_bytes=4*allocated, allocated_dynamic_scalars=allocated,
                    unused_H_states=self.units*3 if self.variant == "single" else 0)


class GRUMemory(nn.Module):
    """Shared two-state GRU per hypothesis, with symmetric population context.

    24 recurrent activities match the split model's 24 excitatory activities;
    total dynamic state and parameters are deliberately NOT claimed matched.
    """
    def __init__(self, units=UNITS, geometry_context=False):
        super().__init__()
        self.units = units
        self.geometry_context = geometry_context
        if geometry_context:
            self.raw_width = nn.Parameter(torch.tensor(inverse(.35, .12, .9)))
        self.cell = nn.GRUCell(len(FEATURES)+3, 2)
        self.readout = nn.Linear(2, 1)

    def initial(self, batch, device=None):
        return torch.zeros(batch, self.units, 2, device=device)

    def step(self, features, state, distance, dt=.1, valid=None):
        context = state.mean(1, keepdim=True).expand_as(state)
        if self.geometry_context:
            width = bounded(self.raw_width, .12, .9)
            weights = torch.exp(-distance.square()/(2*width.square()))
            if valid is not None:
                weights = weights*valid[:, None, :]
            weights = weights/weights.sum(-1, keepdim=True).clamp_min(1e-6)
            context = torch.bmm(weights, state)
        time = torch.full_like(features[..., :1], dt)
        inp = torch.cat([features, context, time], -1)
        state = self.cell(inp.flatten(0, 1), state.flatten(0, 1)).reshape_as(state)
        logits = self.readout(state).squeeze(-1)
        if valid is not None:
            logits = logits.masked_fill(valid == 0, -1e4)
        return logits, state, {"memory": logits, "release": torch.zeros_like(logits),
                               "H": state[..., 0], "P": state[..., 1]}

    def budget(self):
        return dict(trainable_parameters=sum(v.numel() for v in self.parameters()),
                    activity_scalars=2*self.units, dynamic_scalars=2*self.units,
                    allocated_state_bytes=4*2*self.units)


class OrdinaryMemory:
    """Variance-adaptive switching margin and leaky contrary-evidence integral.

    This is our ordinary control, not a reproduction of unavailable SSRM code.
    Risk affects action immediately in the shared selector, independently of
    this memory. All parameters are tuned on the same development sequences.
    """
    def __init__(self, parameters=None, legacy=False, task_evidence=False):
        self.p = parameters or dict(tau=.3, margin=.25, fluctuation=.5,
                                   trend=.2, evidence=.35, risk=2.)
        self.legacy = legacy
        self.task_evidence = task_evidence
        self.current = None

    def step(self, features, dt=.1):
        f = np.asarray(features)
        utility = f[..., 0]+f[..., 5]-self.p["risk"]*f[..., 2]
        confidence = f[..., 1]
        if self.task_evidence:
            confidence = np.maximum(confidence, abs(f[..., 5]))
        batch, n = utility.shape
        if self.current is None:
            self.current = np.argmax(utility, axis=1)
            self.mean, self.variance = utility.copy(), np.zeros_like(utility)
            self.evidence = np.zeros_like(utility)
        rows = np.arange(batch)
        previous = self.mean.copy()
        blend = 1-np.exp(-dt/self.p["tau"])
        self.mean += blend*confidence*(utility-self.mean)
        self.variance += blend*confidence*((utility-previous)**2-self.variance)
        if self.legacy:
            best = np.argmax(utility, axis=1)
            switch = utility[rows, best] > utility[rows, self.current]+self.p["margin"]
            # Historical route retention is tied to feasibility.
            switch |= (f[rows, self.current, 2]+f[rows, self.current, 3]) > .5
        else:
            advantage = utility-utility[rows, self.current, None]
            trustworthy = np.minimum(confidence, confidence[rows, self.current, None])
            self.evidence = np.maximum(0., self.evidence+dt*(trustworthy*advantage-
                                                   self.evidence/self.p["evidence"]))
            deterioration = np.maximum(0., (previous-self.mean)[rows, self.current, None]/dt)
            margin = np.maximum(.03, self.p["margin"]+self.p["fluctuation"]*
                                np.sqrt(self.variance)-self.p["trend"]*deterioration)
            score = self.evidence-margin
            best = np.argmax(score, axis=1)
            switch = score[rows, best] > 0
        self.current[switch] = best[switch]
        self.evidence[switch] = 0.
        logits = np.full_like(utility, -4.)
        logits[rows, self.current] = 4.
        return logits, dict(memory=logits, release=switch.astype(float),
                            evidence=self.evidence.copy())


def select_checked(logits, checks, costs=None):
    """Memory readout and execution selection are distinct, with no averaging.

    checks: 1 executable, 0 unknown, -1 explicit conflict. -1 selected index
    means no checked candidate: caller must invoke its common recovery check.
    This function neither resets memory nor certifies an unchecked stop.
    """
    score = np.asarray(logits)
    checks = np.asarray(checks)
    memory = np.argmax(score, axis=-1)
    allowed = checks == 1
    ranking = score.copy()
    if costs is not None:
        ranking = ranking-np.asarray(costs)
    action = np.argmax(np.where(allowed, ranking, -np.inf), axis=-1)
    action = np.where(allowed.any(-1), action, -1)
    rows = np.arange(len(memory))
    reason = np.where(checks[rows, memory] == 1, "none",
                      np.where(checks[rows, memory] == 0, "unknown", "conflict"))
    return memory, action, reason
