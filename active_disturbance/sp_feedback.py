"""Reference-aware S/P feedback with a selective movement-input gate.

The gate's topology is inspired by chief 9A; all robot dynamics and gains are
engineering choices. No classification of self/external motion is claimed.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class FeedbackParameters:
    position_gain: float = .3
    movement_gain: float = .02
    strength: float = .8
    tau: float = .08
    context_speed: float = 3.
    activity_limit: float = .15


class EncoderStream:
    """Declared synthetic encoder noise and one-control-step delay."""
    def __init__(self, seed, dt=.01, delay_steps=1, q_std=.001, dq_std=.01):
        self.rng = np.random.default_rng(seed+10000)
        self.dt, self.delay_steps = dt, delay_steps
        self.q_std, self.dq_std = q_std, dq_std
        self.queue = deque(maxlen=delay_steps+1)

    def sample(self, q, dq):
        self.queue.append((np.asarray(q)+self.rng.normal(0, self.q_std, (4, 3)),
                           np.asarray(dq)+self.rng.normal(0, self.dq_std, (4, 3))))
        old_q, old_dq = self.queue[0]
        # Same causal constant-velocity extrapolation for every feedback method.
        age = (len(self.queue)-1)*self.dt
        return old_q+age*old_dq, old_dq.copy()


def project_shift(activity, shift, cosine, scale, limit):
    """Minimum-norm fore/aft correction through the shared bounded S/P interface."""
    projection = scale*np.stack([-.03*(1+cosine), .04*cosine], axis=1)
    delta = projection*shift[:, None]/np.sum(projection**2, axis=1)[:, None]
    return np.clip(activity+np.clip(delta, -limit, limit), 0., 1.)


class SelectiveFeedback:
    methods = ('fixed', 'scheduled', 'dynamic', 'all_gate', 'no_context', 'shuffled')

    def __init__(self, method, parameters=None, dt=.01):
        if method not in self.methods:
            raise ValueError(method)
        self.method, self.p, self.dt = method, parameters or FeedbackParameters(), dt
        self.h = np.zeros(4)
        self.last = {}

    def observe(self, q, dq):
        self.q, self.dq = np.asarray(q).copy(), np.asarray(dq).copy()

    def correct(self, activity, qref, dqref, jacobian, cosine, scale):
        p = self.p
        norm = np.sum(jacobian**2, axis=1)
        position = np.sum(jacobian*(qref-self.q), axis=1)/norm
        movement = np.sum(jacobian*(dqref-self.dq), axis=1)/norm
        excitation = np.sqrt(np.mean(dqref**2, axis=1))/p.context_speed
        if self.method == 'no_context':
            excitation = np.zeros(4)
        if self.method == 'shuffled':
            excitation = excitation[[1, 0, 3, 2]]
        equilibrium = excitation/(1+excitation)
        self.h = equilibrium+(self.h-equilibrium)*np.exp(-(1+excitation)*self.dt/p.tau)
        state = equilibrium if self.method == 'scheduled' else self.h
        gate = np.ones(4) if self.method == 'fixed' else 1-p.strength*state
        position_branch = p.position_gain*position
        movement_branch = p.movement_gain*movement
        shift = position_branch+gate*movement_branch
        if self.method == 'all_gate':
            shift = gate*(position_branch+movement_branch)
        applied = project_shift(activity, shift, cosine, scale, p.activity_limit)
        self.last = dict(position=position.copy(), movement=movement.copy(), gate=gate.copy(),
                         state=self.h.copy(), position_branch=position_branch.copy(),
                         movement_branch=movement_branch.copy(), shift=shift.copy(),
                         increment=applied-activity)
        return applied
