"""Leg-role feedback and an identified causal command-response comparator."""
from dataclasses import dataclass

import numpy as np

from active_disturbance.sp_feedback import project_shift


@dataclass
class RoleParameters:
    position_gain: float = .15
    movement_gain: float = .02
    strength: float = .85
    tau: float = .025
    context_gain: float = 4.
    activity_limit: float = .15


@dataclass
class CoordinationParameters:
    mode: str = 'none'
    body_gain: float = 0.
    support_blend: float = 0.


class CommandPredictor:
    """Shared-leg linear FIR: past applied joint commands -> encoder velocity.

    Coefficients are identified from unperturbed development runs. Planned phase
    harmonics represent periodic load; no contact or disturbance truth is used.
    The buffer contains only commands already issued, including corrections.
    """
    def __init__(self, model=None, lags=12):
        self.model = model
        self.history = np.zeros((model['lags'] if model else lags, 4, 3))

    def features(self, phase):
        angle = 2*np.pi*np.asarray(phase)
        return np.column_stack([self.history.transpose(1, 0, 2).reshape(4, -1),
                                np.sin(angle), np.cos(angle), np.sin(2*angle),
                                np.cos(2*angle), np.ones(4)])

    def predict(self, features):
        return ((features-np.asarray(self.model['mean']))/np.asarray(self.model['scale'])) @ np.asarray(self.model['weights'])

    def remember(self, applied_dqref):
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = applied_dqref

    @staticmethod
    def fit(features, velocity, ridge=.002):
        x = np.asarray(features).reshape(-1, np.asarray(features).shape[-1])
        y = np.asarray(velocity).reshape(-1, 3)
        mean, scale = x.mean(0), x.std(0)
        mean[-1], scale[-1] = 0., 1.
        scale[scale < 1e-8] = 1.
        z = (x-mean)/scale
        penalty = np.eye(z.shape[1])*ridge*len(z)
        penalty[-1, -1] = 0.
        weights = np.linalg.solve(z.T@z+penalty, z.T@y)
        model = dict(lags=(x.shape[1]-5)//3, mean=mean.tolist(), scale=scale.tolist(),
                     weights=weights.tolist(), ridge=ridge, samples=len(y),
                     fit_rmse_rad_s=float(np.sqrt(np.mean((z@weights-y)**2))))
        return model


class RoleFeedback:
    methods = ('base', 'fixed', 'predictive', 'scheduled', 'dynamic', 'global', 'shuffled', 'all_gate')

    def __init__(self, method, parameters=None, dt=.01, coordination=None):
        if method not in self.methods:
            raise ValueError(method)
        self.method, self.p, self.dt = method, parameters or RoleParameters(), dt
        self.h = np.zeros(4)
        self.last = {}
        self.coordination=coordination or CoordinationParameters()

    def observe(self, q, dq, phase, intent, predicted_dq, body=None):
        self.q, self.dq = q, dq
        # Engineering role hypothesis: planned swing and explicit local action.
        self.context = (np.asarray(phase) >= .70).astype(float)+intent
        self.predicted_dq = predicted_dq
        self.body=body

    def correct(self, activity, qref, dqref, jacobian, cosine, scale):
        p = self.p
        norm = np.sum(jacobian**2, axis=1)
        position = np.sum(jacobian*(qref-self.q), axis=1)/norm
        expected = self.predicted_dq if self.method == 'predictive' else dqref
        movement = np.sum(jacobian*(expected-self.dq), axis=1)/norm
        context = self.context.copy()
        if self.method == 'global':
            context[:] = np.max(context)
        if self.method == 'shuffled':
            context = context[[2, 3, 0, 1]]
        excitation = p.context_gain*context
        equilibrium = excitation/(1+excitation)
        self.h = equilibrium+(self.h-equilibrium)*np.exp(-(1+excitation)*self.dt/p.tau)
        state = equilibrium if self.method == 'scheduled' else self.h
        gate = np.ones(4) if self.method in ('fixed', 'predictive') else 1-p.strength*state
        shift = p.position_gain*position+p.movement_gain*gate*movement
        if self.method == 'all_gate':
            shift = gate*(p.position_gain*position+p.movement_gain*movement)
        if self.method == 'base':
            shift=np.zeros(4)
        local_shift=shift.copy(); body_shift=np.zeros(4)
        c=self.coordination
        if c.mode!='none':
            contact=self.body[{'phase':'phase_contact','estimated':'contact','kinematic':'encoder_contact'}[c.mode]]
            velocity=self.body[{'phase':'phase_velocity','estimated':'velocity','kinematic':'kinematic_velocity'}[c.mode]]
            body_shift=c.body_gain*contact*(velocity[0]-self.body['desired_speed'])
            shift=(1-c.support_blend*contact)*local_shift+body_shift
        applied = project_shift(activity, shift, cosine, scale, p.activity_limit)
        self.last = dict(gate=gate.copy(), state=self.h.copy(), position=position,
                         movement=movement, shift=shift, increment=applied-activity,
                         local_shift=local_shift,body_shift=body_shift)
        return applied
