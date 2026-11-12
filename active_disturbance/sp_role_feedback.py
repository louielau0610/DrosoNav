"""Leg-role feedback and an identified causal command-response comparator."""
from dataclasses import dataclass

import numpy as np

from active_disturbance.sp_feedback import project_shift
from active_disturbance.sp_allocation import shift_geometry, realize_shift, allocate_shift
from common.sp.sensory import forward_kinematics


@dataclass
class RoleParameters:
    position_gain: float = .15
    movement_gain: float = .02
    strength: float = .85
    tau: float = .025
    context_gain: float = 4.
    activity_limit: float = .15
    direction_speed: float = .05
    release_tau: float = .05


@dataclass
class CoordinationParameters:
    mode: str = 'none'
    body_gain: float = 0.
    support_blend: float = 0.
    allocator: bool = False
    allocation_gain: float = 0.
    support_rule: str = 'contact'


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
    methods = ('base', 'fixed', 'predictive', 'scheduled', 'dynamic', 'filtered', 'error_filtered',
               'channels', 'channels_static', 'channels_filtered', 'channels_asymmetric', 'global', 'shuffled', 'all_gate')

    def __init__(self, method, parameters=None, dt=.01, coordination=None):
        if method not in self.methods:
            raise ValueError(method)
        self.method, self.p, self.dt = method, parameters or RoleParameters(), dt
        self.h = np.zeros(4)
        self.channel_state = np.zeros((4, 2))
        self.movement_state = np.zeros(4)
        self.last = {}
        self.coordination=coordination or CoordinationParameters()
        if self.coordination.support_rule not in ('uniform', 'contact', 'support', 'role'):
            raise ValueError(self.coordination.support_rule)
        if self.coordination.allocator and self.coordination.mode == 'none':
            raise ValueError('Allocation requires an explicit shared sensing mode')

    def observe(self, q, dq, phase, intent, predicted_dq, body=None):
        self.q, self.dq = q, dq
        # Engineering role hypothesis: planned swing and explicit local action.
        self.planned_support = (np.asarray(phase) < .70).astype(float)
        self.context = (np.asarray(phase) >= .70).astype(float)+intent
        self.intent = np.asarray(intent)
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
        rate = 1. if self.method == 'filtered' else 1+excitation
        self.h = equilibrium+(self.h-equilibrium)*np.exp(-rate*self.dt/p.tau)
        state = equilibrium if self.method == 'scheduled' else self.h
        gate = np.ones(4) if self.method in ('fixed', 'predictive', 'error_filtered') else 1-p.strength*state
        channel_gate = np.ones((4, 2))
        if self.method == 'error_filtered':
            self.movement_state += (1-np.exp(-self.dt/p.tau))*(movement-self.movement_state)
            movement = self.movement_state.copy()
        if self.method.startswith('channels'):
            reference = np.sum(jacobian*dqref, axis=1)/norm
            measured = np.sum(jacobian*self.dq, axis=1)/norm
            direction = np.tanh(reference/p.direction_speed)
            excitation = p.context_gain*context[:, None]*np.stack([1+direction, 1-direction], axis=1)/2
            equilibrium = excitation/(1+excitation)
            rate = 1. if self.method == 'channels_filtered' else 1+excitation
            if self.method == 'channels_asymmetric':
                rate = p.tau/np.where(equilibrium > self.channel_state, p.tau, p.release_tau)
            self.channel_state = equilibrium+(self.channel_state-equilibrium)*np.exp(-rate*self.dt/p.tau)
            selected = equilibrium if self.method == 'channels_static' else self.channel_state
            channel_gate = 1-p.strength*selected
            # Apply identical channel encoding/gating to reference and measurement:
            # exact tracking always produces zero correction, including reversals.
            reference_channels = np.maximum(np.stack([reference, -reference], axis=1), 0.)
            measured_channels = np.maximum(np.stack([measured, -measured], axis=1), 0.)
            residual = channel_gate*(reference_channels-measured_channels)
            movement = residual[:, 0]-residual[:, 1]
            gate = np.ones(4)
        shift = p.position_gain*position+p.movement_gain*gate*movement
        if self.method == 'all_gate':
            shift = gate*(p.position_gain*position+p.movement_gain*movement)
        if self.method == 'base':
            shift=np.zeros(4)
        local_shift=shift.copy(); body_shift=np.zeros(4); readout_gain=np.ones(4)
        c=self.coordination
        if c.mode!='none':
            contact=self.body[{'phase':'phase_contact','estimated':'contact','kinematic':'encoder_contact'}[c.mode]]
            velocity=self.body[{'phase':'phase_velocity','estimated':'velocity','kinematic':'kinematic_velocity'}[c.mode]]
            body_shift=c.body_gain*contact*(velocity[0]-self.body['desired_speed'])
            support = np.ones(4) if c.support_rule == 'uniform' else contact.copy()
            if c.support_rule in ('support', 'role'):
                support *= self.planned_support
            if c.support_rule == 'role':
                support *= 1-np.clip(self.intent, 0., 1.)
            # Engineering readout: retain active/swing targets while attenuating
            # local corrections on estimated supporting, non-acting legs.
            readout_gain = 1-c.support_blend*support
            shift=readout_gain*local_shift+body_shift
        allocated = shift.copy(); support_residual = np.zeros(2)
        if c.allocator:
            geometry = shift_geometry(activity, cosine, scale, p.activity_limit)
            allocated, support_residual = allocate_shift(shift, body_shift, contact, norm,
                forward_kinematics(self.q)[:, 1], self.intent, geometry, c.allocation_gain)
            applied = realize_shift(activity, allocated, geometry)
        else:
            applied = project_shift(activity, shift, cosine, scale, p.activity_limit)
        self.last = dict(gate=gate.copy(), state=self.h.copy(), position=position,
                         movement=movement, shift=shift, increment=applied-activity,
                         local_shift=local_shift,body_shift=body_shift,
                         allocated_shift=allocated, support_residual=support_residual,
                         readout_gain=readout_gain)
        self.last['channel_gate'] = channel_gate
        return applied
