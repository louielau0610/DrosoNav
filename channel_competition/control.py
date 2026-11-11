"""Post-policy action cancellation and supplementary feedback restoration.

Bluebell -> descending drive -> chief is a topology hypothesis, not a measured
physiological equation. Two motor pools are robot common/differential wheel
targets. No anatomical recurrence, motor-muscle map or time constants assumed.
"""
from dataclasses import dataclass, asdict
import numpy as np
from common.go2w.navigation import DT
from common.go2w.target_adapter import BoundedTargetAdapter
from common.go2w.geometry import SIDE, RADIUS, HALF_TRACK, MAP


@dataclass
class HandoffParameters:
    cancel_gain: float = .6
    sensory_gain: float = .35
    gate_strength: float = .8
    cancel_tau: float = .08
    gate_tau: float = .12
    allocation_gain: float = .7


class HandoffAdapter(BoundedTargetAdapter):
    methods = ('none', 'fixed', 'motor', 'sensory', 'independent', 'coupled',
               'static', 'sequencer', 'allocate')

    def __init__(self, method, parameters=None):
        super().__init__()
        if method not in self.methods:
            raise ValueError(method)
        self.method, self.p = method, parameters or HandoffParameters()
        p = self.p
        if not np.isfinite(list(asdict(p).values())).all() or not (0 <= p.cancel_gain <= 1 and
                0 <= p.gate_strength <= 1 and p.sensory_gain >= 0 and
                p.cancel_tau > 0 and p.gate_tau > 0 and p.allocation_gain >= 0):
            raise ValueError('Invalid handoff parameters')
        self.cancel = np.zeros(2)
        self.gate = np.zeros(2)
        self.latch = np.zeros(2, dtype=bool)
        self.link_enabled = True  # experimental branch intervention, enabled in deployment
        self.inputs = None
        self.signals = {}

    def prepare(self, desired, measured, packet):
        # Only current tracker intent, delayed encoder/IMU/localization. The
        # same-tick nominal motor target is obtained in apply(), after infer().
        desired, measured = np.asarray(desired, float), np.asarray(measured, float)
        wheel = np.asarray(packet['dq'][12:], float)
        if desired.shape != (2,) or measured.shape != (2,) or wheel.shape != (4,) or not np.isfinite(np.r_[desired,measured,wheel]).all():
            raise ValueError('Invalid causal handoff inputs')
        self.inputs = desired.copy(), measured.copy(), wheel.copy()

    def apply(self, nominal_q, nominal_v):
        if self.inputs is None:
            raise RuntimeError('prepare must precede each policy step')
        desired, measured, wheel = self.inputs
        self.inputs = None
        p, method = self.p, self.method
        nominal = np.asarray(nominal_v)[12:]
        pools = np.array([nominal.mean(), nominal@SIDE/4])
        # A positive signal means current motion exceeds the present request
        # along that motion's own direction; no task clock or future intent.
        need = np.clip((np.abs(measured)-np.sign(measured)*desired-np.array([.025,.06]))/
                       np.array([.15,.30]), 0., 1.)
        aligned = (pools*measured > 0).astype(float)
        trigger = need*aligned
        self.cancel += (1-np.exp(-DT/p.cancel_tau))*(trigger-self.cancel)
        self.latch = np.where(trigger > .35, True, np.where(trigger < .10, False, self.latch))
        cancellation = self.cancel.copy()
        if method == 'static': cancellation = trigger
        if method == 'sequencer': cancellation = self.latch.astype(float)
        # Cancellation can never turn a pool into opposite-direction drive.
        motor = -p.cancel_gain*cancellation*pools*aligned
        if method in ('none','fixed','sensory','allocate'): motor[:] = 0.
        drive = pools+motor
        gate_source = pools if method in ('independent','sensory') or (method=='coupled' and not self.link_enabled) else drive
        activity = np.abs(gate_source)/np.array([4.,3.])
        equilibrium = activity/(1+activity)
        self.gate += (1-np.exp(-(1+activity)*DT/p.gate_tau))*(equilibrium-self.gate)
        gate_state = equilibrium if method == 'static' else self.gate
        # Project encoder/body mismatch onto the same two branches; wheel
        # pattern orthogonal to common/differential remains ungated.
        prediction = (measured[0]+SIDE*HALF_TRACK*measured[1])/RADIUS
        mismatch = np.clip(wheel-prediction,-6.,6.)
        sensory = -p.sensory_gain*mismatch
        sensory_pools = np.array([sensory.mean(),sensory@SIDE/4])
        gain = 1-p.gate_strength*gate_state
        if method in ('none','fixed','motor','allocate'): gain[:] = 1.
        sensory_applied = sensory+(gain[0]-1)*sensory_pools[0]+(gain[1]-1)*sensory_pools[1]*SIDE
        motor_request = motor[0]+motor[1]*SIDE
        request = motor_request+sensory_applied
        if method == 'allocate':
            # Ordinary least-squares allocation: share exactly the same error,
            # wheel feedback and bounded post-policy action authority.
            matrix = np.diag([1/.2,1/.4])@MAP
            target = np.diag([1/.2,1/.4])@(p.allocation_gain*(desired-measured))
            hessian = matrix.T@matrix+.02*np.eye(4)
            rhs = matrix.T@target+.02*sensory
            low, high = self.next_wheel_bounds()
            request = self.wheel.copy()
            step = 1/np.linalg.eigvalsh(hessian).max()
            for _ in range(160):
                nxt = np.clip(request-step*(hessian@request-rhs),low,high)
                if np.max(np.abs(nxt-request)) < 1e-9:
                    request = nxt
                    break
                request = nxt
        if method == 'none': request = np.zeros(4)
        self.request(wheel=request)
        q,v = super().apply(nominal_q,nominal_v)
        self.signals = dict(link_enabled=float(self.link_enabled),nominal_pools=pools.copy(),need=need.copy(),trigger=trigger.copy(),
            cancel=self.cancel.copy(),motor= motor.copy(),drive=drive.copy(),gate_source=gate_source.copy(),
            gate_state=self.gate.copy(),sensory_gain=gain.copy(),sensory=sensory.copy(),
            sensory_applied=sensory_applied.copy(),motor_request=motor_request.copy(),
            request=request.copy(),applied=self.wheel.copy(),
            realized_pool_change=np.array([self.wheel.mean(),self.wheel@SIDE/4]))
        return q,v

    def state(self):
        return np.r_[self.cancel,self.gate,self.latch.astype(float),self.wheel]

    def metadata(self):
        return dict(**super().metadata(),method=self.method,parameters=asdict(self.p),
            biological_evidence='channel_competition/evidence/paths.json: observed Bluebell -> DNg97/100 -> chief paths',
            hypothesis='cancel selected nominal motor pools; reduced drive releases supplementary sensory inhibition',
            engineering='common/differential projection, trigger, signs, all gains/time constants/readout; not fly physiology',
            ownership='bounded modification of SAME-TICK nominal wheel velocity targets; legs and policy inputs unchanged',
            scope_limitation='offset limits can prevent complete action cancellation; no full gait switch or motor torque authority claim',
            neural_states=4 if self.method in ('coupled','independent') else None,
            shared_information='current tracker demand, estimated body twist, delayed wheel encoders, same-tick raw policy targets',
            truth_inputs=False)
