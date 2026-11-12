"""Ordinary speed/turn/traction arbitration with shared post-policy authority."""
from dataclasses import dataclass

import numpy as np

from common.allocation import box_quadratic
from common.go2w.geometry import MAP, RADIUS, HALF_TRACK, SIDE
from common.go2w.target_adapter import BoundedTargetAdapter


@dataclass
class ArbitrationParameters:
    tracking_gain: float = .6
    sensory_gain: float = .25
    mismatch_threshold: float = 2.5


class ArbitrationAdapter(BoundedTargetAdapter):
    methods = ('none', 'sum', 'priority', 'hysteresis', 'allocate')

    def __init__(self, method, parameters=None):
        super().__init__()
        if method not in self.methods: raise ValueError(method)
        self.method, self.p = method, parameters or ArbitrationParameters()
        self.latch = np.zeros(4, dtype=bool)
        self.signals = {}
        self.inputs = None

    def prepare(self, desired, measured, packet):
        self.inputs = np.asarray(desired), np.asarray(measured), np.asarray(packet['dq'][12:])

    def apply(self, nominal_q, nominal_v):
        if self.inputs is None: raise RuntimeError('prepare must precede each policy step')
        desired, measured, wheel = self.inputs
        self.inputs = None
        p = self.p
        common = np.full(4, p.tracking_gain*(desired[0]-measured[0])/RADIUS)
        differential = p.tracking_gain*(desired[1]-measured[1])*HALF_TRACK/RADIUS*SIDE
        motion = common+differential
        prediction = (measured[0]+SIDE*HALF_TRACK*measured[1])/RADIUS
        mismatch = np.clip(wheel-prediction, -6., 6.)
        traction = -p.sensory_gain*mismatch
        overspin = (mismatch*wheel > 0) & (np.abs(mismatch) > p.mismatch_threshold)
        self.latch = np.where(overspin, True,
            np.where((np.abs(mismatch) < .5*p.mismatch_threshold) | (mismatch*wheel <= 0), False, self.latch))
        active = self.latch if self.method == 'hysteresis' else overspin
        opposed = (motion*traction < 0) & (np.abs(motion) > .1) & (np.abs(traction) > .1)
        request = motion+traction
        if self.method in ('priority', 'hysteresis'):
            # Suppress only requested acceleration that increases the mismatch;
            # braking/corrective motion and non-conflicting wheels stay active.
            request = np.where(active & (motion*mismatch > 0), 0., motion)+traction
        elif self.method == 'allocate':
            matrix = np.diag([1/.2, 1/.4])@MAP
            target = p.tracking_gain*(desired-measured)/np.array([.2, .4])
            weight = .02+.08*np.clip(np.abs(mismatch)/p.mismatch_threshold, 0., 2.)
            hessian = matrix.T@matrix+np.diag(weight)
            rhs = matrix.T@target+weight*traction
            low, high = self.next_wheel_bounds()
            request = box_quadratic(hessian, rhs, low, high)
        elif self.method == 'none':
            request = np.zeros(4)
        self.request(wheel=request)
        output = super().apply(nominal_q, nominal_v)
        self.signals = dict(common=common, differential=differential, traction=traction,
            mismatch=mismatch, opposed=opposed, active=active.copy(), request=request.copy(), applied=self.wheel.copy())
        return output
