"""Shared wheel requests; conventional allocation and a sensory-gate probe.

The chief-9A topology motivates an input gate, not robot gains or timing.
No world condition, simulation contact, clock or future reference is read.
"""
import numpy as np
from common.go2w.navigation import DT

from common.go2w.geometry import SIDE, RADIUS, HALF_TRACK, MAP


class WheelCoordinator:
    methods = ("wheel_sum", "wheel_allocate", "gate_static", "chief_gate", "gate_all")

    def __init__(self, method, body_gain=1., sensory_gain=.35, gate_strength=.8, body_owned=False):
        if method not in self.methods:
            raise ValueError(method)
        self.method = method
        self.body_gain, self.sensory_gain, self.gate_strength = body_gain, sensory_gain, gate_strength
        self.body_owned = body_owned
        self.filtered = np.zeros(2)
        self.integral = np.zeros(2)
        self.gate_state = np.zeros(4)
        self.last = {}

    def update(self, desired, measured, packet, adapter):
        error = np.clip(desired-measured, [-.3, -.6], [.3, .6])
        self.filtered += (1-np.exp(-DT/.08))*(error-self.filtered)
        self.integral = np.clip(self.integral+DT*.2*error, [-.08, -.15], [.08, .15])
        correction = self.body_gain*np.array([.6, .7])*self.filtered+self.integral
        if self.body_owned:
            self.integral[:] = 0.
            correction[:] = 0.  # shared high-level PI owns the body objective
        common = correction[0]/RADIUS*np.ones(4)
        turning = correction[1]*HALF_TRACK/RADIUS*SIDE
        prediction = (measured[0]+SIDE*HALF_TRACK*measured[1])/RADIUS
        mismatch = np.clip(packet["dq"][12:]-prediction, -6., 6.)
        sensory = -self.sensory_gain*mismatch
        # Previous RAW policy wheel action is an efference-copy proxy. Actual
        # targets remain independently observed; no gating of policy inputs.
        motion = np.abs(packet["previous_action"][12:]*5.)/6.
        rest = np.exp(-abs(desired[0])/.08-abs(desired[1])/.15)
        inhibition = 1.5*rest
        equilibrium = motion/(1+motion+inhibition)
        self.gate_state = equilibrium+(self.gate_state-equilibrium)*np.exp(-(1+motion+inhibition)*DT/.12)
        state = equilibrium if self.method == "gate_static" else self.gate_state
        gate = 1-self.gate_strength*state
        request = common+turning+sensory
        if self.method in ("chief_gate", "gate_static"):
            request = common+turning+gate*sensory
        elif self.method == "gate_all":
            request = gate*request
        elif self.method == "wheel_allocate":
            # Convex box/slew-constrained least squares. Body objectives and
            # local motion damping compete through the same four actuators.
            weights = np.diag([1/.2, 1/.4])
            matrix = weights@MAP
            target = weights@correction
            hessian = matrix.T@matrix+.02*np.eye(4)
            rhs = matrix.T@target+.02*sensory
            low, high = adapter.next_wheel_bounds()
            request = adapter.wheel.copy()
            step = 1/np.linalg.eigvalsh(hessian).max()
            for _ in range(160):
                previous = request
                request = np.clip(request-step*(hessian@request-rhs), low, high)
                if np.max(np.abs(request-previous)) < 1e-9:
                    break
        low, high = adapter.next_wheel_bounds()
        applied = np.clip(request, low, high)
        # Shared back-calculation for the body-integral state.
        if not self.body_owned:
            self.integral += .15*DT*(MAP@applied-correction)
        self.last = dict(error=error.copy(), body_correction=correction.copy(), common=common,
                         turning=turning, sensory=sensory, mismatch=mismatch, gate=gate,
                         gate_state=self.gate_state.copy(), requested=request.copy())
        return request

    def state(self):
        return np.r_[self.filtered, self.integral, self.gate_state]

    def metadata(self):
        return dict(method=self.method, body_gain=self.body_gain, sensory_gain=self.sensory_gain,
                    gate_strength=self.gate_strength, body_owned=self.body_owned, local_states=8,
                    active_feedback_states=(0 if self.body_owned else 4)+(4 if self.method in ("chief_gate","gate_all") else 0),
                    biological_basis=("chief-9A selective movement-input inhibition; engineering pooled per-wheel projection"
                                      if self.method in ("chief_gate","gate_all") else "ordinary comparison; no anatomical claim"),
                    engineering="all robot encoders, efference mapping, equation, gains and time constants",
                    limitations="first engineering probe, no training/capacity/structure advantage established")
