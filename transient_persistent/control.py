"""Ordinary strong baselines and one falsifiable local feedback mechanism.

No method receives task phases, world labels, event times, or true dynamics.
All receive the same sensor packet; weights/times are engineering parameters.
"""
from dataclasses import dataclass, asdict
import numpy as np
from common.go2w.navigation import DT, ERROR_SCALE, RESIDUAL_LIMIT, COMMAND_LOW, COMMAND_HIGH


@dataclass
class Parameters:
    kp: float = .35
    memory_gain: float = .65
    memory_tau: float = .6
    sensory_gain: float = .25
    inhibition: float = 4.


class Coordinator:
    methods = ("pi", "leaky", "observer", "motif", "cut", "equal_tau")

    def __init__(self, method, parameters=None):
        if method not in self.methods:
            raise ValueError(method)
        self.method, self.p = method, parameters or Parameters()
        self.filtered = np.zeros(2)
        self.integral = np.zeros(2)
        self.x = np.zeros((2, 4))  # fast I+, I-, slower M+, M-
        self.previous_y = None
        self.previous_u = np.zeros(2)
        self.innovation = np.zeros(2)
        self.mechanical = np.zeros(2)
        self.previous_error = np.zeros(2)
        self.theta = np.tile([.88, .12, 0.], (2, 1))
        self.covariance = np.tile(np.diag([.5, .5, 2.]), (2, 1, 1))
        self.last = {}

    def update(self, desired, measured, packet):
        p = self.p
        e = np.clip(desired-measured, -2*ERROR_SCALE, 2*ERROR_SCALE)
        self.filtered += (1-np.exp(-DT/.06))*(e-self.filtered)
        # Signed unmodelled response to the PREVIOUS applied command. Positive
        # means less motion than the simple nominal response predicts.
        if self.previous_y is not None:
            prediction = .88*self.previous_y+.12*self.previous_u
            instantaneous = (prediction-measured)/.12
            self.innovation += (1-np.exp(-DT/.12))*(np.clip(instantaneous, -2*ERROR_SCALE, 2*ERROR_SCALE)-self.innovation)
            for axis in range(2):
                phi = np.array([self.previous_y[axis], self.previous_u[axis], 1.])
                cov = self.covariance[axis]
                forgetting = np.exp(-DT/max(.3, p.memory_tau*4))
                gain = cov@phi/(forgetting+phi@cov@phi)
                self.theta[axis] += gain*(measured[axis]-phi@self.theta[axis])
                self.covariance[axis] = (cov-np.outer(gain, phi)@cov)/forgetting
                self.theta[axis, 0] = np.clip(self.theta[axis, 0], 0., .985)
                self.theta[axis, 1] = np.clip(self.theta[axis, 1], .025, .8)
                self.theta[axis, 2] = np.clip(self.theta[axis, 2], -.15, .15)
        wheel = .09*packet["dq"][12:]
        target = .09*packet["wheel_target"]
        # Only encoder/known-target mismatches, never actual actuator force.
        tracking = target-wheel
        mechanical = np.array([tracking.mean(),
                        (tracking[[1, 3]].mean()-tracking[[0, 2]].mean())/.5])
        self.mechanical += (1-np.exp(-DT/.12))*(np.clip(mechanical, -2*ERROR_SCALE, 2*ERROR_SCALE)-self.mechanical)
        evidence = np.clip(e+p.sensory_gain*(.7*self.innovation+.3*self.mechanical), -2*ERROR_SCALE, 2*ERROR_SCALE)
        lower = np.maximum(-RESIDUAL_LIMIT, COMMAND_LOW-desired)
        upper = np.minimum(RESIDUAL_LIMIT, COMMAND_HIGH-desired)
        if self.method in ("pi", "leaky"):
            # PI is conditional antiwindup; leaky adds evidence-based forgetting
            # and back-calculation. Both are strong ordinary controls, not cuts.
            effective = e if self.method == "pi" else evidence
            leak = np.zeros(2)
            if self.method == "leaky":
                mismatch = np.maximum(0., -self.integral*effective)/(ERROR_SCALE**2)
                leak = (1.+p.inhibition*mismatch)/p.memory_tau
            proposal = self.integral*np.exp(-DT*leak)+DT*p.memory_gain*effective
            raw = p.kp*self.filtered+proposal
            windup = ((raw > upper)&(effective > 0))|((raw < lower)&(effective < 0))
            self.integral = np.where(windup, self.integral*np.exp(-DT*leak), proposal)
            if self.method == "leaky":
                raw = p.kp*self.filtered+self.integral
                self.integral += (1-np.exp(-DT/.12))*(np.clip(raw, lower, upper)-raw)
            feedback = p.kp*self.filtered+self.integral
        elif self.method == "observer":
            # Ordinary online ARX/RLS identification. States update online;
            # shared hyperparameters remain fixed on new tasks.
            a, b, d = self.theta.T
            inverse = ((1-a)*desired-d)/b-desired
            feedback = p.kp*self.filtered+p.memory_gain*np.clip(inverse, -RESIDUAL_LIMIT, RESIDUAL_LIMIT)
        else:
            positive, negative = np.maximum(evidence/ERROR_SCALE, 0), np.maximum(-evidence/ERROR_SCALE, 0)
            excitation = np.column_stack([negative, positive, positive, negative])
            tau_fast = p.memory_tau if self.method == "equal_tau" else .06
            tau = np.array([tau_fast, tau_fast, p.memory_tau, p.memory_tau])
            for _ in range(4):
                inhibition = np.zeros_like(excitation)
                if self.method != "cut":
                    inhibition[:, 2:] = p.inhibition*self.x[:, :2]
                rate = 1+excitation+inhibition
                target_x = excitation/rate
                self.x = target_x+(self.x-target_x)*np.exp(-rate*(DT/4)/tau)
            memory = ERROR_SCALE*(self.x[:, 2]-self.x[:, 3])
            feedback = p.kp*self.filtered+p.memory_gain*memory
        command = desired+np.clip(feedback, lower, upper)
        self.last = dict(error=e.copy(), evidence=evidence.copy(), innovation=self.innovation.copy(),
                         mechanical=self.mechanical.copy(), residual=(command-desired).copy(),
                         raw_residual=feedback.copy(), fast_inhibition=self.x[:, :2].copy(),
                         integral=self.integral.copy(), memory=self.x[:, 2:].copy())
        self.previous_error, self.previous_y, self.previous_u = e.copy(), measured.copy(), command.copy()
        return command

    def state(self):
        return np.r_[self.filtered, self.integral, self.x.ravel(), self.innovation,
                     self.mechanical, self.theta.ravel(), self.covariance.ravel()]

    def reset_memory(self):
        """EXPERIMENTAL INTERVENTION only, never triggered by world labels normally."""
        self.x[:] = 0.
        self.integral[:] = 0.

    def reset_neural_state(self, part):
        """Selective experimental intervention; never clears common sensing."""
        if part == "fast":
            self.x[:, :2] = 0.
        elif part == "slow":
            self.x[:, 2:] = 0.
        elif part == "all":
            self.x[:] = 0.
        elif part != "sham":
            raise ValueError(part)

    def metadata(self):
        return dict(method=self.method, parameters=asdict(self.p),
                    mechanism="fast opponent inhibition of slower bounded directional response states",
                    input="desired/estimated twist, delayed wheel encoders and previous wheel targets; signed causal response innovation",
                    biological_basis="IN13A006/014/015 and IN13A009 inhibitory output branches; robot projection and all constants are engineering hypotheses",
                    memory_reset_in_normal_run=False, external_event_inputs=False,
                    observer="ordinary constrained ARX RLS; online state/parameter estimate, not new-task hyperparameter tuning",
                    limitation="four-unit per-axis motif; not an experimentally verified fly physiological mechanism")
