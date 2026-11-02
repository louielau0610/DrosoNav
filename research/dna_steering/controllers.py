"""Every controller receives only [sin(e), cos(e), omega, previous command, v]."""
import numpy as np
from scipy.linalg import solve_discrete_are

NAMES = {
    "pid": ["kp", "ki", "kd", "tau_d", "antiwindup"],
    "dual": ["gain_fast", "gain_slow", "damping", "tau_fast", "tau_slow"],
    "bio": ["gain_fast_extra", "gain_slow", "damping", "tau_fast", "tau_gap", "competition"],
    "leadlag": ["gain", "tau_zero", "tau_pole", "damping"],
    "lqr": ["log10_q_error", "log10_q_integral", "log10_q_omega", "log10_r"],
}
BOUNDS = {
    "pid": [(0.5, 12), (0, 6), (0, 3), (0.02, 0.2), (0.1, 8)],
    "dual": [(0.2, 10), (0.2, 10), (0.05, 3), (0.02, 0.12), (0.16, 0.6)],
    "bio": [(0.2, 12), (0.3, 10), (0.05, 3), (0.02, 0.12), (0.12, 0.48), (0.1, 0.8)],
    "leadlag": [(0.5, 12), (0.01, 0.10), (0.15, 0.8), (0.0, 3.0)],
    "lqr": [(-1.0, 2.0), (-3.0, 1.0), (-2.0, 2.0), (-1.0, 2.0)],
}
INITIAL = {"pid": [5, 2, 0.6, 0.05, 3], "dual": [4, 3, 0.8, 0.04, 0.22],
           "bio": [4, 3, 0.8, 0.04, 0.18, 0.35],
           "leadlag": [5, 0.04, 0.30, 0.6], "lqr": [1.0, -1.0, 0.0, 0.0]}

# Nominal model for the model-based reference.  It is a design choice, not a
# hidden-state privilege: no world-specific J, b, k or delay is supplied.
LQR_NOMINAL = dict(J=0.24, b=1.0, k=1.0)


def lqr_gain(parameters, config, nominal=LQR_NOMINAL):
    """Infinite-horizon LQR on [error, integral(error), omega]."""
    q_e, q_i, q_w, r = 10.0**np.asarray(parameters, dtype=float)
    dt, J, b, k = config.dt, nominal["J"], nominal["b"], nominal["k"]
    A = np.array([[1.0, 0.0, -dt],
                  [dt, 1.0, 0.0],
                  [0.0, 0.0, 1.0-dt*b/J]])
    B = np.array([[0.0], [0.0], [dt*k/J]])
    Q = np.diag([q_e, q_i, q_w])
    R = np.array([[r]])
    P = solve_discrete_are(A, B, Q, R)
    gain = np.linalg.solve(R+B.T@P@B, B.T@P@A)
    return gain.ravel()


class Controller:
    def __init__(self, kind, parameters, count, config):
        self.kind, self.p, self.c = kind, np.asarray(parameters), config
        self.state = np.zeros((4, count))
        self.fast = np.zeros(count)
        self.slow = np.zeros(count)
        self.right = np.zeros(count)
        self.left = np.zeros(count)
        self.last_raw = np.zeros(count)
        self.gain = lqr_gain(self.p, config) if kind == "lqr" else None
        self.first = True

    def act(self, observation):
        e = np.arctan2(observation[:, 0], observation[:, 1])
        omega, previous = observation[:, 2], observation[:, 3]
        p, dt, s = self.p, self.c.dt, self.state
        if self.kind == "pid":
            kp, ki, kd, tau, kaw = p
            s[0] += (1-np.exp(-dt/tau))*(omega-s[0])
            # Back calculation sees the actual common amplitude/slew-limited command.
            s[1] += dt*(ki*e + kaw*(previous-self.last_raw))
            raw = kp*e + s[1] - kd*s[0]
        elif self.kind == "dual":
            gf, gs, damping, tf, ts = p
            s[0] += (1-np.exp(-dt/tf))*(e-s[0])
            s[1] += (1-np.exp(-dt/ts))*(e-s[1])
            self.fast, self.slow = gf*s[0], gs*s[1]
            raw = self.fast + self.slow - damping*omega
        elif self.kind == "leadlag":
            gain, tau_zero, tau_pole, damping = p
            derivative = np.zeros_like(e) if self.first else (e-s[1])/dt
            s[0] += (1-np.exp(-dt/tau_pole))*(derivative-s[0])
            s[1] = e
            self.first = False
            raw = gain*e + gain*(tau_zero-tau_pole)*s[0] - damping*omega
        elif self.kind == "lqr":
            raw = -(self.gain[0]*e + self.gain[1]*s[2] + self.gain[2]*omega)
            # Conditional integration: freeze when saturated and error pushes further.
            integrate = ((np.abs(raw) < self.c.u_max*0.999)
                         | (raw*e < 0))
            s[2] += dt*e*integrate
        else:
            extra, gs, damping, tf, gap, competition = p
            ts = tf + gap
            # All error and velocity influence passes through the two pathways.
            drive = e - damping*omega
            s[0] += (1-np.exp(-dt/tf))*(drive-s[0])
            s[1] += (1-np.exp(-dt/ts))*(drive-s[1])
            self.fast = (gs + extra)*(s[0]-s[1])
            self.slow = gs*s[1]
            # Separate nonnegative side drives preserve opposing pathway activity.
            r = np.maximum(self.fast, 0) + np.maximum(self.slow, 0)
            l = np.maximum(-self.fast, 0) + np.maximum(-self.slow, 0)
            self.right = np.maximum(r-competition*l, 0)
            self.left = np.maximum(l-competition*r, 0)
            raw = self.right-self.left
        self.last_raw = raw.copy()
        return raw
