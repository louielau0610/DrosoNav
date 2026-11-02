"""Motor decoder: descending-neuron firing rates -> (v, omega) for a diff-drive base.

The decoder is the "spinal cord": it reads the handful of descending neurons
(DNs) whose behavioural role is established in the fly literature and converts
their population rates into a twist.  The *computation* (which obstacle to turn
away from, how heading error maps to turning) happens upstream in the
connectome; the decoder is deliberately linear with saturation.

Lateral convention: visual input from the robot's left half-field drives the
left-hemisphere LC/LPLC neurons, which drive left-side DNs.  Escape from an
object on the left is a right turn (omega < 0 in ROS).  Goal steering via
DNa02: ipsilateral activity = ipsilateral turn (Rayshubskiy 2020), so right
DNa02 > left DNa02 -> turn right.  Both signs are *calibrated* on the loaded
connectome (``Brain.calibrate``) rather than assumed, see ``steer_sign`` and
``escape_sign``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DecoderParams:
    v_nominal: float = 0.18          # m/s (TurtleBot3 burger max 0.22)
    v_max: float = 0.22
    w_max: float = 1.8               # rad/s
    r_ref_hz: float = 80.0           # linear reference rate (steering DNs)
    r_ref_soft_hz: float = 100.0     # soft-saturation constant (escape / stop / back DNs)
    r_contrast_hz: float = 40.0      # semi-saturation constant of the escape L/R contrast
    k_steer: float = 1.8             # rad/s per unit (R-L) steering asymmetry
    steer_tau_s: float = 0.25        # low-pass on the (noisy, 2-cell) steering readout
    escape_tau_s: float = 0.15       # low-pass on the escape contrast
    k_escape: float = 2.5            # rad/s per unit (L-R) escape asymmetry
    k_stop: float = 1.0              # forward speed suppression by GF
    k_back: float = 0.15             # m/s backward drive per unit MDN
    k_forward: float = 0.0           # optional DNp09 forward boost
    steer_sign: float = 1.0          # calibrated
    steer_offset: float = 0.0        # calibrated: baseline (R-L) asymmetry with zero heading error
    escape_sign: float = 1.0         # calibrated
    steer_gain_norm: float = 1.0     # calibrated: 1/|A| of the steering sinusoid
    escape_overrides_steer: float = 0.8   # how much a lateralised escape suppresses goal steering
    k_escape_boost: float = 1.5      # escape turn amplification by GF (stop) activity
    stop_ref_hz: float = 0.0         # calibrated: GF rate in a cluttered-room ambient (no braking below this)
    back_ref_hz: float = 0.0         # calibrated: MDN rate for a wall at 0.5 m (no backing below this)
    steer_vis_coef: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])   # calibrated visual bias of DNa02/03


class MotorDecoder:
    def __init__(self, params: DecoderParams):
        self.p = params
        self._steer_f = 0.0
        self._esc_f = 0.0

    def reset(self):
        self._steer_f = 0.0
        self._esc_f = 0.0

    def _n(self, rates: np.ndarray, soft: bool = False, ref_hz: float = 0.0) -> float:
        """Mean normalised rate of a population.

        linear (0..2, steering; the gain is calibrated anyway) or soft-saturating
        1 - exp(-r / r_ref) (escape/stop/back DNs, which receive hundreds of
        converging VPN synapses and would otherwise rail at 1/t_ref).
        """
        if rates.size == 0:
            return 0.0
        m = float(rates.mean())
        if soft:
            return float(1.0 - np.exp(-max(m - ref_hz, 0.0) / self.p.r_ref_soft_hz))
        return float(np.clip(m / self.p.r_ref_hz, 0.0, 2.0))

    def __call__(self, pops: dict, dt_s: float = 0.05) -> tuple[float, float, dict]:
        """pops: dict name -> rate array. Returns (v, omega, debug)."""
        p = self.p
        steer_L, steer_R = self._n(pops["dn_steer_L"]), self._n(pops["dn_steer_R"])
        rL = float(pops["dn_escape_turn_L"].mean()) if pops["dn_escape_turn_L"].size else 0.0
        rR = float(pops["dn_escape_turn_R"].mean()) if pops["dn_escape_turn_R"].size else 0.0
        esc_L, esc_R = self._n(pops["dn_escape_turn_L"], True), self._n(pops["dn_escape_turn_R"], True)
        esc_L_lin, esc_R_lin = rL / p.r_ref_hz, rR / p.r_ref_hz
        # lateral contrast of the escape DNs is robust to saturation of both sides
        esc_contrast = (rL - rR) / (rL + rR + self.p.r_contrast_hz)
        stop = self._n(pops["dn_stop"], True, p.stop_ref_hz)
        back = self._n(pops["dn_back"], True, p.back_ref_hz)
        fwd = self._n(pops["dn_forward"], True)

        c = list(p.steer_vis_coef) + [0.0] * 4
        fL = float(pops["dn_forward_L"].mean()) / p.r_ref_hz if pops["dn_forward_L"].size else 0.0
        fR = float(pops["dn_forward_R"].mean()) / p.r_ref_hz if pops["dn_forward_R"].size else 0.0
        vis_bias = c[0] * (esc_R_lin - esc_L_lin) + c[1] * (esc_R_lin + esc_L_lin) + c[2] * (fR - fL) + c[3]
        steer_raw = p.steer_sign * p.steer_gain_norm * (steer_R - steer_L - p.steer_offset - vis_bias)   # +ve => turn right
        a = dt_s / max(p.steer_tau_s, dt_s)
        self._steer_f += a * (steer_raw - self._steer_f)
        steer = float(np.clip(self._steer_f, -1.0, 1.0))
        ae = dt_s / max(p.escape_tau_s, dt_s)
        self._esc_f += ae * (esc_contrast - self._esc_f)
        escape = p.escape_sign * self._esc_f                               # +ve => turn right
        esc_strength = max(esc_L, esc_R)

        # ROS: omega > 0 is a left (CCW) turn; "turn right" => negative omega.
        # A lateralised escape response suppresses goal steering; a symmetric one
        # (wall straight ahead) does not, so the goal bias breaks the symmetry.
        # Close to an object (GF active) the escape turn is amplified.
        w = -(p.k_steer * steer * (1.0 - p.escape_overrides_steer * min(abs(escape), 1.0))
              + p.k_escape * escape * (1.0 + p.k_escape_boost * stop))
        v = p.v_nominal * (1.0 + p.k_forward * fwd) * max(0.0, 1.0 - p.k_stop * stop) \
            - p.k_back * back
        v = float(np.clip(v, -0.12, p.v_max))
        w = float(np.clip(w, -p.w_max, p.w_max))
        dbg = dict(steer_L=steer_L, steer_R=steer_R, steer=steer, esc_L=esc_L, esc_R=esc_R,
                   escape=escape, stop=stop, back=back, fwd=fwd)
        return v, w, dbg
