"""Shared nominal residual calibration for E3; no runtime fault labels."""
import numpy as np
from .e2_world import CausalEfficacyTracker
from .e3_adaptation import EvidenceRecoveryTracker


FEATURE_NAMES = (
    "constant", "phase_cosine", "phase_sine", "cosine_squared", "cosine_sine",
    "sine_squared", "previous_filtered_S", "previous_filtered_P",
    "S_cosine", "P_cosine", "S_sine", "P_sine", "forward_velocity",
    "side_yaw_rate", "phase_cosine_change", "S_cosine_change", "P_cosine_change",
    "velocity_cosine", "front_rear", "front_rear_cosine",
)


def phase_features(tracker, obs):
    """20 shared features; excludes measured foot position and slip being explained."""
    g, local = obs[0][0], obs[1][0]
    cosine, sine = local[:, 4], local[:, 3]
    s, p = tracker.prev_s, tracker.prev_p
    delta = cosine - tracker.prev_cos
    front = np.array([1.0, -1.0, 1.0, -1.0])
    side = np.array([1.0, 1.0, -1.0, -1.0])
    speed = np.full(4, g[2])
    return np.stack([
        np.ones(4), cosine, sine, cosine ** 2, cosine * sine, sine ** 2,
        s, p, s * cosine, p * cosine, s * sine, p * sine, speed,
        side * g[4], delta, s * delta, p * delta, speed * cosine, front, front * cosine,
    ], axis=-1)


def center_residual(residual):
    """Same middle-two-leg common-mode subtraction as E2, supports batched rows."""
    ordered = np.sort(residual, axis=-1)
    return residual - 0.5 * (ordered[..., 1:2] + ordered[..., 2:3])


def nominal_prediction(calibration, features):
    return (features / np.asarray(calibration["feature_scale"])) @ np.asarray(calibration["coefficients"])


class CalibratedEfficacyTracker(EvidenceRecoveryTracker):
    """Subtract a frozen, healthy-data residual model before either E2 or gated updates."""
    def __init__(self, calibration, gated=False):
        self.calibration = calibration
        self.gated = gated
        super().__init__()

    def reset(self):
        super().reset()
        self.nominal_bias = np.zeros(4)
        self.raw_residual = np.zeros(4)
        self.corrected_residual = np.zeros(4)

    def update_from_obs(self, obs):
        self.nominal_bias = nominal_prediction(self.calibration, phase_features(self, obs))
        self.raw_residual = obs[1][0, :, 0] - self.prev_q_exp
        self.corrected_residual = center_residual(self.raw_residual - self.nominal_bias)
        # Only estimator input is corrected; the actor always receives the original observation.
        corrected_local = obs[1].copy()
        corrected_local[0, :, 0] -= self.nominal_bias
        corrected_obs = (obs[0], corrected_local)
        if self.gated:
            return super().update_from_obs(corrected_obs)
        s_drive = self.prev_s * 0.5 * (1.0 + self.prev_cos)
        p_drive = np.maximum(0.0, 0.5 * (1.0 - self.prev_s) * (1.0 + self.prev_cos)
                             + (0.04 / 0.06) * self.prev_p * self.prev_cos)
        self.excitation = np.stack([s_drive, p_drive], axis=-1)
        self.recovery_gate = np.full((4, 2), np.nan)
        return CausalEfficacyTracker.update_from_obs(self, corrected_obs)


class ExcitationMatchedCalibratedTracker(CausalEfficacyTracker):
    """Calibrated efficacy tracker matching recovery rate to effective excited observation time.

    Distinguishes three physical regimes per leg and channel:
    1. Excited + directional fault residual: rapid downward efficacy update, high fault confidence.
    2. Excited + directionally clean residual: accumulates effective excited time and recovers eta
       on the timescale of 1-1.5 clean gait cycles (~0.20s of excited time, ~17 excited steps).
    3. Sustained unexcited state (>0.70s without channel excitation while opposite channel executes
       cleanly): conservative uncertainty relaxation toward nominal prior prevents closed-loop
       self-starvation after turn reversals without causing premature clearing during active faults.
    """
    def __init__(self, calibration, rec_rate=0.095, deadzone=0.095, exc_floor=0.10, confirm_sec=0.06,
                 allow_prior_relaxation=True):
        self.calibration = calibration
        self.deadzone = float(deadzone)
        self.exc_floor = float(exc_floor)
        self.confirm_sec = float(confirm_sec)
        self.allow_prior_relaxation = allow_prior_relaxation
        super().__init__(rec_rate=rec_rate, err_gain_p=0.80, err_gain_s=0.82)

    def reset(self):
        super().reset()
        self.nominal_bias = np.zeros(4)
        self.raw_residual = np.zeros(4)
        self.corrected_residual = np.zeros(4)
        self.clean_seconds = np.zeros((4, 2))
        self.unexc_seconds = np.zeros((4, 2))
        self.confidence = np.ones((4, 2))
        self.excitation = np.zeros((4, 2))
        self.recovery_gate = np.zeros((4, 2), dtype=bool)
        self.evidence_recovery_gate = np.zeros((4, 2), dtype=bool)
        self.prior_relaxation_gate = np.zeros((4, 2), dtype=bool)

    def update_from_obs(self, obs):
        if self.step_count * 0.02 < 0.84:
            return self.eta_s.copy(), self.eta_p.copy()
        self.nominal_bias = nominal_prediction(self.calibration, phase_features(self, obs))
        self.raw_residual = obs[1][0, :, 0] - self.prev_q_exp
        dq = center_residual(self.raw_residual - self.nominal_bias)
        self.corrected_residual = dq

        s_drive = self.prev_s * 0.5 * (1.0 + self.prev_cos)
        jac_prop = (-0.5 * (1.0 - self.prev_s) * (1.0 + self.prev_cos)
                    - (0.04 / 0.06) * self.prev_p * self.prev_cos)
        p_drive = np.maximum(0.0, -jac_prop)
        self.excitation = np.stack([s_drive, p_drive], axis=-1)

        dz = self.deadzone
        b_err = np.maximum(0.0, dq - dz) * s_drive
        b_gate = 1.0 if np.max(b_err) < 0.04 else 0.25
        p_err = b_gate * np.maximum(0.0, -dq - dz) * (p_drive > 0.14) * np.clip(p_drive / 0.32, 0.0, 1.0)

        # Channel-directional clean check: S fault causes dq > +dz; P fault causes dq < -dz
        dir_clean = np.stack([dq <= dz, -dq <= dz], axis=-1)
        excited = self.excitation > self.exc_floor
        eff_dt = 0.02 * np.clip(self.excitation / 0.24, 0.5, 2.0)

        # Leaky decay (-0.04s) on transient spike avoids brittle zero-reset at stance/swing transitions
        self.clean_seconds = np.where(
            excited,
            np.where(dir_clean, np.minimum(0.40, self.clean_seconds + eff_dt),
                     np.maximum(0.0, self.clean_seconds - 0.04)),
            self.clean_seconds,
        )
        self.unexc_seconds = np.where(excited, 0.0, self.unexc_seconds + 0.02)
        self.confidence = np.where(excited, 1.0, np.exp(-self.unexc_seconds / 1.20))

        ev_gate = excited & dir_clean & (self.clean_seconds + 1e-9 >= self.confirm_sec)
        up_rate = self.rec_rate * np.clip(self.excitation / 0.24, 0.6, 1.8) * ev_gate

        # Uncertainty relaxation when channel is unexcited > 0.70s while opposite channel is cleanly excited
        opp_clean = excited[:, ::-1] & (np.abs(dq)[:, None] <= dz) & (self.unexc_seconds > 0.70)
        uncert_gate = (~excited) & opp_clean & self.allow_prior_relaxation
        self.evidence_recovery_gate = ev_gate.copy()
        self.prior_relaxation_gate = uncert_gate.copy()
        self.recovery_gate = ev_gate | uncert_gate
        up_rate = up_rate + np.where(uncert_gate, 0.035, 0.0)

        self.eta_s = np.clip(self.eta_s + up_rate[:, 0] * (1.0 - self.eta_s) - self.err_gain_s * b_err, 0.05, 1.0)
        self.eta_p = np.clip(self.eta_p + up_rate[:, 1] * (1.0 - self.eta_p) - self.err_gain_p * p_err, 0.05, 1.0)
        return self.eta_s.copy(), self.eta_p.copy()

