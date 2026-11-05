"""E3 evidence-gated recovery, excitation-matched tracking, demand-aligned routing, and finite controller adaptation."""
import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import types
import numpy as np
import pandas as pd
import torch
from .control import ReferencePolicy, SIDE
from .e0_models import sample_windows, tensor_data, weights_numpy
from .e1_world import ResponsiveReferencePolicy
from .e2_world import CausalEfficacyTracker, AdaptiveEfficacyTeacher, e2_rollout
from .e2_models import (
    CONTRA_0,
    CONTRA_1,
    E2_METHODS,
    E2NumpyPolicy,
    PARTNER_IDX,
    make_e2_model,
    reset_e2_model,
)
from .e2_train import DATA_KEYS


@dataclass(frozen=True)
class RecoveryConfig:
    """Initial engineering choices, not fitted values or established optima."""
    recovery_rate: float = 0.022  # Preserve E2 rate; isolate evidence gating first.
    residual_deadzone: float = 0.105  # E2 normalized foot-position residual.
    excitation_floor: float = 0.17  # E2 propulsion gate, also used for S.
    clean_evidence_seconds: float = 0.10


@dataclass(frozen=True)
class MatchedRecoveryConfig:
    """Excitation-time-matched recovery configuration with unexcited uncertainty relaxation."""
    recovery_rate: float = 0.095
    residual_deadzone: float = 0.095
    excitation_floor: float = 0.10
    confirm_seconds: float = 0.06
    uncertainty_hold_seconds: float = 0.70
    uncertainty_relax_rate: float = 0.035


class EvidenceRecoveryTracker(CausalEfficacyTracker):
    """Retain E2 downward updates; allow upward updates only with clean excitation.

    eta is a bounded heuristic execution-health score, not an identified physical
    torque gain. No fault label, onset, recovery time or simulator state is read.
    """
    def __init__(self, config=None):
        self.config = config or RecoveryConfig()
        super().__init__(rec_rate=self.config.recovery_rate)

    def reset(self):
        super().reset()
        self.clean_seconds = np.zeros((4, 2))
        self.excitation = np.zeros((4, 2))
        self.recovery_gate = np.zeros((4, 2), dtype=bool)
        self.residual = np.zeros(4)

    def update_from_obs(self, obs):
        if self.step_count * 0.02 < 0.84:
            return self.eta_s.copy(), self.eta_p.copy()
        raw_dq = obs[1][0, :, 0] - self.prev_q_exp
        ordered = np.sort(raw_dq)
        self.residual = raw_dq - 0.5 * (ordered[1] + ordered[2])
        s_drive = self.prev_s * 0.5 * (1.0 + self.prev_cos)
        jac_prop = (-0.5 * (1.0 - self.prev_s) * (1.0 + self.prev_cos)
                    - (0.04 / 0.06) * self.prev_p * self.prev_cos)
        p_drive = np.maximum(0.0, -jac_prop)
        self.excitation = np.stack([s_drive, p_drive], axis=-1)
        deadzone = self.config.residual_deadzone
        b_err = np.maximum(0.0, self.residual - deadzone) * s_drive
        b_gate = 1.0 if np.max(b_err) < 0.04 else 0.25
        p_err = (b_gate * np.maximum(0.0, -self.residual - deadzone)
                 * (jac_prop < -0.17) * np.clip(-jac_prop / 0.34, 0.0, 1.0))

        # Accumulate clean *excited* time; lack of excitation provides no recovery evidence.
        excited = self.excitation > self.config.excitation_floor
        clean = np.abs(self.residual[:, None]) <= deadzone
        self.clean_seconds = np.where(
            excited, np.where(clean, self.clean_seconds + 0.02, 0.0), self.clean_seconds
        )
        self.recovery_gate = excited & clean & (
            self.clean_seconds + 1e-9 >= self.config.clean_evidence_seconds
        )
        self.eta_s = np.clip(self.eta_s + self.rec_rate * self.recovery_gate[:, 0]
                             * (1.0 - self.eta_s) - self.err_gain_s * b_err, 0.05, 1.0)
        self.eta_p = np.clip(self.eta_p + self.rec_rate * self.recovery_gate[:, 1]
                             * (1.0 - self.eta_p) - self.err_gain_p * p_err, 0.05, 1.0)
        return self.eta_s.copy(), self.eta_p.copy()


class SpeedNeutralDemandTeacher(ResponsiveReferencePolicy):
    """Task-demand-aligned cross-leg efficacy teacher with speed-neutral yaw recruitment.

    Only recruits partner/contralateral legs when the impaired channel is actively
    demanded by the current outer-propulsion or inner-braking role, preventing
    anti-turning recruitment after heading reversals or on inner-leg propulsive faults.
    """
    def __init__(self, calibration, mode="full", blend_e2=0.0):
        super().__init__([3.6, 0.35, 2.2, 0.046, 0.45, 0.38, 0.35])
        from .e3_identifier import ExcitationMatchedCalibratedTracker
        self.mode = mode
        self.blend_e2 = float(blend_e2)
        self.tracker = ExcitationMatchedCalibratedTracker(calibration)
        self.e2_teacher = AdaptiveEfficacyTeacher(mode="full") if self.blend_e2 > 0.0 else None

    def reset(self, n=1):
        self.tracker.reset()
        if self.e2_teacher is not None:
            self.e2_teacher.reset(n)

    def __call__(self, obs, eta_override=None):
        if eta_override is not None:
            eta_s = np.asarray(eta_override[0], dtype=float)
            eta_p = np.asarray(eta_override[1], dtype=float)
        else:
            eta_s, eta_p = self.tracker.update_from_obs(obs)
        super().__call__(obs)
        nom_act = self.activity[0].copy()
        act = nom_act.copy()

        if self.mode != "uncompensated":
            if self.mode == "no_eta":
                eta_s = np.ones(4, dtype=float)
                eta_p = np.ones(4, dtype=float)
            g = obs[0][0]
            v_err = 0.5 * float(g[6])
            yaw_cmd = np.clip(3.6 * float(g[0]) - 0.35 * float(g[4]), -2.2, 2.2)

            def_p = np.clip((0.82 - eta_p) / 0.72, 0.0, 1.0)
            def_s = np.clip((0.82 - eta_s) / 0.72, 0.0, 1.0)

            outer_demand = np.clip((-SIDE * yaw_cmd - 0.05) / 0.65, 0.0, 1.2)
            inner_demand = np.clip((+SIDE * yaw_cmd - 0.05) / 0.65, 0.0, 1.2)

            nom_ext = outer_demand * np.clip(0.45 * (1.0 - nom_act[:, 0]) + 0.75 * nom_act[:, 1], 0.0, 1.2)
            nom_brk = inner_demand * np.clip((nom_act[:, 0] - 0.50) / 0.45, 0.0, 1.2)

            unmet_partner_prop = def_p[PARTNER_IDX] * nom_ext[PARTNER_IDX]
            unmet_contra_prop = 0.5 * (
                def_p[CONTRA_0] * nom_ext[CONTRA_0] + def_p[CONTRA_1] * nom_ext[CONTRA_1]
            )
            unmet_partner_brk = def_s[PARTNER_IDX] * nom_brk[PARTNER_IDX]
            unmet_contra_brk = 0.5 * (
                def_s[CONTRA_0] * nom_brk[CONTRA_0] + def_s[CONTRA_1] * nom_brk[CONTRA_1]
            )

            p_speed_guard = np.clip(1.0 + 7.0 * min(0.0, v_err + 0.015), 0.20, 1.0)
            brk_speed_guard = np.clip(1.0 + 10.0 * min(0.0, v_err + 0.005), 0.05, 0.85)

            delta_s_cross = (
                -0.70 * unmet_partner_prop * p_speed_guard
                + 0.40 * unmet_contra_prop * (inner_demand > 0.15)
                + 0.85 * unmet_partner_brk
                - 0.35 * unmet_contra_brk * (outer_demand > 0.15) * brk_speed_guard
            )
            delta_p_cross = (
                0.80 * unmet_partner_prop * p_speed_guard
                + 0.42 * unmet_contra_brk * (outer_demand > 0.15) * brk_speed_guard
                - 0.50 * unmet_partner_brk
            )
            delta_s_self = -0.50 * def_p * nom_ext + 0.45 * def_s * nom_brk
            delta_p_self = 0.60 * def_p * nom_ext - 0.45 * def_s * nom_brk
            is_healthy = ((def_p < 0.35) & (def_s < 0.35)).astype(float)

            if self.mode == "self_only":
                act[:, 0] = np.clip(nom_act[:, 0] + 0.20 * (1.0 - is_healthy) * delta_s_self, 0.0, 1.0)
                act[:, 1] = np.clip(nom_act[:, 1] + 0.20 * (1.0 - is_healthy) * delta_p_self, 0.0, 1.0)
            else:
                act[:, 0] = np.clip(
                    nom_act[:, 0] + is_healthy * delta_s_cross + 0.20 * (1.0 - is_healthy) * delta_s_self,
                    0.0,
                    1.0,
                )
                act[:, 1] = np.clip(
                    nom_act[:, 1] + is_healthy * delta_p_cross + 0.20 * (1.0 - is_healthy) * delta_p_self,
                    0.0,
                    1.0,
                )
            if self.e2_teacher is not None:
                e2_act = self.e2_teacher(obs, eta_override=(eta_s, eta_p))[0]
                act = (1.0 - self.blend_e2) * act + self.blend_e2 * e2_act

        self.tracker.record_command(obs, act)
        self.activity = act[None]
        return self.activity


def compute_ter_demand_features_torch(g, previous, eta_s, eta_p, side, role):
    """Compute 4 task-demand-aligned TER efficacy-recruitment features in Torch.

    g: (S, B, 7)
    previous: (S, B, 4, 2)
    eta_s, eta_p: (S, B, 4)
    side, role: (S, B, 4, 2)
    """
    def_s = ((0.82 - eta_s) / 0.72).clamp(0.0, 1.0)
    def_p = ((0.82 - eta_p) / 0.72).clamp(0.0, 1.0)

    s_prev = previous[..., 0]
    p_prev = previous[..., 1]
    side_1d = side[..., 0]
    yaw_cmd = (3.6 * g[..., 0:1] - 0.35 * g[..., 4:5]).clamp(-2.2, 2.2)
    v_err = 0.5 * g[..., 6:7]

    outer_gate = ((-side_1d * yaw_cmd - 0.05) / 0.65).clamp(0.0, 1.2)
    inner_gate = ((+side_1d * yaw_cmd - 0.05) / 0.65).clamp(0.0, 1.2)
    p_speed_guard = (1.0 + 7.0 * torch.clamp(v_err + 0.015, max=0.0)).clamp(0.20, 1.0)
    brk_speed_guard = (1.0 + 10.0 * torch.clamp(v_err + 0.005, max=0.0)).clamp(0.05, 0.85)

    ext_drive = outer_gate * (0.45 * (1.0 - s_prev) + 0.75 * p_prev).clamp(0.0, 1.2) * p_speed_guard
    brk_drive = inner_gate * ((s_prev - 0.50) / 0.45).clamp(0.0, 1.2)

    f_self = torch.stack(
        [def_s * brk_drive - 0.6 * def_p * ext_drive, def_p * ext_drive - 0.6 * def_s * brk_drive],
        dim=-1,
    )
    partner_prop_unmet = def_p[:, :, PARTNER_IDX] * ext_drive[:, :, PARTNER_IDX]
    partner_brk_unmet = def_s[:, :, PARTNER_IDX] * brk_drive[:, :, PARTNER_IDX]
    f_partner = torch.stack(
        [partner_brk_unmet - 0.8 * partner_prop_unmet, partner_prop_unmet - 0.5 * partner_brk_unmet],
        dim=-1,
    )
    contra_prop = 0.5 * (
        def_p[:, :, CONTRA_0] * ext_drive[:, :, CONTRA_0]
        + def_p[:, :, CONTRA_1] * ext_drive[:, :, CONTRA_1]
    ) * (inner_gate > 0.15).float()
    f_contra_p = contra_prop[..., None].expand_as(role) * (-role)

    contra_brk = 0.5 * (
        def_s[:, :, CONTRA_0] * brk_drive[:, :, CONTRA_0]
        + def_s[:, :, CONTRA_1] * brk_drive[:, :, CONTRA_1]
    ) * (outer_gate > 0.15).float() * brk_speed_guard
    f_contra_s = contra_brk[..., None].expand_as(role) * role
    return f_self, f_partner, f_contra_p, f_contra_s


def forward_ter_demand_numpy(self, g, local, prev_state, es, ep):
    """NumPy forward pass for task-demand-aligned 221-parameter TERPolicy."""
    side = np.broadcast_to(self.side, (4, 2))
    role = np.broadcast_to(self.role, (4, 2))
    expand = lambda a: np.broadcast_to(np.float32(a), (4, 2))
    loc = np.broadcast_to(local[:, None, :], (4, 2, 5))
    direction = -side * role

    def_s = np.clip((0.82 - es) / 0.72, 0.0, 1.0)
    def_p = np.clip((0.82 - ep) / 0.72, 0.0, 1.0)
    s_prev, p_prev = prev_state[:, 0], prev_state[:, 1]
    side_1d = self.side[:, 0]
    yaw_cmd = np.clip(3.6 * float(g[0]) - 0.35 * float(g[4]), -2.2, 2.2)
    v_err = 0.5 * float(g[6])

    outer_gate = np.clip((-side_1d * yaw_cmd - 0.05) / 0.65, 0.0, 1.2)
    inner_gate = np.clip((+side_1d * yaw_cmd - 0.05) / 0.65, 0.0, 1.2)
    p_speed_guard = np.clip(1.0 + 7.0 * min(0.0, v_err + 0.015), 0.20, 1.0)
    brk_speed_guard = np.clip(1.0 + 10.0 * min(0.0, v_err + 0.005), 0.05, 0.85)

    ext_drive = outer_gate * np.clip(0.45 * (1.0 - s_prev) + 0.75 * p_prev, 0.0, 1.2) * p_speed_guard
    brk_drive = inner_gate * np.clip((s_prev - 0.50) / 0.45, 0.0, 1.2)

    f_self = np.stack(
        [def_s * brk_drive - 0.6 * def_p * ext_drive, def_p * ext_drive - 0.6 * def_s * brk_drive],
        axis=-1,
    )
    partner_prop_unmet = def_p[PARTNER_IDX] * ext_drive[PARTNER_IDX]
    partner_brk_unmet = def_s[PARTNER_IDX] * brk_drive[PARTNER_IDX]
    f_partner = np.stack(
        [partner_brk_unmet - 0.8 * partner_prop_unmet, partner_prop_unmet - 0.5 * partner_brk_unmet],
        axis=-1,
    )
    contra_prop = 0.5 * (
        def_p[CONTRA_0] * ext_drive[CONTRA_0] + def_p[CONTRA_1] * ext_drive[CONTRA_1]
    ) * (inner_gate > 0.15)
    f_contra_p = contra_prop[:, None] * (-role)
    contra_brk = 0.5 * (
        def_s[CONTRA_0] * brk_drive[CONTRA_0] + def_s[CONTRA_1] * brk_drive[CONTRA_1]
    ) * (outer_gate > 0.15) * brk_speed_guard
    f_contra_s = contra_brk[:, None] * role

    if getattr(self, "intervention", None) == "self_only":
        f_partner = np.zeros_like(f_partner)
        f_contra_p = np.zeros_like(f_contra_p)
        f_contra_s = np.zeros_like(f_contra_s)

    features = [
        expand(g[0]) * direction,
        expand(g[4]) * direction,
        expand(g[6]) * role,
        expand(g[1]),
        loc[..., 1],
        loc[..., 2],
        loc[..., 3],
        loc[..., 4],
        side,
        role,
        loc[..., 0],
        expand(g[2]),
        expand(g[5]),
        expand(g[3]),
        prev_state,
        prev_state[:, ::-1],
        f_self,
        f_partner,
        f_contra_p,
        f_contra_s,
    ]
    x = np.stack(features, -1).astype(np.float32)
    h = np.tanh(x @ self.w["w1"].T + self.w["b1"])
    return (1.0 / (1.0 + np.exp(-(h @ self.w["w2"].T + self.w["b2"])))).squeeze(-1)


def bind_demand_ter_torch(model):
    """Bind demand-aligned TER feature calculation to a Torch TERPolicy instance."""
    def _forward(self, obs, eta_s=None, eta_p=None):
        g = obs[0].reshape(self.nseeds, self.batch, 7)
        local = obs[1].reshape(self.nseeds, self.batch, self.legs, 5)
        shape = (self.nseeds, self.batch, self.legs, 2)
        side = self.side.to(g.device).expand(shape)
        role = self.role.to(g.device).expand(shape)
        expand = lambda a: a[:, :, None, None].expand(shape)
        loc = local[:, :, :, None].expand(-1, -1, -1, 2, -1)
        direction = -side * role
        previous = self.state
        es = self.eta_s if eta_s is None else eta_s.reshape(self.nseeds, self.batch, self.legs)
        ep = self.eta_p if eta_p is None else eta_p.reshape(self.nseeds, self.batch, self.legs)
        if self.intervention == "no_eta":
            es = torch.ones_like(es)
            ep = torch.ones_like(ep)
        f_self, f_partner, f_contra_p, f_contra_s = compute_ter_demand_features_torch(
            g, previous, es, ep, side, role
        )
        features = [
            expand(g[..., 0]) * direction,
            expand(g[..., 4]) * direction,
            expand(g[..., 6]) * role,
            expand(g[..., 1]),
            loc[..., 1],
            loc[..., 2],
            loc[..., 3],
            loc[..., 4],
            side,
            role,
            loc[..., 0],
            expand(g[..., 2]),
            expand(g[..., 5]),
            expand(g[..., 3]),
            previous,
            previous.flip(-1),
            f_self,
            f_partner,
            f_contra_p,
            f_contra_s,
        ]
        values = self.net(torch.stack(features, -1)).squeeze(-1)
        self.state = values
        self.activity = values.reshape(-1, self.legs, 2)
        short, extend = values.unbind(-1)
        return (-0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * local[..., 4]).reshape(-1, self.legs)

    model.forward = types.MethodType(_forward, model)
    return model


class RecordingPolicy:
    """Observation-only adapter; records actual policy estimator state before execution."""
    def __init__(self, actor):
        self.actor = actor
        self.records = []

    def reset(self, n=1):
        self.actor.reset(n)
        self.records = []

    @property
    def eta_s(self):
        return self.actor.tracker.eta_s

    @property
    def eta_p(self):
        return self.actor.tracker.eta_p

    def __call__(self, obs):
        tracker = self.actor.tracker
        s_drive = tracker.prev_s * 0.5 * (1.0 + tracker.prev_cos)
        p_drive = np.maximum(0.0, 0.5 * (1.0 - tracker.prev_s) * (1.0 + tracker.prev_cos)
                             + (0.04 / 0.06) * tracker.prev_p * tracker.prev_cos)
        result = self.actor(obs)
        raw = self.actor.activity[0] if isinstance(self.actor, ReferencePolicy) else result
        tracker = self.actor.tracker
        self.records.append(dict(
            eta_s=tracker.eta_s.copy(), eta_p=tracker.eta_p.copy(),
            recovery_gate=getattr(tracker, "recovery_gate", np.full((4, 2), np.nan)).copy(),
            excitation=getattr(tracker, "excitation", np.stack([s_drive, p_drive], axis=-1)).copy(),
            nominal_bias=getattr(tracker, "nominal_bias", np.full(4, np.nan)).copy(),
            corrected_residual=getattr(tracker, "corrected_residual", np.full(4, np.nan)).copy(),
            confidence=getattr(tracker, "confidence", np.full((4, 2), np.nan)).copy(),
            evidence_recovery_gate=getattr(tracker, "evidence_recovery_gate", np.full((4, 2), np.nan)).copy(),
            prior_relaxation_gate=getattr(tracker, "prior_relaxation_gate", np.full((4, 2), np.nan)).copy(),
        ))
        return raw.copy()


METHODS = (
    "ter_e2_frozen", "ter_evidence_recovery", "ter_no_eta",
    "functional_pooled_memory", "functional_ff", "generic_cross_gru",
    "teacher_uncompensated", "teacher_adaptive", "teacher_evidence_recovery",
)
CALIBRATED_METHODS = (
    "ter_phase_calibrated", "ter_phase_gated",
    "ter_calibrated_matched", "ter_demand_frozen",
    "ter_phase_fast_recovery", "ter_matched_no_relax",
    "teacher_phase_calibrated", "teacher_phase_gated",
    "teacher_matched_recovery", "teacher_demand_aligned",
)
ADAPTED_METHODS = (
    "ter_original_adapted",
    "ter_original_adapted_matched",
    "ter_calibrated_adapted_raw_eta",
    "ter_calibrated_adapted_no_eta",
    "ter_calibrated_adapted",
    "ter_demand_adapted",
    "ter_demand_adapted_no_eta",
    "ter_demand_adapted_self_only",
    "functional_pooled_adapted",
    "functional_ff_adapted",
)
ALL_E3_METHODS = METHODS + CALIBRATED_METHODS + ADAPTED_METHODS

ADAPT_SOURCE_MAP = {
    "ter_original_adapted": ("ter_efficacy_recruitment", "ter", False),
    "ter_original_adapted_matched": ("ter_efficacy_recruitment", "ter", False),
    "ter_calibrated_adapted_raw_eta": ("ter_efficacy_recruitment", "ter", False),
    "ter_calibrated_adapted_no_eta": ("ter_efficacy_recruitment", "ter", False),
    "ter_calibrated_adapted": ("ter_efficacy_recruitment", "ter", False),
    "ter_demand_adapted": ("ter_efficacy_recruitment", "ter", True),
    "ter_demand_adapted_no_eta": ("ter_efficacy_recruitment", "ter", True),
    "ter_demand_adapted_self_only": ("ter_efficacy_recruitment", "ter", True),
    "functional_pooled_adapted": ("functional_pooled_memory", "functional_pooled", False),
    "functional_ff_adapted": ("functional_ff", "functional_state", False),
}


def make_actor(method, model_root, seed, config=None, calibration_path=None, adapted_root=None):
    """Load E2 frozen or E3 adapted weights; count learned and engineered components separately."""
    calibration = None
    if calibration_path is not None and Path(calibration_path).exists():
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))

    if method == "teacher_demand_aligned":
        return RecordingPolicy(SpeedNeutralDemandTeacher(calibration, mode="full"))

    if method.startswith("teacher_"):
        mode = "uncompensated" if method == "teacher_uncompensated" else "full"
        actor = AdaptiveEfficacyTeacher(mode)
    elif method in ADAPTED_METHODS:
        base_adapted = (
            "ter_demand_adapted"
            if method in ("ter_demand_adapted_no_eta", "ter_demand_adapted_self_only")
            else method
        )
        if method == "ter_original_adapted_matched":
            base_adapted = "ter_original_adapted"
        elif method in ("ter_calibrated_adapted_raw_eta", "ter_calibrated_adapted_no_eta"):
            base_adapted = "ter_calibrated_adapted"
        root = Path(adapted_root) if adapted_root is not None else Path(model_root)
        path = root / "models" / base_adapted / str(seed) / "adapted.npz"
        if not path.exists():
            path = root / base_adapted / str(seed) / "adapted.npz"
        _, kind, demand_aligned = ADAPT_SOURCE_MAP[method]
        with np.load(path, allow_pickle=False) as payload:
            weights = {k[2:]: payload[k].copy() for k in payload.files if k.startswith("w_")}
        intervention = None
        if method in ("ter_demand_adapted_no_eta", "ter_calibrated_adapted_no_eta"):
            intervention = "no_eta"
        elif method == "ter_demand_adapted_self_only":
            intervention = "self_only"
        actor = E2NumpyPolicy(kind, weights, intervention=intervention)
        if demand_aligned:
            actor._forward_ter_features = types.MethodType(forward_ter_demand_numpy, actor)
    else:
        source = "ter_efficacy_recruitment" if method.startswith("ter_") else method
        path = Path(model_root) / source / str(seed) / "closed_12.npz"
        with np.load(path, allow_pickle=False) as payload:
            weights = {k[2:]: payload[k].copy() for k in payload.files if k.startswith("w_")}
        actor = E2NumpyPolicy(E2_METHODS[source][0], weights,
                              intervention="no_eta" if method == "ter_no_eta" else None)
        if method == "ter_demand_frozen":
            actor._forward_ter_features = types.MethodType(forward_ter_demand_numpy, actor)

    if method in ("ter_evidence_recovery", "teacher_evidence_recovery"):
        actor.tracker = EvidenceRecoveryTracker(config)
    elif method == "ter_phase_fast_recovery":
        from .e3_identifier import CalibratedEfficacyTracker
        actor.tracker = CalibratedEfficacyTracker(calibration, gated=True)
        actor.tracker.rec_rate = 0.095
    elif method == "ter_matched_no_relax":
        from .e3_identifier import ExcitationMatchedCalibratedTracker
        actor.tracker = ExcitationMatchedCalibratedTracker(calibration, allow_prior_relaxation=False)
    elif method in ("ter_phase_calibrated", "ter_phase_gated", "teacher_phase_calibrated", "teacher_phase_gated"):
        from .e3_identifier import CalibratedEfficacyTracker
        actor.tracker = CalibratedEfficacyTracker(calibration, gated=method.endswith("gated"))
    elif method in ("ter_calibrated_matched", "ter_demand_frozen", "teacher_matched_recovery") or method in ADAPTED_METHODS:
        from .e3_identifier import ExcitationMatchedCalibratedTracker
        actor.tracker = ExcitationMatchedCalibratedTracker(calibration)
    if method in ("ter_original_adapted", "ter_calibrated_adapted_raw_eta"):
        actor.tracker = CausalEfficacyTracker()
    return RecordingPolicy(actor)


def recovery_config():
    return asdict(RecoveryConfig())


def matched_recovery_config():
    return asdict(MatchedRecoveryConfig())


def _e3_collect_worker(args):
    from .e3_world import TransientFaultPlant
    from .e3_identifier import ExcitationMatchedCalibratedTracker
    case, calibration, actor_spec = args
    teacher = SpeedNeutralDemandTeacher(calibration, mode="full", blend_e2=0.15)
    if actor_spec["type"] == "teacher_demand":
        actor = SpeedNeutralDemandTeacher(calibration, mode="full", blend_e2=0.0)
    elif actor_spec["type"] == "teacher_e2_matched":
        actor = AdaptiveEfficacyTeacher(mode="full")
        actor.tracker = ExcitationMatchedCalibratedTracker(calibration)
    else:
        actor = E2NumpyPolicy(actor_spec["kind"], actor_spec["weights"])
        actor.tracker = CausalEfficacyTracker() if actor_spec.get("raw_eta", False) else ExcitationMatchedCalibratedTracker(calibration)
        if actor_spec.get("demand_aligned", False):
            actor._forward_ter_features = types.MethodType(forward_ter_demand_numpy, actor)
    plant = TransientFaultPlant(case["faults"])
    rc = copy.deepcopy(case)
    rc["fault"] = dict(mode="nominal", leg=0, onset=0.0, end=6.4)
    metric, trace = e2_rollout(actor, rc, plant=plant, collect=True, teacher_policy=teacher)
    if actor_spec.get("raw_eta", False):
        tracker = CausalEfficacyTracker()
        eta_s, eta_p = [], []
        for i in range(len(trace["time"])):
            obs = (trace["global_obs"][i:i+1], trace["local_obs"][i:i+1])
            es, ep = tracker.update_from_obs(obs)
            eta_s.append(es)
            eta_p.append(ep)
            tracker.record_command(obs, trace["raw_activity"][i])
        trace["eta_s"], trace["eta_p"] = np.asarray(eta_s), np.asarray(eta_p)
    return {k: trace[k].astype(np.float32) for k in DATA_KEYS}, metric


def _e3_eval_objective_worker(args):
    from .e3_world import e3_rollout
    from .e3_identifier import ExcitationMatchedCalibratedTracker
    kind, demand_aligned, weights, calibration, cases, raw_eta = args
    scores = []
    rows = []
    for case in cases:
        pol = E2NumpyPolicy(kind, weights)
        pol.tracker = CausalEfficacyTracker() if raw_eta else ExcitationMatchedCalibratedTracker(calibration)
        if demand_aligned:
            pol._forward_ter_features = types.MethodType(forward_ter_demand_numpy, pol)
        rec = RecordingPolicy(pol)
        m, _ = e3_rollout(rec, case)
        obj = (
            0.35 * m["response_cost"]
            + 1.40 * (m["pre_heading_iae"] + m["fault_heading_iae"] + 1.25 * m["recovery_heading_iae"])
            + 2.20 * (m["pre_speed_iae"] + m["fault_speed_iae"] + 1.25 * m["recovery_speed_iae"])
            + 20.0 * float(m["fall"])
        )
        scores.append(obj)
        rows.append(m)
    return float(np.mean(scores)), rows


def sequence_loss_e3(model, data, lengths, step, batch=32, burn=16, learn=40, eligible=None):
    """Unrolled sequence adaptation loss with low-pass command matching and direct S/P channel supervision."""
    device = data["global_obs"].device
    episodes, starts = sample_windows(lengths, model.seeds, step, batch, burn + learn, eligible)
    e = torch.as_tensor(episodes, device=device)
    times = torch.as_tensor(starts, device=device)
    reset_e2_model(model, batch, device)
    filtered = data["filtered_before"][e, times].clone()
    teacher_filter = filtered.clone()
    neutral = torch.tensor([1.0, 0.0], device=device)
    rate = 1.0 - np.exp(-0.01 / 0.08)
    total = torch.zeros(model.nseeds, device=device)
    denom = torch.zeros_like(total)
    previous = model.state
    for i in range(burn + learn):
        ti = (times + i).clamp(max=data["global_obs"].shape[1] - 1)
        g = data["global_obs"][e, ti]
        local = data["local_obs"][e, ti]
        target = data["teacher"][e, ti]
        ramp = data["ramp"][e, ti][..., None, None]
        if model.kind == "ter":
            es = data["eta_s"][e, ti]
            ep = data["eta_p"][e, ti]
            model((g.reshape(-1, 7), local.reshape(-1, 4, 5)), eta_s=es, eta_p=ep)
        else:
            model((g.reshape(-1, 7), local.reshape(-1, 4, 5)))
        raw = model.state
        applied = (1.0 - ramp) * neutral + ramp * raw
        target_applied = (1.0 - ramp) * neutral + ramp * target
        pair = data["cosine_pair"][e, ti]
        step_loss = torch.zeros(model.nseeds, batch, device=device)
        for half in range(2):
            filtered = filtered + rate * (applied - filtered)
            teacher_filter = teacher_filter + rate * (target_applied - teacher_filter)
            short, extend = filtered.unbind(-1)
            sref, pref = teacher_filter.unbind(-1)
            cosine = pair[..., half, :]
            command = -0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * cosine
            desired = -0.03 * sref + (0.03 - 0.03 * sref + 0.04 * pref) * cosine
            step_loss += 0.5 * ((command - desired) / 0.06).square().mean(-1)
        step_loss += 0.35 * (applied - target_applied).square().mean((-1, -2))
        step_loss += 0.002 * (raw - previous).square().mean((-1, -2))
        if i >= burn:
            valid = data["valid"][e, ti]
            total += (step_loss * valid).sum(1)
            denom += valid.sum(1)
        if i == burn - 1:
            model.state = model.state.detach()
            filtered = filtered.detach()
            teacher_filter = teacher_filter.detach()
        previous = model.state
    return total / denom.clamp_min(1.0)


def adapt_e3_models(
    out,
    model_root,
    calibration_path,
    seeds=(3301, 3302, 3303, 3304, 3305),
    methods=("ter_calibrated_adapted", "ter_demand_adapted", "functional_pooled_adapted", "functional_ff_adapted"),
    train_world_seed=1042101,
    base_count=16,
    updates_stage1=300,
    updates_dagger=300,
    es_candidates=8,
    workers=10,
    device="cuda",
):
    """Adapt neural controllers on E3 training worlds (1042101) under identical data and budget.

    Stage 1: Sequence-unrolled warm-start + DAgger on 1042101 with calibrated excitation-matched
             trajectories and multi-prior fault targets (blending SpeedNeutralDemandTeacher and
             AdaptiveEfficacyTeacher during faults, and exact ResponsiveReferencePolicy on healthy steps).
    Stage 2: Closed-loop physical MuJoCo evaluation and elitist antithetic ES refinement on 1042101
             optimizing the physical E3 trajectory tracking objective without teacher labels.
    """
    from .e3_world import e3_worlds
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    train_worlds = e3_worlds(train_world_seed, base_count, balanced=True)
    (out / "train_worlds.json").write_text(json.dumps(train_worlds, indent=2), encoding="utf-8")

    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    seeds = [int(s) for s in seeds]
    started = time.perf_counter()

    # 1. Collect shared initial training trajectories on 1042101 (64 episodes)
    init_tasks = [(case, calibration, {"type": "teacher_demand"}) for case in train_worlds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        init_results = list(pool.map(_e3_collect_worker, init_tasks))

    base_arrays = {k: [r[0][k] for r in init_results] for k in DATA_KEYS}
    raw_base = {k: np.stack(v) for k, v in base_arrays.items()}
    (out / "corpus").mkdir(exist_ok=True)
    np.savez_compressed(out / "corpus" / "shared_teacher.npz", **raw_base)
    lengths_base = raw_base["valid"].sum(1).astype(int)
    data_base = tensor_data(raw_base, use_device)

    fault_worlds = [c for c in train_worlds if c["condition"] != "nominal"]
    dagger_worlds = fault_worlds[:16]
    selection_worlds = train_worlds[:32]  # 8 balanced base worlds (32 episodes) on 1042101 for closed-loop physical selection

    summary_records = []

    for method in methods:
        source_name, kind, demand_aligned = ADAPT_SOURCE_MAP[method]
        raw_eta = method == "ter_original_adapted"
        if raw_eta:
            raw_results = []
            # Same shared behavior/teacher corpus; only reconstruct the original estimator features.
            for item, metric in init_results:
                item = {k: v.copy() for k, v in item.items()}
                tracker = CausalEfficacyTracker()
                es_rows, ep_rows = [], []
                for i in range(len(item["valid"])):
                    obs = (item["global_obs"][i:i+1], item["local_obs"][i:i+1])
                    es, ep = tracker.update_from_obs(obs)
                    es_rows.append(es)
                    ep_rows.append(ep)
                    tracker.record_command(obs, item["raw_activity"][i])
                item["eta_s"] = np.asarray(es_rows, dtype=np.float32)
                item["eta_p"] = np.asarray(ep_rows, dtype=np.float32)
                raw_results.append((item, metric))
            method_base = {k: [r[0][k] for r in raw_results] for k in DATA_KEYS}
            stage_data = tensor_data({k: np.stack(v) for k, v in method_base.items()}, use_device)
        else:
            method_base = base_arrays
            stage_data = data_base
        model = make_e2_model(source_name, seeds, device=use_device)
        if demand_aligned:
            bind_demand_ter_torch(model)

        # Initialize from frozen E2 closed_12 checkpoints
        init_weights_np = {}
        with torch.no_grad():
            for idx, s in enumerate(seeds):
                ckpt = Path(model_root) / source_name / str(s) / "closed_12.npz"
                with np.load(ckpt, allow_pickle=False) as payload:
                    w_dict = {k[2:]: payload[k].copy() for k in payload.files if k.startswith("w_")}
                init_weights_np[s] = w_dict
                for name in ("w1", "b1", "w2", "b2"):
                    getattr(model, name).data[idx].copy_(
                        torch.tensor(w_dict[name][0], dtype=torch.float32, device=use_device)
                    )

        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        eligible_base = {s: np.arange(len(lengths_base)) for s in seeds}
        for step in range(1, updates_stage1 + 1):
            loss = sequence_loss_e3(model, stage_data, lengths_base, step, batch=32, burn=16, learn=40, eligible=eligible_base)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            model.clip_gradients()
            opt.step()

        stage1_weights = {s: weights_numpy(model.single_weights(i)) for i, s in enumerate(seeds)}

        # DAgger rollout collection on 1042101 for each seed's own policy
        dagger_tasks = []
        for s in seeds:
            for case in dagger_worlds:
                dagger_tasks.append((
                    case,
                    calibration,
                    {"type": "policy", "kind": kind, "demand_aligned": demand_aligned,
                     "weights": stage1_weights[s], "raw_eta": raw_eta},
                ))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            dagger_results = list(pool.map(_e3_collect_worker, dagger_tasks))

        method_arrays = {k: list(method_base[k]) for k in DATA_KEYS}
        eligible_dagger = {}
        offset = len(lengths_base)
        n_dag = len(dagger_worlds)
        for i, s in enumerate(seeds):
            chunk = dagger_results[i * n_dag:(i + 1) * n_dag]
            for item, _ in chunk:
                for k in DATA_KEYS:
                    method_arrays[k].append(item[k])
            eligible_dagger[s] = np.concatenate([
                np.arange(len(lengths_base)),
                np.arange(offset + i * n_dag, offset + (i + 1) * n_dag),
            ])

        raw_dag = {k: np.stack(v) for k, v in method_arrays.items()}
        np.savez_compressed(out / "corpus" / f"{method}_with_dagger.npz", **raw_dag)
        lengths_dag = raw_dag["valid"].sum(1).astype(int)
        data_dag = tensor_data(raw_dag, use_device)

        for step in range(updates_stage1 + 1, updates_stage1 + updates_dagger + 1):
            loss = sequence_loss_e3(model, data_dag, lengths_dag, step, batch=32, burn=16, learn=40, eligible=eligible_dagger)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            model.clip_gradients()
            opt.step()

        dagger_weights = {s: weights_numpy(model.single_weights(i)) for i, s in enumerate(seeds)}
        del data_dag

        # Stage 2: Teacher-free closed-loop physical evaluation & antithetic ES refinement on 1042101
        eval_tasks = []
        task_keys = []
        for s in seeds:
            # Evaluate frozen_init, stage1, and dagger checkpoints
            eval_tasks.append((kind, demand_aligned, init_weights_np[s], calibration, selection_worlds, raw_eta))
            task_keys.append((s, "frozen_init", init_weights_np[s]))
            eval_tasks.append((kind, demand_aligned, stage1_weights[s], calibration, selection_worlds, raw_eta))
            task_keys.append((s, "stage1", stage1_weights[s]))
            eval_tasks.append((kind, demand_aligned, dagger_weights[s], calibration, selection_worlds, raw_eta))
            task_keys.append((s, "dagger", dagger_weights[s]))

            # Generate antithetic closed-loop physical perturbation candidates around dagger_weights[s]
            rng = np.random.default_rng(s + 91000)
            for c_idx in range(es_candidates // 2):
                sigma = 0.018 if c_idx % 2 == 0 else 0.010
                w_pos, w_neg = {}, {}
                for k_name, arr in dagger_weights[s].items():
                    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
                    w_pos[k_name] = (arr + noise).astype(np.float32)
                    w_neg[k_name] = (arr - noise).astype(np.float32)
                eval_tasks.append((kind, demand_aligned, w_pos, calibration, selection_worlds, raw_eta))
                task_keys.append((s, f"es_pos_{c_idx}", w_pos))
                eval_tasks.append((kind, demand_aligned, w_neg, calibration, selection_worlds, raw_eta))
                task_keys.append((s, f"es_neg_{c_idx}", w_neg))

        with ProcessPoolExecutor(max_workers=workers) as pool:
            eval_outs = list(pool.map(_e3_eval_objective_worker, eval_tasks))

        by_seed = {s: [] for s in seeds}
        for (s, tag, w_cand), (score, rows) in zip(task_keys, eval_outs):
            by_seed[s].append((score, tag, w_cand, rows))

        for s in seeds:
            candidates = by_seed[s]
            init_score = [c[0] for c in candidates if c[1] == "frozen_init"][0]
            # Select best adapted candidate on 1042101 closed-loop physical objective
            adapted_cands = [c for c in candidates if c[1] != "frozen_init"]
            best_score, best_tag, best_w, best_rows = min(adapted_cands, key=lambda x: x[0])

            dest = out / "models" / method / str(s)
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / "stage1.npz", **{f"w_{k}": v for k, v in stage1_weights[s].items()})
            np.savez_compressed(dest / "dagger.npz", **{f"w_{k}": v for k, v in dagger_weights[s].items()})
            np.savez_compressed(
                dest / "adapted.npz",
                **{f"w_{k}": v for k, v in best_w.items()},
                selected_tag=np.asarray(best_tag),
                train_objective=np.asarray(best_score, dtype=np.float32),
                init_objective=np.asarray(init_score, dtype=np.float32),
            )
            fault_rows = [r for r in best_rows if r.get("recovery_eligible", False) or not np.isnan(r.get("fault_eta_mean", np.nan))]
            summary_records.append(dict(
                method=method,
                seed=s,
                selected_tag=best_tag,
                init_train_objective=float(init_score),
                adapted_train_objective=float(best_score),
                train_response_cost=float(np.mean([r["response_cost"] for r in best_rows])),
                train_fault_heading_iae=float(np.mean([r["fault_heading_iae"] for r in best_rows])),
                train_recovery_heading_iae=float(np.mean([r["recovery_heading_iae"] for r in best_rows])),
                train_recovery_speed_iae=float(np.mean([r["recovery_speed_iae"] for r in best_rows])),
            ))
        print(f"Adapted {method} across {len(seeds)} seeds in {time.perf_counter() - started:.1f}s", flush=True)

    df_sum = pd.DataFrame(summary_records)
    df_sum.to_csv(out / "adaptation_train_summary.csv", index=False)
    meta = dict(
        stage="E3 finite controller adaptation on training worlds only",
        train_world_seed=train_world_seed,
        base_count=base_count,
        train_episodes=len(train_worlds),
        updates_stage1=updates_stage1,
        updates_dagger=updates_dagger,
        es_candidates=es_candidates,
        seeds=seeds,
        methods=list(methods),
        elapsed_seconds=time.perf_counter() - started,
    )
    (out / "adaptation_protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df_sum
