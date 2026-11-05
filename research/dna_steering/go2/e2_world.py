"""E2 unknown single-leg execution efficacy worlds, causal efficacy estimator and rollout engine.

Mainline policy.py, control.py, e0_*.py and e1_*.py remain completely unmodified.
Fault identities and efficacy parameters are strictly hidden from all deployed policies.
"""
import copy
import time
import numpy as np
import mujoco
from .control import Go2Plant, Settings, ReferencePolicy, SIDE, HIP, ik
from .e0_world import DURATION
from .e1_world import ResponsiveReferencePolicy, response_metrics

E2_FAMILIES = ("turn_start", "reversal", "combined", "speed_switch")
E2_CONDITIONS = ("nominal", "prop_loss", "brake_loss", "joint_paralysis")
E2_PROBE_CONDITIONS = ("nominal", "foot_slip", "prop_loss", "brake_loss", "joint_paralysis")

# Precompute standing neutral joint reference for joint_paralysis fault
_FEET0 = HIP.copy()
_FEET0[:, 0] -= 0.025
_FEET0[:, 1] += SIDE * 0.0955
_FEET0[:, 2] = -0.278
Q_STAND = ik(_FEET0)


class CausalEfficacyTracker:
    """Onboard causal estimator of per-leg S (braking) and P (extension) efficacy.

    Uses ONLY the standard (g, local) observation tuple from Go2Plant.observe()
    and the controller's own previous raw commands. Zero privileged information.
    """
    def __init__(self, rec_rate=0.022, err_gain_p=0.75, err_gain_s=0.78):
        self.rec_rate = float(rec_rate)
        self.err_gain_p = float(err_gain_p)
        self.err_gain_s = float(err_gain_s)
        self.reset()

    def reset(self):
        self.cmd_filt = np.tile([1.0, 0.0], (4, 1))
        self.prev_q_exp = np.zeros(4)
        self.prev_cos = np.ones(4)
        self.prev_s = np.ones(4)
        self.prev_p = np.zeros(4)
        self.eta_s = np.ones(4)
        self.eta_p = np.ones(4)
        self.step_count = 0
        self.first_detect_step = -1

    def update_from_obs(self, obs):
        """Update eta_s, eta_p at start of 20ms policy step using measured obs=(g, local)."""
        g, loc = obs[0][0], obs[1][0]
        q_actual = loc[:, 0]
        t_est = self.step_count * 0.02
        if t_est >= 0.84:
            raw_dq = q_actual - self.prev_q_exp
            # Trimmed middle-2 mean removes common-mode torso pitch shift using guaranteed healthy legs
            s_dq = np.sort(raw_dq)
            common_pitch = 0.5 * (s_dq[1] + s_dq[2])
            dq = raw_dq - common_pitch

            # Braking loss: S commanded high, foot fails to shift back by -0.5*S*(1+c) -> dq > 0
            b_err = np.maximum(0.0, dq - 0.105) * self.prev_s * (0.5 * (1.0 + self.prev_cos))

            # Propulsive/extension loss: (1-S) or P commanded high, foot under-extends -> dq < 0 during forward/TD phase
            jac_prop = -0.5 * (1.0 - self.prev_s) * (1.0 + self.prev_cos) - (0.04 / 0.06) * self.prev_p * self.prev_cos
            active_ext = (jac_prop < -0.17).astype(float)
            # Suppress false propulsive residual when an inner leg is actively runaway-accelerating the body
            b_gate = 1.0 if np.max(b_err) < 0.04 else 0.25
            p_err = b_gate * np.maximum(0.0, -dq - 0.105) * active_ext * np.clip(-jac_prop / 0.34, 0.0, 1.0)

            self.eta_p = np.clip(self.eta_p + self.rec_rate * (1.0 - self.eta_p) - self.err_gain_p * p_err, 0.05, 1.0)
            self.eta_s = np.clip(self.eta_s + self.rec_rate * (1.0 - self.eta_s) - self.err_gain_s * b_err, 0.05, 1.0)

            if self.first_detect_step < 0 and (np.min(self.eta_p) < 0.55 or np.min(self.eta_s) < 0.55):
                self.first_detect_step = self.step_count
        return self.eta_s.copy(), self.eta_p.copy()

    def record_command(self, obs, raw_activity):
        """Update internal 80ms filter model and one-step kinematic prediction after action selection."""
        g, loc = obs[0][0], obs[1][0]
        t_est = self.step_count * 0.02
        ramp = min(t_est / 0.8, 1.0)
        neutral = np.tile([1.0, 0.0], (4, 1))
        applied = (1.0 - ramp) * neutral + ramp * raw_activity
        rate = 1.0 - np.exp(-0.01 / 0.08)
        # Two 10ms low-level steps per 20ms policy step
        for _ in range(2):
            self.cmd_filt = self.cmd_filt + rate * (applied - self.cmd_filt)
        vx_now = 0.5 * g[2]
        cos_now = loc[:, 4]
        s_f, p_f = self.cmd_filt[:, 0], self.cmd_filt[:, 1]
        self.prev_q_exp = (0.04 * vx_now + 1.5 * (-0.03 * s_f + (0.03 - 0.03 * s_f + 0.04 * p_f) * cos_now)) / 0.09
        self.prev_cos = cos_now.copy()
        self.prev_s = s_f.copy()
        self.prev_p = p_f.copy()
        self.step_count += 1


class AdaptiveEfficacyTeacher(ResponsiveReferencePolicy):
    """Causal S/P reference controller that uses onboard CausalEfficacyTracker to re-coordinate legs.

    Supports decomposition modes:
    - 'uncompensated': ignores eta (pure ResponsiveReferencePolicy with balanced nominal authority)
    - 'fault_only': only adjusts the impaired leg's own S/P command (healthy legs clamped to nominal)
    - 'healthy_only': only re-coordinates the 3 healthy legs (impaired leg kept at nominal command)
    - 'full': re-coordinates both healthy legs and impaired leg using causal eta_s, eta_p
    - 'oracle': uses ground-truth efficacy deficits (privileged upper bound for Stage 1 probe only)
    """
    def __init__(self, mode="full", params=None):
        super().__init__(
            params if params is not None else [3.0, 0.35, 1.9, 0.046, 0.45, 0.28, 0.35]
        )
        self.mode = mode
        self.tracker = CausalEfficacyTracker()
        self.oracle_eta_s = np.ones(4)
        self.oracle_eta_p = np.ones(4)

    def reset(self, n=1):
        self.tracker.reset()
        self.oracle_eta_s = np.ones(4)
        self.oracle_eta_p = np.ones(4)

    def set_oracle_efficacy(self, eta_s, eta_p):
        self.oracle_eta_s = np.asarray(eta_s, dtype=float).copy()
        self.oracle_eta_p = np.asarray(eta_p, dtype=float).copy()

    def __call__(self, obs, eta_override=None):
        if eta_override is not None:
            eta_s, eta_p = np.asarray(eta_override[0], dtype=float), np.asarray(eta_override[1], dtype=float)
        else:
            eta_s, eta_p = self.tracker.update_from_obs(obs)
        if self.mode == "oracle":
            eta_s, eta_p = self.oracle_eta_s.copy(), self.oracle_eta_p.copy()

        # Nominal base command from ResponsiveReferencePolicy
        super().__call__(obs)
        nom_act = self.activity[0].copy()  # (4, 2): [:, 0]=S, [:, 1]=P
        act = nom_act.copy()

        if self.mode != "uncompensated":
            g = obs[0][0]
            v_err = 0.5 * g[6]  # target_speed - vx
            e_yaw = g[0]        # sin(heading - yaw)
            # Deadzone at eta >= 0.82 eliminates false-positive recruitment under nominal gait fluctuations
            def_p = np.clip((0.82 - eta_p) / 0.72, 0.0, 1.0)  # (4,)
            def_s = np.clip((0.82 - eta_s) / 0.72, 0.0, 1.0)  # (4,)

            # Desired propulsive drive on each leg in nominal command
            nom_ext = 0.5 * (1.0 - nom_act[:, 0]) + 0.67 * nom_act[:, 1]
            # Desired braking drive on each leg in nominal command
            nom_brk = nom_act[:, 0]

            # For each leg i, partner is i ^ 1 (same side: FL<->RL, FR<->RR)
            partner = np.array([1, 0, 3, 2])
            contra_0 = np.array([2, 2, 0, 0])
            contra_1 = np.array([3, 3, 1, 1])

            # 1. Cross-leg propulsive compensation:
            # When partner leg (i^1) has propulsive deficit (def_p[partner]) and was supposed to extend (nom_ext[partner]),
            # leg i takes over the missing propulsion on that side!
            unmet_partner_prop = def_p[partner] * np.clip(nom_ext[partner] / 0.35, 0.0, 1.2)
            # Also if contralateral side has propulsive deficit during a turn away from contralateral side,
            # this side (the inner pivot side) sharpens its braking S to assist the weakened outer turn torque!
            unmet_contra_prop = 0.5 * (
                def_p[contra_0] * np.clip(nom_ext[contra_0] / 0.35, 0.0, 1.2)
                + def_p[contra_1] * np.clip(nom_ext[contra_1] / 0.35, 0.0, 1.2)
            )

            # 2. Cross-leg braking compensation:
            # When partner leg (i^1) has braking deficit (def_s[partner]) and was supposed to brake (nom_brk[partner]),
            # leg i clamps S harder -> 1, P -> 0.
            unmet_partner_brk = def_s[partner] * np.clip((nom_brk[partner] - 0.35) / 0.5, 0.0, 1.2)
            # And contralateral (outer) legs boost P to overcome the runaway inner leg!
            unmet_contra_brk = 0.5 * (
                def_s[contra_0] * np.clip((nom_brk[contra_0] - 0.35) / 0.5, 0.0, 1.2)
                + def_s[contra_1] * np.clip((nom_brk[contra_1] - 0.35) / 0.5, 0.0, 1.2)
            )

            # Compute healthy-leg cross-leg adjustments (driven by OTHER legs' deficits)
            delta_s_cross = (
                -0.85 * unmet_partner_prop
                + 0.35 * unmet_contra_prop * (nom_brk > 0.5)
                + 0.80 * unmet_partner_brk
                - 0.55 * unmet_contra_brk
            )
            # Balance speed overshoot during brake_loss by trimming outer P boost if v_err < -0.04
            speed_guard = np.clip(1.0 + 4.0 * min(0.0, v_err + 0.04), 0.35, 1.0)
            delta_p_cross = (
                0.85 * unmet_partner_prop
                + 0.55 * unmet_contra_brk * speed_guard
                - 0.50 * unmet_partner_brk
            )

            # Compute self-leg adjustments (driven by THIS leg's own deficit)
            delta_s_self = -0.60 * def_p * nom_ext + 0.50 * def_s * nom_brk
            delta_p_self = 0.75 * def_p * nom_ext - 0.50 * def_s * nom_brk
            is_healthy = ((def_p < 0.35) & (def_s < 0.35)).astype(float)

            if self.mode == "fault_only":
                act[:, 0] = np.clip(nom_act[:, 0] + (1.0 - is_healthy) * delta_s_self, 0.0, 1.0)
                act[:, 1] = np.clip(nom_act[:, 1] + (1.0 - is_healthy) * delta_p_self, 0.0, 1.0)
            elif self.mode == "healthy_only":
                # Zero out self adjustment on the impaired leg; apply only cross-leg adjustments to healthy legs
                act[:, 0] = np.clip(nom_act[:, 0] + is_healthy * delta_s_cross, 0.0, 1.0)
                act[:, 1] = np.clip(nom_act[:, 1] + is_healthy * delta_p_cross, 0.0, 1.0)
            else:  # 'full' or 'oracle'
                act[:, 0] = np.clip(nom_act[:, 0] + is_healthy * delta_s_cross + 0.15 * (1.0 - is_healthy) * delta_s_self, 0.0, 1.0)
                act[:, 1] = np.clip(nom_act[:, 1] + is_healthy * delta_p_cross + 0.15 * (1.0 - is_healthy) * delta_p_self, 0.0, 1.0)

        self.tracker.record_command(obs, act)
        self.activity = act[None]
        return self.activity


def e2_worlds(seed, count, training=True):
    """Generate E2 multi-event worlds with unknown single-leg execution efficacy faults."""
    rng = np.random.default_rng(seed)
    result = []
    for j in range(count):
        family = E2_FAMILIES[j % len(E2_FAMILIES)]
        sign = 1 if j % 2 else -1
        first = float(rng.uniform(1.65, 2.05))
        second = float(rng.uniform(3.55, 3.95))
        angle = float(rng.uniform(0.42, 0.56)) * sign
        initial_speed = 0.14 if family in ("speed_switch", "combined") else 0.18
        if family == "turn_start" and (j // 4) % 2 == 1:
            initial_speed = 0.08
        if family == "speed_switch":
            events = [dict(time=first, speed=0.26, heading=0.25 * sign), dict(time=second, speed=0.16, heading=0.0)]
        elif family == "turn_start":
            events = [dict(time=first, heading=angle)]
        elif family == "reversal":
            events = [dict(time=first, heading=angle), dict(time=second, heading=-0.8 * angle)]
        else:  # combined
            events = [
                dict(time=first, heading=angle, speed=0.25),
                dict(time=second, heading=-0.8 * angle, speed=0.16),
            ]
        setting = dict(
            motor_tau=float(rng.uniform(0.007, 0.011)) if training else 0.008,
            friction=float(rng.uniform(0.70, 0.90)) if training else 0.8,
        )
        # Assign fault condition and leg
        if training:
            cond = E2_CONDITIONS[j % len(E2_CONDITIONS)]
            # Pair fault leg with turn direction so faults hit outer propulsion and inner braking
            if cond in ("prop_loss", "joint_paralysis"):
                # Outer side for first turn (sign > 0 -> left turn -> outer is right legs 2,3; sign < 0 -> outer is left legs 0,1)
                outer_base = 2 if sign > 0 else 0
                leg = outer_base + int((j // 2) % 2)
            elif cond == "brake_loss":
                inner_base = 0 if sign > 0 else 2
                leg = inner_base + int((j // 2) % 2)
            else:
                leg = int(j % 4)
            onset = float(rng.uniform(1.05, 1.25))
            fault = dict(mode=cond, leg=leg, onset=onset, end=6.4, severity=0.10)
        else:
            cond = E2_CONDITIONS[j % len(E2_CONDITIONS)]
            outer_base = 2 if sign > 0 else 0
            inner_base = 0 if sign > 0 else 2
            leg = (inner_base if cond == "brake_loss" else outer_base) + int((j // 2) % 2)
            fault = dict(mode=cond, leg=leg, onset=1.10, end=6.4, severity=0.10)

        case = dict(
            id=f"e2_{seed}_{j:03d}",
            base_id=f"e2_{seed}_{j:03d}",
            family=family,
            condition=cond,
            fault_leg=fault["leg"],
            fault=fault,
            phase0=float(rng.uniform(0.0, 1.0)),
            initial_speed=initial_speed,
            events=events,
            settings=setting,
            changes=[],
        )
        result.append(case)
    return result


def e2_diagnostic_worlds(seed=910101):
    """Stage 1 diagnostic worlds: 8 base scenarios x 2 mirrors x 5 fault conditions = 80 scenarios."""
    bases = e2_worlds(seed, 8, training=False)
    result = []
    for j, base in enumerate(bases):
        for mirror in (0, 1):
            for cond in E2_PROBE_CONDITIONS:
                case = copy.deepcopy(base)
                if mirror:
                    for ev in case["events"]:
                        if "heading" in ev:
                            ev["heading"] *= -1
                first_h = case["events"][0].get("heading", 0.45 * (1 if mirror == 0 else -1))
                sign = 1 if first_h >= 0 else -1
                outer_base = 2 if sign > 0 else 0
                inner_base = 0 if sign > 0 else 2
                f_leg = (inner_base if cond == "brake_loss" else outer_base) + (j % 2)
                case.update(
                    id=f'{base["id"]}_m{mirror}_{cond}_leg{f_leg}',
                    base_id=base["id"],
                    mirror=mirror,
                    condition=cond,
                    fault_leg=f_leg,
                    phase0=(base["phase0"] + 0.5 * mirror) % 1.0,
                    fault=dict(mode=cond, leg=f_leg, onset=1.10, end=6.4, severity=0.10),
                )
                result.append(case)
    return result


def e2_confirmation_worlds(seed=943301):
    """Independent confirmation set: 8 base worlds x 2 mirrors x 2 front/rear leg pairs x 4 conditions = 128 scenarios."""
    bases = e2_worlds(seed, 8, training=False)
    result = []
    for j, base in enumerate(bases):
        for mirror in (0, 1):
            for pair_idx in (0, 1):  # 0=front (FL/FR), 1=rear (RL/RR)
                for cond in E2_CONDITIONS:
                    case = copy.deepcopy(base)
                    if mirror:
                        for ev in case["events"]:
                            if "heading" in ev:
                                ev["heading"] *= -1
                    first_h = case["events"][0].get("heading", 0.45 * (1 if mirror == 0 else -1))
                    sign = 1 if first_h >= 0 else -1
                    outer_base = 2 if sign > 0 else 0
                    inner_base = 0 if sign > 0 else 2
                    f_leg = (inner_base if cond == "brake_loss" else outer_base) + pair_idx
                    case.update(
                        id=f'{base["id"]}_m{mirror}_fb{pair_idx}_{cond}',
                        base_id=base["id"],
                        mirror=mirror,
                        phase_pair=pair_idx,
                        condition=cond,
                        fault_leg=f_leg,
                        phase0=(base["phase0"] + 0.5 * pair_idx + 0.5 * mirror) % 1.0,
                        fault=dict(mode=cond, leg=f_leg, onset=1.10, end=6.4, severity=0.10),
                    )
                    result.append(case)
    return result


def e2_metrics(trace, case, actual_seconds, wall_seconds, physical_steps):
    """Compute E1 response metrics plus E2 efficacy identification & cross-leg coordination metrics."""
    res = response_metrics(trace, case, actual_seconds, wall_seconds, physical_steps)
    t = trace["time"]
    valid = trace["valid"].astype(bool)
    fault = case.get("fault", dict(mode="nominal", leg=0, onset=1.10, end=6.4))
    f_mode = fault["mode"]
    f_leg = int(fault["leg"])
    partner_leg = f_leg ^ 1
    contra_legs = [j for j in range(4) if (j // 2) != (f_leg // 2)]

    # Active fault window after first event
    t1 = case["events"][0]["time"]
    active = valid & (t >= t1) & (t <= min(t1 + 1.5, fault["end"]))
    pre_event = valid & (t >= fault["onset"]) & (t < t1)

    if pre_event.any():
        yaw_u = np.unwrap(trace["body"][:, 5])
        idx_pre = np.flatnonzero(pre_event)
        pre_drift = float(abs(yaw_u[idx_pre[-1]] - yaw_u[idx_pre[0]]))
    else:
        pre_drift = 0.0

    if active.any():
        raw_act = trace["raw_activity"][active]  # (T_act, 4, 2)
        fault_S = float(raw_act[:, f_leg, 0].mean())
        fault_P = float(raw_act[:, f_leg, 1].mean())
        partner_S = float(raw_act[:, partner_leg, 0].mean())
        partner_P = float(raw_act[:, partner_leg, 1].mean())
        contra_S = float(raw_act[:, contra_legs, 0].mean())
        contra_P = float(raw_act[:, contra_legs, 1].mean())
        # Partner-to-fault differential recruitment on the same side
        same_side_P_diff = float(partner_P - fault_P)
        same_side_S_diff = float(partner_S - fault_S)
    else:
        fault_S = fault_P = partner_S = partner_P = contra_S = contra_P = 0.0
        same_side_P_diff = same_side_S_diff = 0.0

    # Efficacy identification metrics from recorded eta_s, eta_p
    eta_s_tr = trace.get("eta_s")
    eta_p_tr = trace.get("eta_p")
    id_correct = 0.0
    id_delay = 1.5
    id_contrast = 0.0
    eta_fault_mean = 1.0
    eta_healthy_mean = 1.0
    if eta_s_tr is not None and eta_p_tr is not None and active.any():
        es_mean = eta_s_tr[active].mean(0)  # (4,)
        ep_mean = eta_p_tr[active].mean(0)  # (4,)
        if f_mode in ("prop_loss", "joint_paralysis", "foot_slip"):
            id_correct = float(int(np.argmin(ep_mean)) == f_leg and ep_mean[f_leg] < 0.70)
            others = [ep_mean[j] for j in range(4) if j != f_leg]
            eta_fault_mean = float(ep_mean[f_leg])
            eta_healthy_mean = float(np.mean(others))
            id_contrast = float(eta_healthy_mean - eta_fault_mean)
            det_mask = valid & (t >= fault["onset"]) & (eta_p_tr[:, f_leg] < 0.60)
            if det_mask.any():
                id_delay = float(max(0.0, t[np.flatnonzero(det_mask)[0]] - fault["onset"]))
        elif f_mode == "brake_loss":
            id_correct = float(int(np.argmin(es_mean)) == f_leg and es_mean[f_leg] < 0.70)
            others = [es_mean[j] for j in range(4) if j != f_leg]
            eta_fault_mean = float(es_mean[f_leg])
            eta_healthy_mean = float(np.mean(others))
            id_contrast = float(eta_healthy_mean - eta_fault_mean)
            det_mask = valid & (t >= fault["onset"]) & (eta_s_tr[:, f_leg] < 0.60)
            if det_mask.any():
                id_delay = float(max(0.0, t[np.flatnonzero(det_mask)[0]] - fault["onset"]))
        else:  # nominal
            id_correct = float(np.min(ep_mean) >= 0.70 and np.min(es_mean) >= 0.70)
            eta_fault_mean = float(0.5 * (ep_mean[f_leg] + es_mean[f_leg]))
            eta_healthy_mean = float(0.5 * (ep_mean.mean() + es_mean.mean()))
            id_contrast = 0.0
            id_delay = 0.0

    res.update(
        condition=f_mode,
        fault_leg=f_leg,
        pre_event_drift_yaw=pre_drift,
        pre_event_yaw_drift=pre_drift,
        fault_leg_S=fault_S,
        fault_leg_P=fault_P,
        partner_leg_S=partner_S,
        partner_leg_P=partner_P,
        contra_legs_S=contra_S,
        contra_legs_P=contra_P,
        fault_S=fault_S,
        fault_P=fault_P,
        partner_S=partner_S,
        partner_P=partner_P,
        contra_S=contra_S,
        contra_P=contra_P,
        same_side_P_diff=same_side_P_diff,
        same_side_S_diff=same_side_S_diff,
        eta_fault_mean=eta_fault_mean,
        eta_healthy_mean=eta_healthy_mean,
        eta_separation=id_contrast,
        eta_id_correct=id_correct,
        eta_id_contrast=id_contrast,
        eta_id_delay=id_delay,
    )
    return res


def e2_rollout(actor, case, plant=None, collect=True, teacher_policy=None):
    """Execute a 6.4s physical episode in Go2Plant with unknown single-leg execution efficacy fault."""
    start = time.perf_counter()
    plant = plant or Go2Plant()
    plant.c.motor_tau = case["settings"]["motor_tau"]
    plant.c.friction = case["settings"]["friction"]
    plant.reset(case["phase0"])
    c = plant.c
    neutral = np.tile([1.0, 0.0], (4, 1))
    activity = neutral.copy()
    physical_steps = 0
    for _ in range(100):
        tau, _, _ = plant.low_level(activity, 0.0, standing=True)
        for _ in range(5):
            plant.step(tau)
            physical_steps += 1

    if hasattr(actor, "reset"):
        try:
            actor.reset(1)
        except TypeError:
            actor.reset()

    teacher = teacher_policy if teacher_policy is not None else AdaptiveEfficacyTeacher("full")
    if hasattr(teacher, "reset"):
        teacher.reset(1)

    # Standalone tracker for diagnostic logging even when actor has no internal tracker
    diag_tracker = CausalEfficacyTracker()

    fault = case.get("fault", dict(mode="nominal", leg=0, onset=1.10, end=6.4, severity=0.10))
    f_mode = fault["mode"]
    f_leg = int(fault["leg"])
    f_onset = float(fault["onset"])
    f_end = float(fault["end"])
    f_sev = float(fault.get("severity", 0.10))

    heading = 0.0
    speed = case["initial_speed"]
    event_index = 0
    resolved = []
    records = []
    previous_raw = neutral.copy()
    teacher_previous = neutral.copy()
    intended_filt = neutral.copy()
    filter_rate = 1.0 - np.exp(-c.control_dt / 0.08)

    for i in range(640):
        t = i * 0.01
        while i % 2 == 0 and event_index < len(case["events"]) and t + 1e-9 >= case["events"][event_index]["time"]:
            event = copy.deepcopy(case["events"][event_index])
            old = heading
            if event.get("hold_heading"):
                heading = float(plant.body_state()[1][2])
            heading = event.get("heading", heading)
            speed = event.get("speed", speed)
            event.update(time=t, heading_change=float(np.arctan2(np.sin(heading - old), np.cos(heading - old))))
            resolved.append(event)
            event_index += 1

        fault_active = (f_onset <= t < f_end) and (f_mode != "nominal")
        if f_mode == "foot_slip":
            plant.model.geom_friction[plant.geoms[f_leg], 0] = 0.04 if fault_active else c.friction

        if i % 2 == 0:
            obs = plant.observe(heading, speed, t)
            filtered_before = intended_filt.copy()
            _, before_angles, before_v, before_w = plant.body_state()
            body_before = np.r_[plant.data.qpos[:3], before_angles, before_v, before_w]

            # Update diagnostic tracker
            eta_s_obs, eta_p_obs = diag_tracker.update_from_obs(obs)

            # Set oracle efficacy if actor is oracle teacher
            if isinstance(actor, AdaptiveEfficacyTeacher) and actor.mode == "oracle":
                o_s = np.ones(4)
                o_p = np.ones(4)
                if fault_active:
                    if f_mode in ("prop_loss", "joint_paralysis", "foot_slip"):
                        o_p[f_leg] = f_sev
                    elif f_mode == "brake_loss":
                        o_s[f_leg] = f_sev
                actor.set_oracle_efficacy(o_s, o_p)

            # If actor supports healthy-leg clamping intervention, pass fault_leg
            if hasattr(actor, "fault_leg"):
                actor.fault_leg = f_leg if fault_active else -1

            if isinstance(actor, ReferencePolicy):
                actor(obs)
                raw = actor.activity[0].copy()
            else:
                raw = actor(obs).copy()

            if hasattr(actor, "eta_s") and hasattr(actor, "eta_p"):
                eta_s_obs = np.asarray(actor.eta_s).reshape(4).copy()
                eta_p_obs = np.asarray(actor.eta_p).reshape(4).copy()

            diag_tracker.record_command(obs, raw)

            if collect and isinstance(actor, ReferencePolicy):
                label = raw.copy()
            elif collect:
                if isinstance(teacher, AdaptiveEfficacyTeacher):
                    teacher(obs, eta_override=(eta_s_obs, eta_p_obs))
                else:
                    teacher(obs)
                label = teacher.activity[0].copy()
            else:
                label = raw.copy()

            ramp = min(t / 0.8, 1.0)
            activity = (1.0 - ramp) * neutral + ramp * raw
            _, _, next_cos, _ = plant.gait(t + 0.01)
            record = dict(
                time=t,
                sample_time=t + 0.02,
                body_before=body_before,
                global_obs=obs[0][0].copy(),
                local_obs=obs[1][0].copy(),
                teacher=label,
                teacher_history=teacher_previous.copy(),
                behavior_history=previous_raw.copy(),
                raw_activity=raw,
                applied_activity=activity.copy(),
                filtered_before=filtered_before,
                cosine_pair=np.stack([obs[1][0, :, 4], next_cos]),
                eta_s=eta_s_obs,
                eta_p=eta_p_obs,
                ramp=ramp,
                positive_work=0.0,
            )
            previous_raw = raw.copy()
            teacher_previous = label.copy()

        # Update intended filter state
        intended_filt = intended_filt + filter_rate * (activity - intended_filt)

        # Apply unknown single-leg execution efficacy fault to physical execution
        exec_activity = activity.copy()
        if fault_active:
            if f_mode == "prop_loss":
                exec_activity[f_leg, 0] = 1.0 - f_sev * (1.0 - exec_activity[f_leg, 0])
                exec_activity[f_leg, 1] = f_sev * exec_activity[f_leg, 1]
            elif f_mode == "brake_loss":
                exec_activity[f_leg, 0] = f_sev * exec_activity[f_leg, 0]

        tau, _, _ = plant.low_level(exec_activity, t)
        if fault_active and f_mode == "joint_paralysis":
            q_curr = plant.data.qpos[plant.qadr[f_leg, 1]]
            dq_curr = plant.data.qvel[plant.vadr[f_leg, 1]]
            tau_hold = (
                plant.c.kp * (Q_STAND[f_leg, 1] - q_curr)
                - plant.c.kd * dq_curr
                + plant.data.qfrc_bias[plant.vadr[f_leg, 1]]
            )
            tau[plant.act[f_leg, 1]] = 0.15 * tau[plant.act[f_leg, 1]] + 0.85 * tau_hold
            tau = np.clip(tau, plant.model.actuator_ctrlrange[:, 0], plant.model.actuator_ctrlrange[:, 1])

        for _ in range(5):
            plant.step(tau)
            physical_steps += 1
            record["positive_work"] += (
                float(np.maximum(plant.torque[plant.act] * plant.data.qvel[plant.vadr], 0.0).sum()) * c.dt
            )

        if i % 2 == 1:
            _, angles, velocity, omega = plant.body_state()
            fall = bool(plant.data.qpos[2] < 0.17 or abs(angles[:2]).max() > 0.9)
            record.update(
                body=np.r_[plant.data.qpos[:3], angles, velocity, omega],
                error=float(np.arctan2(np.sin(heading - angles[2]), np.cos(heading - angles[2]))),
                speed_error=float(velocity[0] - speed),
                target_heading=heading,
                target_speed=speed,
                valid=1.0,
                fall=fall,
                filtered_after=intended_filt.copy(),
            )
            records.append(record)
            if fall:
                break

    actual_seconds = (i + 1) * 0.01
    trace = {k: np.asarray([row[k] for row in records]) for k in records[0]}
    if len(records) < 320:
        n = 320 - len(records)
        for key, value in list(trace.items()):
            pad = np.repeat(value[-1:], n, axis=0)
            if key in ("valid", "positive_work"):
                pad[:] = 0
            trace[key] = np.concatenate([value, pad])
        trace["time"] = np.arange(320) * 0.02
    trace["resolved_events"] = resolved
    metric = e2_metrics(trace, case, actual_seconds, time.perf_counter() - start, physical_steps)
    metric["teacher_queries"] = int(trace["valid"].sum()) if collect else 0
    return metric, trace
