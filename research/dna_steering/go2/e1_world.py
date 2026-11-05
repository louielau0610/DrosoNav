"""E1 causal response objective, same-domain responsive teacher and privileged shooting.

Original Go2Plant, Settings, ReferencePolicy, policy.py and E0 modules remain unchanged.
"""
import copy
import time
import numpy as np
import mujoco
from .control import Go2Plant, Settings, ReferencePolicy, SIDE
from .e0_world import FAMILIES, DURATION, NumpyPolicy, task_metrics as e0_task_metrics

E0_TUNED_GAINS = [
    0.9426728217327778,
    0.4536702500416539,
    1.0494846739065962,
    0.03055190095069826,
    0.1839318447240433,
]


class ResponsiveReferencePolicy(ReferencePolicy):
    """Causal same-observation, same-S/P-domain teacher with unlocked yaw authority."""
    def __init__(self, params=None):
        super().__init__()
        # [k_yaw, d_yaw, limit, feedforward, speed_gain, k_diff, clip_trim]
        self.params = np.asarray(
            params if params is not None else [3.6, 0.35, 2.2, 0.046, 0.45, 0.38, 0.35],
            dtype=float,
        )

    def reset(self, n=1):
        pass

    def __call__(self, obs):
        g = obs[0][0]
        demand = 0.5 * g[5]
        error = 0.5 * g[6]
        k_yaw, d_yaw, limit, ff_gain, speed_gain, k_diff, clip_trim = self.params
        yaw = np.clip(k_yaw * g[0] - d_yaw * g[4], -limit, limit)
        base = demand + ff_gain * np.tanh(demand / 0.05) + speed_gain * error
        raw_speed = base - SIDE * k_diff * yaw
        # When inner leg clips at 0 during moving turns, trim outer excess to preserve forward speed
        if demand > 0.02 and clip_trim > 0.0:
            inner_clip = max(0.0, -(base - k_diff * abs(yaw)))
            outer_mask = (SIDE * np.sign(yaw)) < 0.0
            raw_speed = np.where(outer_mask, raw_speed - clip_trim * inner_clip, raw_speed)
        foot_speed = np.clip(raw_speed, 0.0, 1.2)
        amplitude = np.clip(foot_speed * self.c.duty / (2.0 * self.c.frequency * self.c.scale), 0.0, 0.07)
        short = np.clip(1.0 - amplitude / 0.03, 0.0, 1.0)
        extend = np.clip((amplitude - 0.03) / 0.04, 0.0, 1.0)
        self.activity = np.stack([short, extend], -1)[None]
        return self.activity


class PhaseModulatedReferencePolicy(ResponsiveReferencePolicy):
    """Causal same-observation S/P policy adding gait-phase S modulation on inner legs."""
    def __init__(self, params=None, phase_gain=0.60):
        super().__init__(params)
        self.phase_gain = float(phase_gain)

    def __call__(self, obs):
        super().__call__(obs)
        g, loc = obs[0][0], obs[1][0]
        k_yaw, d_yaw, limit = self.params[:3]
        yaw = np.clip(k_yaw * g[0] - d_yaw * g[4], -limit, limit)
        sin_u = loc[:, 3]
        inner = np.maximum(0.0, SIDE * np.sign(yaw)) * np.minimum(1.0, abs(yaw))
        short = self.activity[0, :, 0].copy()
        extend = self.activity[0, :, 1].copy()
        phase_gate = np.clip(0.5 * (1.0 - sin_u), 0.0, 1.0)
        short = np.where(inner > 0.1, (1.0 - self.phase_gain) * short + self.phase_gain * phase_gate, short)
        self.activity = np.stack([np.clip(short, 0.0, 1.0), extend], -1)[None]
        return self.activity


class PrivilegedShootingTeacher:
    """Privileged short-horizon physical shooting in the unchanged S/P domain.

    Uses full MuJoCo state snapshots (MjData, torque, last_qref, filtered_activity)
    under the CURRENT exogenous command only (never accesses future events).
    Explicitly marked as a privileged reachability/supervision tool, not a deployed baseline.
    """
    privileged = True

    def __init__(self, horizon_steps=8, hold_steps=4):
        self.horizon_steps = int(horizon_steps)
        self.hold_steps = int(hold_steps)
        self.scratch = None
        self.base_policy = ResponsiveReferencePolicy()
        self.cached_mode = (1.0, 0.0, 0.35)
        self.steps_left = 0

    def reset(self, n=1):
        self.cached_mode = (1.0, 0.0, 0.35)
        self.steps_left = 0

    def _clone_state(self, src, dst):
        dst.c.motor_tau = src.c.motor_tau
        dst.c.friction = src.c.friction
        dst.phase0 = src.phase0
        dst.model.geom_friction[dst.geoms, 0] = src.model.geom_friction[src.geoms, 0]
        mujoco.mj_copyData(dst.data, src.model, src.data)
        dst.torque[:] = src.torque
        dst.last_qref = src.last_qref.copy()
        dst.filtered_activity[:] = src.filtered_activity

    def _action_for_mode(self, obs, yaw_scale, phase_gain, trim):
        p = ResponsiveReferencePolicy([3.6 * yaw_scale, 0.35, 2.4, 0.046, 0.45, 0.38 * yaw_scale, trim])
        act = p(obs)[0].copy()
        if phase_gain > 0.0:
            g, loc = obs[0][0], obs[1][0]
            yaw = np.clip(3.6 * yaw_scale * g[0] - 0.35 * g[4], -2.4, 2.4)
            inner = np.maximum(0.0, SIDE * np.sign(yaw)) * np.minimum(1.0, abs(yaw))
            phase_gate = np.clip(0.5 * (1.0 - loc[:, 3]), 0.0, 1.0)
            act[:, 0] = np.where(inner > 0.1, (1.0 - phase_gain) * act[:, 0] + phase_gain * phase_gate, act[:, 0])
        return np.clip(act, 0.0, 1.0)

    def select_action(self, plant, obs, heading, speed, t):
        g = obs[0][0]
        if abs(g[0]) < 0.06 and abs(g[6]) < 0.04:
            act = self.base_policy(obs)[0].copy()
            self.activity = act[None]
            return act
        if self.steps_left > 0:
            self.steps_left -= 1
            act = self._action_for_mode(obs, *self.cached_mode)
            self.activity = act[None]
            return act
        if self.scratch is None:
            self.scratch = Go2Plant()

        modes = [
            (1.0, 0.0, 0.35),
            (1.25, 0.0, 0.35),
            (1.45, 0.0, 0.20),
            (1.15, 0.55, 0.35),
            (1.40, 0.65, 0.20),
            (0.80, 0.0, 0.50),
        ]
        _, angles0, _, _ = plant.body_state()
        yaw0 = angles0[2]
        req = float(np.arctan2(np.sin(heading - yaw0), np.cos(heading - yaw0)))
        dir_sign = np.sign(req) if abs(req) > 1e-4 else 1.0
        best_score = float("inf")
        best_mode = modes[0]
        neutral = np.tile([1.0, 0.0], (4, 1))

        for mode in modes:
            self._clone_state(plant, self.scratch)
            sim_t = t
            speed_err_acc = 0.0
            posture_acc = 0.0
            fell = False
            for _ in range(self.horizon_steps):
                sim_obs = self.scratch.observe(heading, speed, sim_t)
                cand = self._action_for_mode(sim_obs, *mode)
                ramp = min(sim_t / 0.8, 1.0)
                applied = (1.0 - ramp) * neutral + ramp * cand
                for half in range(2):
                    tau, _, _ = self.scratch.low_level(applied, sim_t + half * 0.01)
                    for _ in range(5):
                        self.scratch.step(tau)
                sim_t += 0.02
                _, ang, vel, _ = self.scratch.body_state()
                if self.scratch.data.qpos[2] < 0.18 or np.max(np.abs(ang[:2])) > 0.75:
                    fell = True
                    break
                speed_err_acc += abs(vel[0] - speed)
                posture_acc += float(np.mean(np.abs(ang[:2])))
            if fell:
                continue
            _, ang_end, _, _ = self.scratch.body_state()
            dyaw = float(np.arctan2(np.sin(ang_end[2] - yaw0), np.cos(ang_end[2] - yaw0)))
            progress = dir_sign * dyaw
            target_prog = min(abs(req), 0.44 * self.horizon_steps * 0.02)
            deficit = max(0.0, target_prog - progress)
            overshoot = max(0.0, progress - abs(req) - 0.02)
            mean_v_err = speed_err_acc / self.horizon_steps
            if speed < 0.02 and abs(req) > 0.15:
                mean_v_err = max(0.0, mean_v_err - 0.055)
            score = 3.5 * deficit + 2.5 * overshoot + 1.2 * mean_v_err + 0.25 * (posture_acc / self.horizon_steps)
            if score < best_score:
                best_score = score
                best_mode = mode

        self.cached_mode = best_mode
        self.steps_left = self.hold_steps - 1
        act = self._action_for_mode(obs, *best_mode)
        self.activity = act[None]
        return act


def e1_worlds(seed, count, training=True):
    """Generate causal event worlds with fresh seeds disjoint from E0."""
    rng = np.random.default_rng(seed)
    result = []
    for j in range(count):
        family = FAMILIES[j % 5]
        sign = 1 if j % 2 else -1
        first, second = float(rng.uniform(1.65, 2.15)), float(rng.uniform(3.55, 4.05))
        angle = float(rng.uniform(0.45, 0.65)) * sign
        initial_speed = 0.12 if family in ("speed_switch", "combined") else 0.18
        if family == "turn_start" and (j // 5) % 2 == 0:
            initial_speed = 0.0
        events = []
        if family == "speed_switch":
            events = [dict(time=first, speed=0.28), dict(time=second, speed=0.18)]
        elif family == "turn_start":
            events = [dict(time=first, heading=angle)]
        elif family == "reversal":
            events = [dict(time=first, heading=angle), dict(time=second, heading=-0.8 * angle)]
        elif family == "turn_stop":
            second = first + float(rng.uniform(0.55, 0.85))
            events = [dict(time=first, heading=angle), dict(time=second, hold_heading=True)]
        else:
            events = [
                dict(time=first, heading=angle, speed=0.28),
                dict(time=second, heading=-0.8 * angle, speed=0.16),
            ]
        setting = dict(
            motor_tau=float(rng.uniform(0.006, 0.012)) if training else 0.008,
            friction=float(rng.uniform(0.65, 0.95)) if training else 0.8,
        )
        case = dict(
            id=f"e1_{seed}_{j:03d}",
            base_id=f"e1_{seed}_{j:03d}",
            family=family,
            phase0=float(rng.uniform(0.0, 1.0)),
            initial_speed=initial_speed,
            events=events,
            settings=setting,
            changes=[],
        )
        if training and j % 4 == 1:
            case["changes"] = [
                dict(
                    time=float(rng.uniform(2.45, 2.9)),
                    leg=int(rng.integers(4)),
                    foot_friction=0.12,
                    end=4.65,
                )
            ]
        elif training and j % 4 == 2:
            case["changes"] = [dict(time=float(rng.uniform(2.45, 2.9)), motor_tau=0.014)]
        result.append(case)
    return result


def e1_confirmation_worlds(seed=843301):
    """Independent confirmation worlds generated only after E1 training is frozen."""
    bases = e1_worlds(seed, 10, training=False)
    result = []
    for j, base in enumerate(bases):
        for mirror in (0, 1):
            for phase in (0, 1):
                for condition in ("nominal", "motor", "traction", "combined"):
                    case = copy.deepcopy(base)
                    case.update(
                        id=f'{base["id"]}_m{mirror}_p{phase}_{condition}',
                        mirror=mirror,
                        phase_pair=phase,
                        condition=condition,
                    )
                    case["phase0"] = (base["phase0"] + 0.5 * phase + 0.5 * mirror) % 1.0
                    if mirror:
                        for event in case["events"]:
                            if "heading" in event:
                                event["heading"] *= -1
                    leg = (j % 2) + 2 * mirror
                    onset = 2.45 + 0.06 * (j % 3)
                    if condition in ("motor", "combined"):
                        case["changes"].append(dict(time=onset + 0.10, motor_tau=0.022 if j % 2 else 0.026))
                    if condition in ("traction", "combined"):
                        case["changes"].append(dict(time=onset, leg=leg, foot_friction=0.05, end=4.75))
                    result.append(case)
    return result


def response_metrics(trace, case, actual_seconds, wall_seconds, physical_steps):
    """Compute all E0 metrics plus the repaired E1 causal response metrics and objective."""
    result = e0_task_metrics(trace, case, actual_seconds, wall_seconds, physical_steps)
    t = trace["time"]
    valid = trace["valid"].astype(bool)
    dt = 0.02
    common = valid & (t >= 0.8)
    yaw_unwrapped = np.unwrap(trace["body"][:, 5])
    yaw_rate = trace["body"][:, 11]
    vx = trace["body"][:, 6]
    target_speed = trace["target_speed"]
    target_heading = trace["target_heading"]

    events = trace["resolved_events"] + [
        dict(e, unobserved=True) for e in case["events"][len(trace["resolved_events"]) :]
    ]
    deficits_05 = []
    deficits_15 = []
    rel_heading_iaes = []
    prestop_deficits = []
    poststop_holds = []

    for idx, event in enumerate(events):
        te = event["time"]
        if event.get("unobserved"):
            deficits_05.append(1.0)
            deficits_15.append(1.0)
            rel_heading_iaes.append(1.5)
            continue
        at = min(int(round(te / dt)), len(t) - 1)
        origin_yaw = float(trace["body_before"][at, 5])
        next_stop_time = None
        if idx + 1 < len(events) and events[idx + 1].get("hold_heading"):
            next_stop_time = events[idx + 1]["time"]

        if event.get("hold_heading"):
            w_mask = (t >= te) & (t < te + 1.5) & valid
            if w_mask.any():
                hold_err = float(
                    np.abs(
                        np.arctan2(
                            np.sin(target_heading[w_mask] - trace["body"][w_mask, 5]),
                            np.cos(target_heading[w_mask] - trace["body"][w_mask, 5]),
                        )
                    ).mean()
                )
                rate_mask = (t >= te + 0.14) & (t < te + 1.5) & valid
                rate_err = float(np.abs(yaw_rate[rate_mask]).mean()) if rate_mask.any() else 0.0
                poststop_holds.append(hold_err / 0.10 + 0.5 * rate_err / 0.15)
            continue

        if "heading" in event:
            cmd_heading = float(event["heading"])
            req_change = float(np.arctan2(np.sin(cmd_heading - origin_yaw), np.cos(cmd_heading - origin_yaw)))
            direction = np.sign(req_change) if abs(req_change) > 1e-4 else 1.0
            req_mag = max(abs(req_change), 0.35)

            disp = direction * (yaw_unwrapped - yaw_unwrapped[at])
            idx_05 = min(max(0, int(round((te + 0.5) / dt)) - 1), len(t) - 1)
            prog_05 = float(disp[idx_05]) if valid[idx_05] else 0.0
            target_05 = min(0.11, 0.22 * req_mag)
            deficits_05.append(max(0.0, target_05 - prog_05) / 0.11)

            if next_stop_time is not None:
                idx_stop = min(max(0, int(round(next_stop_time / dt)) - 1), len(t) - 1)
                prog_stop = float(disp[idx_stop]) if valid[idx_stop] else 0.0
                target_stop = min(0.14, 0.28 * req_mag)
                prestop_deficits.append(max(0.0, target_stop - prog_stop) / 0.14)
            else:
                idx_15 = min(max(0, int(round((te + 1.5) / dt)) - 1), len(t) - 1)
                prog_15 = float(disp[idx_15]) if valid[idx_15] else 0.0
                target_15 = min(0.38, 0.72 * req_mag)
                overshoot = max(0.0, prog_15 - abs(req_change) - 0.08) / 0.20
                deficits_15.append(max(0.0, target_15 - prog_15) / 0.38 + 0.5 * overshoot)

                w_15 = (t >= te) & (t < te + 1.5) & valid
                if w_15.any():
                    rem_err = np.abs(
                        np.arctan2(
                            np.sin(cmd_heading - trace["body"][w_15, 5]),
                            np.cos(cmd_heading - trace["body"][w_15, 5]),
                        )
                    )
                    rel_heading_iaes.append(float((rem_err * dt).sum()) / req_mag)

    if common.any():
        raw_v_err = np.abs(vx[common] - target_speed[common])
        active_stand_turn = (target_speed[common] < 0.02) & (np.abs(trace["error"][common]) > 0.15)
        adj_v_err = np.where(active_stand_turn, np.maximum(0.0, raw_v_err - 0.055), raw_v_err)
        pivot_adj_speed_mae = float(adj_v_err.mean())
    else:
        pivot_adj_speed_mae = 0.5

    d05 = float(np.mean(deficits_05)) if deficits_05 else 0.0
    d15 = float(np.mean(deficits_15)) if deficits_15 else 0.0
    d_prestop = float(np.mean(prestop_deficits)) if prestop_deficits else 0.0
    d_poststop = float(np.mean(poststop_holds)) if poststop_holds else 0.0
    rel_h_iae = float(np.mean(rel_heading_iaes)) if rel_heading_iaes else 0.0

    speed_event_cost = 0.35 * (
        result["penalized_early_speed_iae"] / 0.06 + result["penalized_late_speed_iae"] / 0.12
    )
    if case["family"] == "speed_switch":
        speed_event_cost = 0.65 * (
            result["penalized_early_speed_iae"] / 0.04 + result["penalized_late_speed_iae"] / 0.08
        )

    posture = float(np.abs(trace["body"][common, 3:5]).mean()) if common.any() else 0.9
    height = float(np.maximum(0.0, 0.27 - trace["body"][common, 2]).mean()) if common.any() else 0.27
    fall = bool(result["fall"])

    turn_response_cost = (
        0.90 * d05 + 1.10 * d15 + 0.70 * rel_h_iae + 0.85 * d_prestop + 0.45 * d_poststop
    )
    whole_cost = 0.25 * (pivot_adj_speed_mae / 0.05) + 0.15 * (result["heading_mae"] / 0.25)

    response_cost = float(
        turn_response_cost
        + speed_event_cost
        + whole_cost
        + 0.10 * posture / 0.20
        + 0.20 * height / 0.05
        + 0.02 * result["mechanical_work"] / (149.17 * 0.2 * DURATION)
        + 0.02 * result["activity_change"] / (0.05**2)
        + 20.0 * fall
        + 10.0 * (1.0 - actual_seconds / DURATION)
    )

    if case["family"] == "speed_switch":
        response_pass = bool(
            not fall
            and result["early_speed_iae"] < 0.055
            and result["late_speed_iae"] < 0.08
            and result["heading_mae"] < 0.08
        )
    elif case["family"] == "turn_stop":
        response_pass = bool(
            not fall
            and d_prestop < 0.25
            and result["response_delay"] <= 0.65
            and pivot_adj_speed_mae <= 0.06
        )
    else:
        response_pass = bool(
            not fall
            and result["directed_yaw_05"] >= 0.075
            and result["directed_yaw_15"] >= 0.28
            and result["response_delay"] <= 0.60
            and pivot_adj_speed_mae <= 0.06
        )

    result.update(
        response_cost=response_cost,
        progress_deficit_05=d05,
        progress_deficit_15=d15,
        prestop_deficit=d_prestop,
        poststop_hold_cost=d_poststop,
        event_relative_heading_iae=rel_h_iae,
        pivot_adjusted_speed_mae=pivot_adj_speed_mae,
        response_pass=response_pass,
    )
    return result


def e1_rollout(actor, case, plant=None, collect=True, teacher_policy=None, video=None):
    """Execute a 6.4s physical episode in Go2Plant and compute E0 + E1 metrics."""
    start = time.perf_counter()
    plant = plant or Go2Plant(visual=video is not None)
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
    heading = 0.0
    speed = case["initial_speed"]
    event_index = 0
    resolved = []
    records = []
    teacher = teacher_policy if teacher_policy is not None else ResponsiveReferencePolicy()
    previous_raw = neutral.copy()
    teacher_previous = neutral.copy()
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
        for change in case["changes"]:
            if "motor_tau" in change:
                plant.c.motor_tau = change["motor_tau"] if t >= change["time"] else case["settings"]["motor_tau"]
            if "leg" in change:
                plant.model.geom_friction[plant.geoms[change["leg"]], 0] = (
                    change["foot_friction"] if change["time"] <= t < change["end"] else c.friction
                )
        if i % 2 == 0:
            obs = plant.observe(heading, speed, t)
            filtered_before = plant.filtered_activity.copy()
            _, before_angles, before_v, before_w = plant.body_state()
            body_before = np.r_[plant.data.qpos[:3], before_angles, before_v, before_w]
            if isinstance(actor, PrivilegedShootingTeacher):
                raw = actor.select_action(plant, obs, heading, speed, t)
            elif isinstance(actor, ReferencePolicy):
                actor(obs)
                raw = actor.activity[0].copy()
            else:
                raw = actor(obs).copy()
            if collect and isinstance(actor, (ReferencePolicy, PrivilegedShootingTeacher)):
                label = raw.copy()
            elif collect:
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
                ramp=ramp,
                positive_work=0.0,
            )
            previous_raw = raw.copy()
            teacher_previous = label.copy()
        tau, _, _ = plant.low_level(activity, t)
        for _ in range(5):
            plant.step(tau)
            physical_steps += 1
            record["positive_work"] += (
                float(np.maximum(plant.torque[plant.act] * plant.data.qvel[plant.vadr], 0.0).sum()) * c.dt
            )
        if i % 2 == 1:
            _, angles, velocity, omega = plant.body_state()
            fall = bool(plant.data.qpos[2] < 0.17 or abs(angles[:2]).max() > 0.9)
            force = np.zeros(4)
            wrench = np.empty(6)
            if collect:
                for k, con in enumerate(plant.data.contact):
                    if con.efc_address < 0:
                        continue
                    mujoco.mj_contactForce(plant.model, plant.data, k, wrench)
                    for leg, geom in enumerate(plant.geoms):
                        if geom in (con.geom1, con.geom2):
                            force[leg] += max(0.0, wrench[0])
            record.update(
                body=np.r_[plant.data.qpos[:3], angles, velocity, omega],
                error=float(np.arctan2(np.sin(heading - angles[2]), np.cos(heading - angles[2]))),
                speed_error=float(velocity[0] - speed),
                target_heading=heading,
                target_speed=speed,
                valid=1.0,
                fall=fall,
                filtered_after=plant.filtered_activity.copy(),
                joints=plant.data.qpos[plant.qadr].copy(),
                joint_velocity=plant.data.qvel[plant.vadr].copy(),
                torque=plant.torque[plant.act].copy(),
                qref=plant.last_qref.copy(),
                contact=plant.contact(),
                normal_force=force,
                foot_actual=plant.feet(),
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
    metric = response_metrics(trace, case, actual_seconds, time.perf_counter() - start, physical_steps)
    metric["teacher_queries"] = (
        int(trace["valid"].sum()) if collect or isinstance(actor, (ReferencePolicy, PrivilegedShootingTeacher)) else 0
    )
    return metric, trace
