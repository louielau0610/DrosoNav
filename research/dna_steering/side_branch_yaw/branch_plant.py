"""Isolated side-branch Go2Plant subclasses for decoding and low-level reachability probes.

Does NOT modify mainline research/dna_steering/go2/control.py or policy.py.
"""
import numpy as np
import mujoco
from ..go2.control import Go2Plant, Settings, ReferencePolicy, SIDE, HIP, ik


class BranchGo2Plant(Go2Plant):
    """Configurable isolated subclass of Go2Plant for side-branch interface probes."""
    def __init__(self, variant="mainline_unidirectional", visual=False):
        settings = Settings()
        if variant == "branch_b3_duty58":
            settings.duty = 0.58
        super().__init__(settings=settings, visual=visual)
        self.variant = variant

    def low_level(self, activity, time, standing=False):
        if self.variant in ("mainline_unidirectional", "branch_b3_duty58"):
            return super().low_level(activity, time, standing=standing)
        c, m, d = self.c, self.model, self.data
        rotation, angles, velocity, omega = self.body_state()
        _, stance, cosine, lift = self.gait(time)
        if standing:
            stance[:], cosine[:], lift[:] = True, 0.0, 0.0
        self.filtered_activity += (1.0 - np.exp(-c.control_dt / 0.08)) * (activity - self.filtered_activity)
        short, extend = self.filtered_activity.T

        if self.variant in ("branch_b1_bistride", "branch_b4_bistride_lateral"):
            # Bidirectional S decoding: S in (0.6, 1.0] smoothly reverses longitudinal stride amplitude down to -0.02
            longitudinal = c.scale * (-0.03 * short + (0.03 - 0.05 * short + 0.04 * extend) * cosine)
        else:
            longitudinal = c.scale * (-0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * cosine)

        feet = HIP.copy()
        feet[:, 0] += 0.02 + 0.04 * velocity[0] + longitudinal
        feet[:, 1] += SIDE * 0.0955 + 0.05 * velocity[1]

        if self.variant in ("branch_b2_lateral", "branch_b4_bistride_lateral"):
            # Derive left-right stride asymmetry purely from S/P primitives (still goal-blind in low level)
            stride_drive = (1.0 - short) + extend
            left_drive = 0.5 * (stride_drive[0] + stride_drive[1])
            right_drive = 0.5 * (stride_drive[2] + stride_drive[3])
            yaw_intent_proxy = np.clip(right_drive - left_drive, -1.0, 1.0)
            front_sign = np.array([1.0, -1.0, 1.0, -1.0])
            feet[:, 1] += 0.016 * front_sign * yaw_intent_proxy * cosine

        feet[:, 2] = -c.height + 0.022 + lift
        yaw = angles[2]
        yaw_rotation = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
        )
        feet = feet @ (yaw_rotation.T @ rotation)
        qref = ik(feet)
        qref = np.clip(qref, m.jnt_range[self.joints, 0] + 0.02, m.jnt_range[self.joints, 1] - 0.02)
        dqref = np.clip((qref - self.last_qref) / c.control_dt, -15.0, 15.0)
        self.last_qref = qref.copy()
        tau = c.kp * (qref - d.qpos[self.qadr]) + c.kd * (dqref - d.qvel[self.vadr]) + d.qfrc_bias[self.vadr]
        active = np.flatnonzero(stance)
        offsets = d.site_xpos[self.sites] - d.subtree_com[self.base]
        matrix = np.stack([np.ones(len(active)), offsets[active, 1], -offsets[active, 0]])
        vertical = self.mass * (9.81 + 60.0 * (c.height - d.qpos[2]) - 8.0 * self.velocity[5])
        moments = -100.0 * angles[:2] - 8.0 * omega[:2]
        forces = np.linalg.lstsq(matrix, np.r_[vertical, moments], rcond=None)[0]
        forces = np.clip(forces, 0.0, self.mass * 9.81)
        for j, force in zip(active, forces):
            mujoco.mj_jacSite(m, d, self.jac, None, int(self.sites[j]))
            tau[j] -= self.jac[2, self.vadr[j]] * force
        target = np.zeros(m.nu)
        target[self.act] = tau
        return np.clip(target, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]), feet, stance


class BranchResponsivePolicy(ReferencePolicy):
    """Matched causal S/P policy for each side-branch decoding variant."""
    def __init__(self, variant="mainline_unidirectional"):
        settings = Settings()
        if variant == "branch_b3_duty58":
            settings.duty = 0.58
        super().__init__(settings=settings)
        self.variant = variant

    def __call__(self, obs):
        g = obs[0][0]
        demand = 0.5 * g[5]
        error = 0.5 * g[6]
        yaw = np.clip(3.6 * g[0] - 0.35 * g[4], -2.2, 2.2)
        moving = np.clip(demand / 0.12, 0.0, 1.0)
        feedforward = 0.046 * np.tanh(demand / 0.05) + moving * 0.06 * np.minimum(1.0, abs(yaw))
        if self.variant in ("branch_b1_bistride", "branch_b4_bistride_lateral"):
            foot_speed = np.clip(demand + feedforward + 0.45 * error - SIDE * 0.38 * yaw, -0.18, 1.2)
            amplitude = np.clip(foot_speed * self.c.duty / (2.0 * self.c.frequency * self.c.scale), -0.02, 0.07)
            short = np.clip((0.03 - amplitude) / 0.05, 0.0, 1.0)
            extend = np.clip((amplitude - (0.03 - 0.05 * short)) / 0.04, 0.0, 1.0)
        else:
            foot_speed = np.clip(demand + feedforward + 0.45 * error - SIDE * 0.38 * yaw, 0.0, 1.2)
            amplitude = np.clip(foot_speed * self.c.duty / (2.0 * self.c.frequency * self.c.scale), 0.0, 0.07)
            short = np.clip(1.0 - amplitude / 0.03, 0.0, 1.0)
            extend = np.clip((amplitude - 0.03) / 0.04, 0.0, 1.0)
        self.activity = np.stack([short, extend], -1)[None]
        return self.activity
