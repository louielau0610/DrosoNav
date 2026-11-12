"""Causal, explicitly simulated proprioception for the local control study.

No contact state, friction, payload, actuator gain or body truth velocity enters
this interface. Localization is the existing declared external-pose assumption.
"""
from collections import deque
from dataclasses import dataclass, asdict

import numpy as np

from common.go2.navigation import DT, wrap


@dataclass
class ProprioConfig:
    delay_steps: int = 1
    joint_position_std_rad: float = .002
    joint_velocity_std_rps: float = .03
    accelerometer_std_mps2: float = .08
    gyro_std_rps: float = .008


class Proprioception:
    """50 Hz encoder/IMU packets, delayed 20 ms; independent paired noise.

    Samples are collected BEFORE the next policy action. Prior action targets
    are software-known commands and travel with their corresponding packet.
    IMU acceleration is specific force, NOT gravity-corrected true acceleration.
    """
    def __init__(self, seed, config=None):
        self.config = config or ProprioConfig()
        self.rng = np.random.default_rng(seed + 190031)
        self.queue = deque()

    def sample(self, base):
        c, r = self.config, self.rng
        packet = dict(
            q=base.data.qpos[base.qadr].copy() + r.normal(0, c.joint_position_std_rad, 12),
            dq=base.data.qvel[base.vadr].copy() + r.normal(0, c.joint_velocity_std_rps, 12),
            acc=base.data.sensor("imu_acc").data.copy() + r.normal(0, c.accelerometer_std_mps2, 3),
            gyro=base.data.sensor("imu_gyro").data.copy() + r.normal(0, c.gyro_std_rps, 3),
            joint_target=base.target_q.copy(),
            joint_velocity_target=base.target_v.copy(),
            previous_action=base.last_action.copy())
        self.queue.append(packet)
        if len(self.queue) <= c.delay_steps:
            return None
        return self.queue.popleft()

    def metadata(self):
        return dict(**asdict(self.config), period_s=DT, synthetic=True,
                    hardware_validated=False, torque_measurement_used=False)


FEATURE_NAMES = ["error_v", "error_w", "previous_command_v", "previous_command_w",
                 "estimated_v", "estimated_w", "joint_tracking_rms", "joint_tracking_left_right",
                 "joint_tracking_front_rear", "joint_tracking_spread", "velocity_tracking_rms",
                 "velocity_tracking_left_right", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y",
                 "leg_position_rms", "leg_velocity_rms", "previous_target_joint_rms"]


def features(desired, observed, packet, previous_command):
    """Leg encoder/target features; old wheel-feature regressors are incompatible."""
    q, dq = np.asarray(packet["q"]), np.asarray(packet["dq"])
    tracking = (np.asarray(packet["joint_target"])-q).reshape(4, 3)
    velocity = (np.asarray(packet["joint_velocity_target"])-dq).reshape(4, 3)
    rms = lambda x: np.sqrt(np.mean(x*x, axis=-1))
    position_error, velocity_error = rms(tracking), rms(velocity)
    lr = lambda x: x[[1, 3]].mean()-x[[0, 2]].mean()
    return np.r_[np.asarray(desired)-observed["twist"], previous_command, observed["twist"],
                 rms(tracking.ravel()), lr(position_error), position_error[:2].mean()-position_error[2:].mean(),
                 position_error.std(), rms(velocity.ravel()), lr(velocity_error), packet["acc"], packet["gyro"][:2],
                 rms(q), rms(dq), rms(np.asarray(packet["joint_target"]))]


def causal_history(x, horizons=(5, 20)):
    """Current values plus trailing 100/400 ms means; no centered filtering."""
    x = np.asarray(x)
    pieces = [x]
    prefix = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    end = np.arange(1, len(x) + 1)
    for horizon in horizons:
        start = np.maximum(0, end - horizon)
        pieces.append((prefix[end] - prefix[start]) / (end - start)[:, None])
    return np.concatenate(pieces, axis=1)


class HeadingCues:
    """Two simulated landmark-heading sources: 25 Hz and 40 ms delay.

    This is a declared observation model, not image processing. Distortions
    are applied at acquisition and are never returned as labels or variances.
    Missing packets/visibility and timestamps are observable to every method.
    """
    def __init__(self, seed):
        self.rng=np.random.default_rng(seed+280031)
        self.queue=deque()

    def sample(self, yaw, step, offsets=(0.,0.), noise=(.03,.03), visible=(True,True)):
        if step%2==0:
            values=wrap(yaw+np.asarray(offsets)+self.rng.normal(0.,noise,2))
            valid=np.asarray(visible,dtype=bool)
            self.queue.append(dict(step=step,yaw=np.where(valid,values,0.),valid=valid.copy()))
        ready=[]
        while self.queue and self.queue[0]['step']<=step-2:
            ready.append(self.queue.popleft())
        return ready
