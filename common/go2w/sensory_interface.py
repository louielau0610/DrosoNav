"""Causal, explicitly simulated proprioception for the local control study.

No contact state, friction, payload, actuator gain or body truth velocity enters
this interface. Localization is the existing declared external-pose assumption.
"""
from collections import deque
from dataclasses import dataclass, asdict

import numpy as np

from common.go2w.navigation import DT, wrap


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
            q=base.data.qpos[base.qadr[:12]].copy() + r.normal(0, c.joint_position_std_rad, 12),
            dq=base.data.qvel[base.vadr].copy() + r.normal(0, c.joint_velocity_std_rps, 16),
            acc=base.data.sensor("imu_acc").data.copy() + r.normal(0, c.accelerometer_std_mps2, 3),
            gyro=base.data.sensor("imu_gyro").data.copy() + r.normal(0, c.gyro_std_rps, 3),
            wheel_target=base.target_v[12:].copy(),
            previous_action=base.last_action.copy())
        self.queue.append(packet)
        if len(self.queue) <= c.delay_steps:
            return None
        return self.queue.popleft()

    def metadata(self):
        return dict(**asdict(self.config), period_s=DT, synthetic=True,
                    hardware_validated=False, torque_measurement_used=False)


# A wheel's angular speed alone is not a body-speed estimator: leg motion and
# slip both matter. Radius is an engineering nominal, not privileged state.
NOMINAL_WHEEL_RADIUS_M = .09
FEATURE_NAMES = ["error_v", "error_w", "previous_command_v", "previous_command_w",
                 "estimated_v", "estimated_w", "wheel_body_difference",
                 "wheel_left_right_difference", "wheel_front_rear_difference",
                 "wheel_spread", "motor_tracking_mean", "motor_tracking_left_right",
                 "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y",
                 "leg_position_rms", "leg_velocity_rms", "previous_target_wheel_mean"]


def features(desired, observed, packet, previous_command):
    """Inputs contain only values available at this control tick."""
    wheel = packet["dq"][12:] * NOMINAL_WHEEL_RADIUS_M
    target = packet["wheel_target"] * NOMINAL_WHEEL_RADIUS_M
    tracking = target - wheel
    lr = lambda x: float(np.mean(x[[1, 3]]) - np.mean(x[[0, 2]]))
    return np.r_[np.asarray(desired) - observed["twist"], previous_command,
                 observed["twist"], wheel.mean() - observed["twist"][0], lr(wheel),
                 wheel[:2].mean() - wheel[2:].mean(), wheel.std(), tracking.mean(),
                 lr(tracking), packet["acc"], packet["gyro"][:2],
                 np.sqrt(np.mean(packet["q"]**2)), np.sqrt(np.mean(packet["dq"][:12]**2)),
                 target.mean()]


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
