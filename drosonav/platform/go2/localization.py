"""Declared delayed simulation sensors; no navigation decisions or hardware access."""

from collections import deque
from dataclasses import dataclass
import numpy as np

DT = 0.02


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass
class SensorConfig:
    period_steps: int = 2
    delay_steps: int = 2
    position_std_m: float = 0.002
    yaw_std_rad: float = 0.003
    gyro_std_rps: float = 0.008
    velocity_filter_s: float = 0.12


class Localization:
    """25 Hz pose, 40 ms latency, finite-difference velocity, 50 Hz gyro.

    Pose packets are timestamped and delayed before differentiation; no use of
    true base linear velocity. Constant-velocity prediction compensates packet
    age. Sensor RNG is independent of physics/controller and paired by seed.
    """

    def __init__(self, config, seed):
        self.config = config
        self.rng = np.random.default_rng(seed + 70001)
        self.queue = deque()
        self.last = None
        self.velocity_world = np.zeros(2)

    def update(self, pose, gyro_z, step):
        c = self.config
        if step % c.period_steps == 0:
            noisy = np.asarray(pose).copy()
            noisy[:2] += self.rng.normal(0, c.position_std_m, 2)
            noisy[2] = wrap(noisy[2] + self.rng.normal(0, c.yaw_std_rad))
            self.queue.append((step, noisy))
        while self.queue and self.queue[0][0] <= step - c.delay_steps:
            packet = self.queue.popleft()
            if self.last is not None:
                interval = (packet[0] - self.last[0]) * DT
                measured = (packet[1][:2] - self.last[1][:2]) / interval
                self.velocity_world += (1 - np.exp(-interval / c.velocity_filter_s)) * (
                    measured - self.velocity_world
                )
            self.last = packet
        gyro = gyro_z + self.rng.normal(0, c.gyro_std_rps)
        if self.last is None:
            return None
        age = (step - self.last[0]) * DT
        observed = self.last[1].copy()
        observed[:2] += age * self.velocity_world
        observed[2] = wrap(observed[2] + age * gyro)
        forward = np.array([np.cos(observed[2]), np.sin(observed[2])])
        return dict(
            pose=observed, twist=np.array([self.velocity_world @ forward, gyro]), packet_age_s=age
        )


def sensor_reading(base):
    """Declared synthetic sensor boundary. Evaluation truth stays elsewhere."""
    rot = base.data.xmat[base.base_id].reshape(3, 3)
    pose = np.r_[base.data.qpos[:2], np.arctan2(rot[1, 0], rot[0, 0])]
    return pose, float(base.data.sensor("imu_gyro").data[2])
