"""Position-and-translation-speed arrival observer; no motor command authority."""
from dataclasses import dataclass, asdict
import numpy as np
from common.go2w.localization import DT


@dataclass
class PointArrivalParameters:
    position_limit_m: float = .05
    speed_limit_mps: float = .04
    velocity_filter_s: float = .12


class PointArrival:
    """Reach the goal position at approximately zero translation speed once.

    Heading, yaw rate, confidence, navigation phase and dwell are irrelevant.
    This observer ends an episode; it never changes the neural motor command.
    """
    def __init__(self, parameters=None):
        self.p = parameters or PointArrivalParameters()
        self.velocity = np.zeros(2)
        self.last = {}

    def reached(self, position, speed, goal):
        return bool(np.linalg.norm(np.asarray(position)[:2]-np.asarray(goal)[:2]) < self.p.position_limit_m
                    and speed < self.p.speed_limit_mps)

    def update(self, pose, velocity_world, goal):
        self.velocity += (1-np.exp(-DT/self.p.velocity_filter_s))*(np.asarray(velocity_world)-self.velocity)
        distance = float(np.linalg.norm(pose[:2]-goal[:2]))
        speed = float(np.linalg.norm(self.velocity))
        blocked = (int(distance >= self.p.position_limit_m) << 1) | (int(speed >= self.p.speed_limit_mps) << 4)
        self.last = dict(completion_blocked=blocked, completion_distance_m=distance,
            completion_speed_mps=speed)
        return blocked == 0

    def parameters(self):
        return asdict(self.p)
