"""Goal-marker arrival observer; no motor command authority."""
from dataclasses import dataclass, asdict
import numpy as np
from common.go2.localization import DT

GOAL_MARKER_RADIUS_M = .08  # radius spanning the existing 16 cm goal cross
ARRIVAL_MODE = 'goal_marker_overlap'


def goal_reached(position, goal, radius=GOAL_MARKER_RADIUS_M):
    """Planar center enters the marker disk; shared NumPy/Torch predicate."""
    delta = position[..., :2]-goal[..., :2]
    return (delta*delta).sum(-1) <= radius*radius


@dataclass
class PointArrivalParameters:
    position_limit_m: float = GOAL_MARKER_RADIUS_M
    velocity_filter_s: float = .12


class PointArrival:
    """Enter the goal marker once, without requiring a stop.

    Translation speed, heading, yaw rate, confidence and dwell are irrelevant.
    This observer ends an episode; it never changes the neural motor command.
    """
    def __init__(self, parameters=None):
        self.p = parameters or PointArrivalParameters()
        self.velocity = np.zeros(2)
        self.last = {}

    def reached(self, position, goal):
        return bool(goal_reached(np.asarray(position), np.asarray(goal), self.p.position_limit_m))

    def update(self, pose, velocity_world, goal):
        self.velocity += (1-np.exp(-DT/self.p.velocity_filter_s))*(np.asarray(velocity_world)-self.velocity)
        distance = float(np.linalg.norm(pose[:2]-goal[:2]))
        speed = float(np.linalg.norm(self.velocity))
        blocked = int(not self.reached(pose, goal)) << 1
        self.last = dict(completion_blocked=blocked, completion_distance_m=distance,
            completion_speed_mps=speed)
        return blocked == 0

    def parameters(self):
        return asdict(self.p)
