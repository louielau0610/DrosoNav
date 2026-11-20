"""Obstacle-region completion and legacy goal diagnostics; no motor authority."""

from dataclasses import dataclass, asdict
import numpy as np
from common.go2.localization import DT
from common.go2.geometry import FOOTPRINT

GOAL_MARKER_RADIUS_M = 0.08  # radius spanning the existing 16 cm goal cross
ARRIVAL_MODE = "goal_marker_overlap"
OBSTACLE_SUCCESS_MODE = "obstacle_clearance"


def obstacle_tail_clearances(pose, start, goal, centers, half_sizes, yaws):
    """Signed tail-to-far-face gaps along the task direction, NumPy or Torch.

    These truth-based quantities are environment labels, never policy inputs.
    Leading batch dimensions broadcast; the penultimate object axis is retained.
    """
    if hasattr(pose, "new_tensor"):
        import torch

        convert = lambda value: torch.as_tensor(value, dtype=pose.dtype, device=pose.device)
        cosine, sine = torch.cos, torch.sin
    else:
        pose = np.asarray(pose)
        convert = np.asarray
        cosine, sine = np.cos, np.sin
    start, goal, centers, half_sizes, yaws = map(convert, (start, goal, centers, half_sizes, yaws))
    direction = goal[..., :2] - start[..., :2]
    direction = direction / ((direction * direction).sum(-1)[..., None] + 1e-20) ** 0.5
    dx, dy = direction[..., 0], direction[..., 1]
    c, s = cosine(pose[..., 2]), sine(pose[..., 2])
    tail = (
        (pose[..., :2] * direction).sum(-1)
        - FOOTPRINT[0] * abs(c * dx + s * dy)
        - FOOTPRINT[1] * abs(-s * dx + c * dy)
    )
    c, s = cosine(yaws), sine(yaws)
    extent = half_sizes[..., 0] * abs(c * dx[..., None] + s * dy[..., None]) + half_sizes[..., 1] * abs(
        -s * dx[..., None] + c * dy[..., None]
    )
    far_face = (centers * direction[..., None, :]).sum(-1) + extent
    return tail[..., None] - far_face


def obstacle_region_cleared(pose, start, goal, centers, half_sizes, yaws, initial_centers, valid=None):
    """Clear both the initial region exit and all current objects; no goal gate.

    A moving obstacle departing past a stationary robot cannot by itself count
    as traversal. Empty scenes are interface checks, not avoidance successes.
    """
    current = obstacle_tail_clearances(pose, start, goal, centers, half_sizes, yaws)
    initial = obstacle_tail_clearances(pose, start, goal, initial_centers, half_sizes, yaws)
    start_gaps = obstacle_tail_clearances(start, start, goal, initial_centers, half_sizes, yaws)
    if valid is None:
        return (current > 0.0).all(-1) & (initial > 0.0).all(-1) & (start_gaps <= 0.0).any(-1)
    cleared = ((current > 0.0) & (initial > 0.0)) | (~valid)
    return cleared.all(-1) & ((start_gaps <= 0.0) & valid).any(-1)


def goal_reached(position, goal, radius=GOAL_MARKER_RADIUS_M):
    """Planar center enters the marker disk; shared NumPy/Torch predicate."""
    delta = position[..., :2] - goal[..., :2]
    return (delta * delta).sum(-1) <= radius * radius


@dataclass
class PointArrivalParameters:
    position_limit_m: float = GOAL_MARKER_RADIUS_M
    velocity_filter_s: float = 0.12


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
        self.velocity += (1 - np.exp(-DT / self.p.velocity_filter_s)) * (
            np.asarray(velocity_world) - self.velocity
        )
        distance = float(np.linalg.norm(pose[:2] - goal[:2]))
        speed = float(np.linalg.norm(self.velocity))
        blocked = int(not self.reached(pose, goal)) << 1
        self.last = dict(
            completion_blocked=blocked, completion_distance_m=distance, completion_speed_mps=speed
        )
        return blocked == 0

    def parameters(self):
        return asdict(self.p)
