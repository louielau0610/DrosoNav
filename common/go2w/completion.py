"""Observed completion margin; this is not a probabilistic safety guarantee."""
from dataclasses import dataclass, asdict
import numpy as np
from common.go2w.navigation import DT, wrap


@dataclass
class CompletionParameters:
    position_limit_m: float = .05
    position_margin_m: float = .008
    heading_limit_rad: float = .10
    heading_sigma_multiplier: float = 2.
    speed_limit_mps: float = .025
    yaw_rate_limit_rps: float = .05
    velocity_filter_s: float = .12
    dwell_s: float = 1.


class ObservedCompletion:
    def __init__(self, parameters=None):
        self.p = parameters or CompletionParameters()
        self.duration = 0.
        self.velocity = np.zeros(2)
        self.last = {}

    def update(self, pose, velocity_world, yaw_rate, heading_variance, goal, terminal):
        p = self.p
        distance = float(np.linalg.norm(pose[:2]-goal[:2]))
        # Position differentiation is already noisy while stationary. Smooth
        # its signed vector, not its positive norm (which has a noise floor).
        # The longer observed dwell accommodates both velocity-filter delays.
        self.velocity += (1-np.exp(-DT/p.velocity_filter_s))*(np.asarray(velocity_world)-self.velocity)
        heading_bound = abs(wrap(pose[2]-goal[2]))+p.heading_sigma_multiplier*np.sqrt(heading_variance)
        good = (terminal and distance+p.position_margin_m < p.position_limit_m
            and heading_bound < p.heading_limit_rad
            and np.linalg.norm(self.velocity) < p.speed_limit_mps
            and abs(yaw_rate) < p.yaw_rate_limit_rps)
        self.duration = self.duration+DT if good else 0.
        self.last = dict(observed_dwell_s=self.duration, heading_bound_rad=float(heading_bound))
        return self.duration >= p.dwell_s-1e-12

    def parameters(self):
        return asdict(self.p)
