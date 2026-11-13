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

    @property
    def position_acceptance_m(self):
        return self.position_limit_m-self.position_margin_m

    @property
    def position_control_m(self):
        # Leave one observation margin inside the declaration boundary.
        return self.position_acceptance_m-self.position_margin_m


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
        heading_error = abs(wrap(pose[2]-goal[2]))
        heading_bound = heading_error+p.heading_sigma_multiplier*np.sqrt(heading_variance)
        speed = float(np.linalg.norm(self.velocity))
        # Bits distinguish motion corrections from confidence and dwell waits.
        blocked = (int(not terminal) | (int(distance >= p.position_acceptance_m) << 1)
            | (int(heading_error >= p.heading_limit_rad) << 2)
            | (int(heading_error < p.heading_limit_rad and heading_bound >= p.heading_limit_rad) << 3)
            | (int(speed >= p.speed_limit_mps) << 4)
            | (int(abs(yaw_rate) >= p.yaw_rate_limit_rps) << 5))
        good = blocked == 0
        self.duration = self.duration+DT if good else 0.
        self.last = dict(observed_dwell_s=self.duration, heading_bound_rad=float(heading_bound),
            completion_blocked=blocked | (64 if good and self.duration < p.dwell_s-1e-12 else 0),
            completion_distance_m=distance, completion_speed_mps=speed,
            confirmation_only=bool(terminal and not (blocked & 55)))
        return self.duration >= p.dwell_s-1e-12

    def parameters(self):
        return asdict(self.p)
