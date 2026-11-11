"""Bounded physical-target offsets, shared by ordinary and neural controls."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class AdapterLimits:
    leg_offset_rad: float = .04
    leg_rate_rad_s: float = .20
    wheel_offset_rad_s: float = 3.
    wheel_rate_rad_s2: float = 15.
    dt: float = .02


class BoundedTargetAdapter:
    def __init__(self, limits=None):
        self.limits = limits or AdapterLimits()
        if any(v <= 0 or not np.isfinite(v) for v in asdict(self.limits).values()):
            raise ValueError("Adapter limits must be finite and positive")
        self.request_leg = np.zeros(12)
        self.request_wheel = np.zeros(4)
        self.leg = np.zeros(12)
        self.wheel = np.zeros(4)
        self.last = {}

    def request(self, wheel=None, leg=None):
        leg = np.zeros(12) if leg is None else np.asarray(leg, dtype=float)
        wheel = np.zeros(4) if wheel is None else np.asarray(wheel, dtype=float)
        if leg.shape != (12,) or wheel.shape != (4,) or not np.isfinite(np.r_[leg, wheel]).all():
            raise ValueError("Expected finite 12 leg offsets and 4 wheel offsets")
        self.request_leg, self.request_wheel = leg.copy(), wheel.copy()

    def next_wheel_bounds(self):
        p = self.limits
        return (np.maximum(-p.wheel_offset_rad_s, self.wheel-p.dt*p.wheel_rate_rad_s2),
                np.minimum(p.wheel_offset_rad_s, self.wheel+p.dt*p.wheel_rate_rad_s2))

    def apply(self, nominal_q, nominal_v):
        p = self.limits
        q, v = np.asarray(nominal_q).copy(), np.asarray(nominal_v).copy()
        self.leg += np.clip(np.clip(self.request_leg, -p.leg_offset_rad, p.leg_offset_rad)-self.leg,
                            -p.dt*p.leg_rate_rad_s, p.dt*p.leg_rate_rad_s)
        low, high = self.next_wheel_bounds()
        self.wheel = np.clip(self.request_wheel, low, high)
        q[:12] += self.leg
        v[12:] += self.wheel
        self.last = dict(nominal_q=np.asarray(nominal_q).copy(), nominal_v=np.asarray(nominal_v).copy(),
                         requested_leg=self.request_leg.copy(), requested_wheel=self.request_wheel.copy(),
                         applied_leg=self.leg.copy(), applied_wheel=self.wheel.copy(),
                         applied_q=q.copy(), applied_v=v.copy())
        return q, v

    def metadata(self):
        return dict(limits=asdict(self.limits), stage="after policy inference, before PD",
                    history="raw policy action retained; actual targets returned to proprioception",
                    scope="bounded offsets; no gait switching or hardware acceptance claim")
