"""Bounded position offsets for the twelve leg joints, after policy inference."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class AdapterLimits:
    leg_offset_rad: float = .04
    leg_rate_rad_s: float = .20
    dt: float = .02


class BoundedTargetAdapter:
    def __init__(self, limits=None):
        self.limits = limits or AdapterLimits()
        self.request_leg = np.zeros(12)
        self.leg = np.zeros(12)
        self.last = {}

    def request(self, leg=None):
        leg = np.zeros(12) if leg is None else np.asarray(leg, dtype=float)
        if leg.shape != (12,) or not np.isfinite(leg).all():
            raise ValueError("Expected twelve finite leg position offsets")
        self.request_leg = leg.copy()

    def apply(self, nominal_q, nominal_v):
        p = self.limits
        q, v = np.asarray(nominal_q).copy(), np.asarray(nominal_v).copy()
        if q.shape != (12,) or v.shape != (12,):
            raise ValueError("Go2 targets must contain twelve leg joints")
        self.leg += np.clip(np.clip(self.request_leg, -p.leg_offset_rad, p.leg_offset_rad)-self.leg,
                            -p.dt*p.leg_rate_rad_s, p.dt*p.leg_rate_rad_s)
        q += self.leg
        self.last = dict(nominal_q=np.asarray(nominal_q).copy(), nominal_v=np.asarray(nominal_v).copy(),
                         requested_leg=self.request_leg.copy(), applied_leg=self.leg.copy(),
                         applied_q=q.copy(), applied_v=v.copy())
        return q, v

    def metadata(self):
        return dict(platform="go2", limits=asdict(self.limits), stage="after policy inference, before PD",
                    history="raw policy action retained; actual targets returned to proprioception")
