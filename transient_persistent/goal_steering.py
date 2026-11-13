"""Persistent goal expression and PFL steering on the registered heading front end.

Westeinde et al., Nature 2024, doi:10.1038/s41586-024-07039-2,
equations 8--10 and the authors' abstract model: shifted heading/goal inputs,
ELU, PFL3 direct and PFL2/PFL3 -> DNa03 -> DNa02 pathways. Twelve uniform
units per population and fixed direction-grid normalization are engineering
choices. We use the published abstract weight ratios, not MaleCNS weights.
Waypoint storage and the planner's motor-expression gate are robot extensions.
"""
from dataclasses import asdict, dataclass
import numpy as np
from common.go2w.navigation import wrap


@dataclass
class SteeringParameters:
    units: int = 12
    heading_gain: float = 2.
    yaw_limit: float = .95
    pfl2_weight: float = 4.
    indirect_weight: float = 12.


def normalized_elu(value, bounds):
    x = 2*(value-bounds[0])/(bounds[1]-bounds[0])-1
    y = np.where(x >= 0, x, np.expm1(np.minimum(x, 0.)))
    return (y-np.expm1(-1.))/(1.-np.expm1(-1.))


class GoalSteering:
    """Both comparators keep a waypoint while motion expression is paused.

    predict() is stateless, so the common planner can roll out either policy.
    command() alone updates the actual goal and records population activity.
    """
    def __init__(self, method='pfl', parameters=None):
        self.method, self.p = method, parameters or SteeringParameters()
        self.goal = None
        self.preferred = np.arange(self.p.units)*2*np.pi/self.p.units
        self.last = {}
        if method == 'pfl':
            # No trajectory statistics: normalize once over possible angles.
            h, g = np.meshgrid(np.linspace(-np.pi, np.pi, 128, endpoint=False),
                               np.linspace(-np.pi, np.pi, 64, endpoint=False))
            cells = self.populations(h, g)
            p2, right, left = cells.mean(axis=-1)
            d3 = np.r_[right.ravel()+self.p.pfl2_weight*p2.ravel(),
                       left.ravel()+self.p.pfl2_weight*p2.ravel()]
            self.d3_bounds = (float(d3.min()), float(d3.max()))
            d3r = normalized_elu(right+self.p.pfl2_weight*p2, self.d3_bounds)
            d3l = normalized_elu(left+self.p.pfl2_weight*p2, self.d3_bounds)
            d2 = np.r_[(right+self.p.indirect_weight*d3r).ravel(),
                       (left+self.p.indirect_weight*d3l).ravel()]
            self.d2_bounds = (float(d2.min()), float(d2.max()))
            self.scale = self.p.heading_gain/float(self.raw(0., .001)[0]/.001)

    def populations(self, heading, goal):
        # Paper uses clockwise angles; MuJoCo/navigation use counterclockwise.
        h, g = -np.asarray(heading)[..., None], -np.asarray(goal)[..., None]
        shifts = (np.pi, np.deg2rad(67.5), -np.deg2rad(67.5))
        return np.stack([normalized_elu(np.cos(h-self.preferred+shift)+
                         np.cos(g-self.preferred), (-2., 2.)) for shift in shifts])

    def raw(self, heading, goal):
        cells = self.populations(heading, goal)
        p2, right, left = cells.mean(axis=-1)
        d3r = normalized_elu(right+self.p.pfl2_weight*p2, self.d3_bounds)
        d3l = normalized_elu(left+self.p.pfl2_weight*p2, self.d3_bounds)
        d2r = normalized_elu(right+self.p.indirect_weight*d3r, self.d2_bounds)
        d2l = normalized_elu(left+self.p.indirect_weight*d3l, self.d2_bounds)
        return d2l-d2r, cells, np.stack([d3r, d3l, d2r, d2l])

    def predict(self, heading, goal):
        turn = (self.scale*self.raw(heading, goal)[0] if self.method == 'pfl'
                else self.p.heading_gain*wrap(np.asarray(goal)-heading))
        return np.clip(turn, -self.p.yaw_limit, self.p.yaw_limit)

    def command(self, pose, waypoint, moving):
        if moving: self.goal = np.asarray(waypoint).copy()
        angle = (float(np.arctan2(*(self.goal-pose[:2])[::-1])) if self.goal is not None else float(pose[2]))
        turn = float(self.predict(pose[2], angle))
        cells = self.raw(pose[2], angle)[1] if self.method == 'pfl' else np.zeros((3, self.p.units))
        self.last = dict(goal_heading=angle, goal_error=float(wrap(angle-pose[2])),
                         expression=bool(moving), populations=cells, turn=turn if moving else 0.)
        return turn if moving else 0.

    def budget(self):
        return dict(method=self.method, parameters=asdict(self.p), waypoint_scalars=2,
                    pfl_units=3*self.p.units if self.method == 'pfl' else 0,
                    goal_units=self.p.units if self.method == 'pfl' else 0,
                    descending_units=4 if self.method == 'pfl' else 0,
                    normalization_grid=[128, 64] if self.method == 'pfl' else None,
                    gradient_updates=0)
