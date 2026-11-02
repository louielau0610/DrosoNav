"""Direct-to-goal local DWA defined by docs/experiment_plan.md section 5."""
import math
import numpy as np
from .core import Command, Limits

PRESETS = {
    'balanced': (.45, .20, .25, .10),
    'clearance': (.35, .15, .40, .10),
    'progress': (.55, .20, .15, .10),
}
PARAMETERS = dict(acceleration_v=2., acceleration_w=12.76, window_s=.05,
                  prediction_s=2., integration_s=.1, samples_v=7, samples_w=21,
                  body_radius_m=.235, margin_m=.03, braking_mps2=.6,
                  unknown_weight=.20)

class DWAPolicy:
    def __init__(self, preset='balanced'):
        self.weights = PRESETS[preset]
        self.preset = preset
        self.limits = Limits()
        self.frame = None

    def reset(self):
        self.frame = None

    def close(self):
        pass

    def configure_limits(self, limits):
        self.limits = limits

    def observe(self, frame):
        self.frame = frame

    def command(self, ranges, angles, pose, goal):
        if self.frame is None:
            raise ValueError('DWA requires measured odometry velocity')
        p, limits = PARAMETERS, self.limits
        mv, mw = self.frame.measured_twist
        vlo, vhi = max(-limits.reverse_v, mv-p['acceleration_v']*p['window_s']), min(limits.max_v, mv+p['acceleration_v']*p['window_s'])
        wlo, whi = max(-limits.max_w, mw-p['acceleration_w']*p['window_s']), min(limits.max_w, mw+p['acceleration_w']*p['window_s'])
        info = dict(source='dwa_local', preset=self.preset, connectome_used=False,
                    velocity_window=[vlo, vhi, wlo, whi])
        if vlo > vhi or wlo > whi:
            return Command(), dict(info, admissible=0)
        vv, ww = np.meshgrid(np.linspace(vlo, vhi, p['samples_v']), np.linspace(wlo, whi, p['samples_w']), indexing='ij')
        v, w = vv.ravel(), ww.ravel()
        t = np.arange(0., p['prediction_s']+p['integration_s']/2, p['integration_s'])
        # Exact constant-twist integration avoids heading-dependent Euler error.
        phase = w[:, None]*t
        x = v[:, None]*t*np.sinc(phase/np.pi)
        y = v[:, None]*t*np.sin(phase/2)*np.sinc(phase/(2*np.pi))
        raw = np.asarray(self.frame.ranges)
        available = np.ones(len(raw), bool) if self.frame.planned_missing is None else ~np.asarray(self.frame.planned_missing, bool)
        hits = available & np.isfinite(raw) & (raw >= self.frame.range_min) & (raw <= self.frame.range_max)
        radians = np.deg2rad(angles)
        obstacles = np.column_stack((raw[hits]*np.cos(radians[hits]), raw[hits]*np.sin(radians[hits])))
        clearance = np.full(len(v), np.inf)
        # Process one trajectory time slice at a time; do not retain candidate traces.
        for j in range(len(t)):
            if len(obstacles):
                d = np.hypot(x[:, j, None]-obstacles[:, 0], y[:, j, None]-obstacles[:, 1]).min(axis=1)
                clearance = np.minimum(clearance, d-p['body_radius_m']-p['margin_m'])
        admissible = clearance > v*v/(2*p['braking_mps2'])
        dx, dy = goal[0]-pose[0], goal[1]-pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        gx, gy = c*dx+s*dy, -s*dx+c*dy
        goal_cost = np.clip(np.hypot(gx-x[:, -1], gy-y[:, -1])/max(math.hypot(dx, dy), .25), 0, 1)
        heading_cost = abs((np.arctan2(gy-y[:, -1], gx-x[:, -1])-phase[:, -1]+np.pi)%(2*np.pi)-np.pi)/np.pi
        clearance_cost = np.clip(1-clearance/.65, 0, 1)
        speed_cost = (.15-v)/.27
        unknown = np.zeros(len(v))
        if (~available).any():
            bearing = np.rad2deg(np.arctan2(y[:, 1:], x[:, 1:]))
            # Scan indices are uniform in the service contract. Nearest angular bin
            # preserves the actual missing sector rather than interpolating it away.
            delta = abs((bearing[:, :, None]-angles[None, None, :]+180)%360-180)
            missing = (~available)[delta.argmin(axis=2)]
            moved = np.hypot(x[:, 1:], y[:, 1:]) > 1e-9
            unknown = (missing & moved).sum(axis=1)/np.maximum(1, moved.sum(axis=1))
        costs = sum(weight*term for weight, term in zip(self.weights, (goal_cost, heading_cost, clearance_cost, speed_cost)))+p['unknown_weight']*unknown
        info['admissible'] = int(admissible.sum())
        if not admissible.any():
            return Command(), info
        best = int(np.argmin(np.where(admissible, costs, np.inf)))
        return Command(float(v[best]), float(w[best])), dict(info, cost=float(costs[best]), unknown_fraction=float(unknown[best]))
