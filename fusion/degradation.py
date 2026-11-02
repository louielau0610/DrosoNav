"""Single progress-triggered degradation event, timed exclusively in simulation time."""
import math
import numpy as np

def missing_sectors(angles, missing):
    """Closed angular intervals including each missing ray's half-bin footprint."""
    angles = np.asarray(angles, float)
    indices = np.flatnonzero(missing)
    if not len(indices):
        return []
    half = abs(float(angles[1]-angles[0]))/2
    chunks = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
    return [(float(angles[g[0]]-half), float(angles[g[-1]]+half)) for g in chunks]

def interpolate_observed(target, angles, values, sectors):
    """Interpolate each observed interval separately; absent input remains NaN."""
    target, angles = np.asarray(target), np.asarray(angles)
    result = np.full(target.shape, np.nan)
    edges = [-np.inf]+[edge for interval in sorted(sectors) for edge in interval]+[np.inf]
    for lo, hi in zip(edges[::2], edges[1::2]):
        source = (angles > lo) & (angles < hi)
        destination = (target > lo) & (target < hi)
        if source.any():
            result[destination] = np.interp(target[destination], angles[source], np.asarray(values)[source])
    return result

class Degradation:
    def __init__(self, protocol, spawn, goal):
        self.protocol = protocol
        self.goal = goal
        self.initial_distance = math.dist(spawn[:2], goal)
        self.started = self.restored = None
        self.trigger_pose = None

    def update(self, stamp, pose):
        p = self.protocol
        if p['kind'] == 'none':
            return False
        if self.started is None and self.initial_distance-math.dist(pose[:2], self.goal) >= p['trigger_goal_distance_reduction_m']:
            self.started, self.trigger_pose = stamp, list(pose)
        if self.started is not None and self.restored is None and stamp-self.started >= p['duration_s']-1e-9:
            self.restored = stamp
        return self.started is not None and self.restored is None

    def mask(self, angles):
        p = self.protocol
        return abs((np.asarray(angles)-p['center_deg']+180)%360-180) <= p['width_deg']/2

    def record(self):
        return dict(protocol=self.protocol, perturbation_triggered=self.started is not None,
                    actual_start_s=self.started, actual_restore_s=self.restored,
                    trigger_pose=self.trigger_pose)
