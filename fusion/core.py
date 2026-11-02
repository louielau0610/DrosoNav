"""ROS-independent sensor, mission and command contract. SI units; left turn positive."""
from dataclasses import dataclass, asdict
import math
import numpy as np

@dataclass(frozen=True)
class Command:
    v: float = 0.
    w: float = 0.

@dataclass(frozen=True)
class Frame:
    ranges: np.ndarray
    angles: np.ndarray  # degrees, robot frame
    pose: tuple         # x, y, yaw; odom frame
    stamp: float        # ROS/simulation time, seconds
    scan_stamp: float
    odom_stamp: float
    scan_received: float  # monotonic wall time
    odom_received: float
    range_min: float = .12
    range_max: float = 3.5
    measured_twist: tuple = (0.,0.)
    planned_missing: np.ndarray | None = None  # true only for explicitly planned unavailable rays

@dataclass(frozen=True)
class Limits:
    max_v: float = .15
    reverse_v: float = .12
    max_w: float = 1.
    stop_distance: float = .25
    slow_distance: float = .65
    goal_tolerance: float = .25
    freshness_s: float = .3

@dataclass(frozen=True)
class Decision:
    candidate: Command
    final: Command
    reason: str
    goal_epoch: int
    activity: dict

    def record(self):
        return asdict(self)

class Controller:
    """Owns goal lifecycle; safety can stop/slow but cannot invent a turn."""
    def __init__(self, model, limits=Limits()):
        self.model, self.limits = model, limits
        self.goal = None
        self.reached = False
        self.epoch = 0
        self.last_stamp = None
        self.clock_fault = False
        self.model_called = False

    def set_goal(self, goal):
        if len(goal) != 2 or not np.isfinite(goal).all():
            raise ValueError('Goal must be a finite odom-frame x,y')
        self.goal = tuple(map(float, goal))
        self.reached = False
        self.clock_fault = False
        self.last_stamp = None
        self.epoch += 1
        self.model.reset()
        if hasattr(self.model,"set_goal"):self.model.set_goal(self.goal)

    def tick(self, frame, wall_now):
        self.model_called = False
        zero = Command()
        def stop(reason):
            return Decision(zero, zero, reason, self.epoch, {})
        if self.goal is None:
            return stop('no_goal')
        if self.reached:
            return stop('goal_latched')
        if not np.isfinite([frame.stamp,wall_now,*frame.pose,*frame.measured_twist]).all():
            return stop('invalid_pose_or_clock')
        if self.last_stamp is not None and frame.stamp < self.last_stamp:
            self.clock_fault = True
        self.last_stamp = frame.stamp
        if self.clock_fault:
            return stop('clock_rollback_requires_new_goal')
        for stamp, received in [(frame.scan_stamp,frame.scan_received),(frame.odom_stamp,frame.odom_received)]:
            ages = [frame.stamp-stamp,wall_now-received]
            if not np.isfinite(ages).all() or min(ages) < -1e-6 or max(ages) > self.limits.freshness_s:
                return stop('stale_sensor')
        ranges = np.asarray(frame.ranges, dtype=float)
        angles = np.asarray(frame.angles, dtype=float)
        if ranges.ndim != 1 or angles.shape != ranges.shape or not len(ranges) or not np.isfinite(angles).all():
            return stop('invalid_scan')
        if not np.isfinite([frame.range_min,frame.range_max]).all() or not 0 < frame.range_min < frame.range_max:
            return stop('invalid_scan_bounds')
        valid = np.isposinf(ranges) | (np.isfinite(ranges) & (ranges >= frame.range_min) & (ranges <= frame.range_max))
        wrapped = (angles+180)%360-180
        missing = np.zeros(len(ranges), bool) if frame.planned_missing is None else np.asarray(frame.planned_missing, bool)
        if missing.shape != ranges.shape or np.any(missing & (abs(wrapped)<=25)):
            return stop('invalid_planned_missing')
        valid &= ~missing
        # Require meaningful coverage in every 20-degree front sector, not merely one surviving ray.
        sectors = []
        for lo in range(-100,100,20):
            mask = (wrapped >= lo) & (wrapped < lo+20)
            observed = mask & ~missing
            if mask.sum() < 2 or np.ptp(wrapped[mask]) < 10 or (observed.any() and valid[observed].mean() < .8):
                return stop('invalid_scan_coverage')
            sectors.append(mask)
        if np.any((abs(wrapped)<=25)&~valid):
            return stop('invalid_scan_front')
        if np.hypot(self.goal[0]-frame.pose[0],self.goal[1]-frame.pose[1]) <= self.limits.goal_tolerance:
            self.reached = True
            return stop('goal_reached')
        # Non-frontal imputation is an inference estimate; frontal unknowns were rejected above.
        clean = ranges.copy()
        clean[np.isposinf(clean)] = frame.range_max
        if not valid.all():
            for idx in np.flatnonzero(~valid & ~missing):
                distance = abs((wrapped[valid]-wrapped[idx]+180)%360-180)
                clean[idx] = clean[valid][np.argmin(distance)]
        clean[missing] = np.nan
        if hasattr(self.model,"configure_limits"):self.model.configure_limits(self.limits)
        if hasattr(self.model,"observe"):
            self.model.observe(frame)
        self.model_called = True
        candidate, activity = self.model.command(clean, angles, frame.pose, self.goal)
        activity = dict(activity, model_called=True)
        if not np.isfinite([candidate.v,candidate.w]).all():
            return Decision(candidate,zero,'nonfinite_model',self.epoch,activity)
        v = float(np.clip(candidate.v,-self.limits.reverse_v,self.limits.max_v))
        w = float(np.clip(candidate.w,-self.limits.max_w,self.limits.max_w))
        reason = 'model' if (v,w)==(candidate.v,candidate.w) else 'command_limits'
        # Reverse requires independently covered rear scan. Front-only lidar cannot authorize backing.
        if v < 0:
            rear = abs(wrapped) >= 155
            if rear.sum()<2 or not valid[rear].all() or np.ptp(wrapped[rear])<10:
                return Decision(candidate,zero,'rear_unobserved',self.epoch,activity)
            clearance = float(clean[rear].min())
        else:
            clearance = float(clean[abs(wrapped)<=25].min())
        if clearance <= self.limits.stop_distance:
            return Decision(candidate,zero,'clearance_stop',self.epoch,activity)
        factor = min(1.,(clearance-self.limits.stop_distance)/(self.limits.slow_distance-self.limits.stop_distance))
        if factor < 1:
            v *= factor
            reason = 'clearance_slow'
        return Decision(candidate,Command(v,w),reason,self.epoch,activity)
