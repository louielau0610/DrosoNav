"""Continuous task, physical stopping bays, and evaluation-only world events."""
import numpy as np
from common.go2.navigation import DT, wrap

FOOTPRINT = np.array([.47, .32])  # declared conservative planar task envelope


def route(spec):
    reverse_scale = spec.get("reverse_time_scale", 1.)
    n = round((27+6*(reverse_scale-1))/DT)
    poses, twists, phases = np.zeros((n+1, 3)), np.zeros((n, 2)), []
    speed = spec.get("speed_scale", 1.)
    mirror = spec.get("mirror", 1)
    for i in range(n):
        clock = i*DT
        in_reverse = 12. <= clock < 12.+6*reverse_scale
        t = (12.+(clock-12.)/reverse_scale if in_reverse else
             clock-6*(reverse_scale-1) if clock >= 12.+6*reverse_scale else clock)
        if t < 1:
            phase, v, w = "stand", 0., 0.
        elif t < 3:
            phase, v, w = "accelerate", .4+.1*(t-1), 0.
        elif t < 5:
            phase, v, w = "left", .45, .45
        elif t < 7:
            phase, v, w = "right", .45, -.45
        elif t < 9:
            phase, v, w = "brake_approach", .45-.15*(t-7), 0.
        elif t < 12:
            phase, v, w = "stop1", 0., 0.
        elif t < 16:
            phase, v, w = "restart_reverse", -.20, 0.
        elif t < 18:
            phase, v, w = "reverse_turn", -.18, -.45
        elif t < 20:
            phase, v, w = "forward_turn", .40, -.35
        elif t < 24:
            phase, v, w = "final_approach", .40-.05*(t-20), 0.
        else:
            phase, v, w = "stop2", 0., 0.
        v *= speed
        w *= mirror
        if in_reverse:
            v /= reverse_scale
            w /= reverse_scale
        twists[i] = v, w
        phases.append(phase)
        yaw = poses[i, 2]
        delta = (v/w*np.array([np.sin(yaw+w*DT)-np.sin(yaw), np.cos(yaw)-np.cos(yaw+w*DT)])
                 if abs(w) > 1e-10 else DT*v*np.array([np.cos(yaw), np.sin(yaw)]))
        poses[i+1, :2] = poses[i, :2]+delta
        poses[i+1, 2] = wrap(yaw+w*DT)
    return poses, twists, phases


def task_geometry(spec):
    poses, _, _ = route(spec)
    walls = []
    for name, t in (("bay1", 9.), ("bay2", 24.+6*(spec.get("reverse_time_scale", 1.)-1))):
        goal = poses[round(t/DT)]
        f = np.array([np.cos(goal[2]), np.sin(goal[2])])
        left = np.array([-f[1], f[0]])
        clearance = spec.get("front_clearance", .22)
        half_width = spec.get("bay_half_width", .66)
        walls.append(dict(name=name+"_cap", center=(goal[:2]+(FOOTPRINT[0]+clearance+.06)*f).tolist(),
                          half_size=[.06, half_width+.12], yaw=float(goal[2])))
        for sign in (-1, 1):
            walls.append(dict(name=name+f"_side{sign:+d}",
                              center=(goal[:2]+.10*f+sign*(half_width+.06)*left).tolist(),
                              half_size=[.50, .06], yaw=float(goal[2])))
    limits = [float(poses[:, 0].min()-1.2), float(poses[:, 0].max()+1.2),
              float(poses[:, 1].min()-1.2), float(poses[:, 1].max()+1.2)]
    return walls, limits


def rectangle(center, half_size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*half_size @ np.array([[c, s], [-s, c]])+center


def polygon_clearance(a, b):
    """Exact distance between disjoint rectangles; negative SAT penetration."""
    overlaps = []
    for poly in (a, b):
        for edge in (poly[1]-poly[0], poly[2]-poly[1]):
            axis = np.array([-edge[1], edge[0]])/np.linalg.norm(edge)
            u, v = a@axis, b@axis
            overlaps.append(min(u.max(), v.max())-max(u.min(), v.min()))
    if min(overlaps) >= 0:
        return -float(min(overlaps))
    best = np.inf
    for points, poly in ((a, b), (b, a)):
        for i in range(4):
            start, d = poly[i], poly[(i+1)%4]-poly[i]
            t = np.clip((points-start)@d/(d@d), 0., 1.)
            best = min(best, float(np.linalg.norm(points-start-t[:, None]*d, axis=1).min()))
    return best


class Workspace:
    def __init__(self, spec):
        self.walls, self.limits = task_geometry(spec)
        self.polygons = [rectangle(w["center"], w["half_size"], w["yaw"]) for w in self.walls]

    def clearance(self, pose):
        robot = rectangle(pose[:2], FOOTPRINT, pose[2])
        lo_x, hi_x, lo_y, hi_y = self.limits
        boundary = min(robot[:, 0].min()-lo_x, hi_x-robot[:, 0].max(), robot[:, 1].min()-lo_y, hi_y-robot[:, 1].max())
        return min(boundary, *(polygon_clearance(robot, wall) for wall in self.polygons))


class WorldEvents:
    """Reference position triggers an event, PHYSICAL time controls its duration.

    Never supplied to a controller. Restoration continues during stop waits.
    """
    def __init__(self, spec):
        self.spec = spec
        self.started = {}

    def update(self, reference_time, physical_time):
        mu, efficiency = self.spec["mu"], 1.
        active = []
        for i, e in enumerate(self.spec.get("events", [])):
            if i not in self.started and reference_time >= e["onset"]-1e-9:
                self.started[i] = physical_time
            if i in self.started and physical_time < self.started[i]+e["duration"]-1e-9:
                active.append(i)
                if e["kind"] == "slip":
                    mu = min(mu, e["value"])
                else:
                    efficiency = min(efficiency, e["value"])
        return mu, efficiency, active


def screening_route(spec):
    duration = 17.6; n = round(duration/DT)
    poses = np.zeros((n+1, 3)); twists = np.zeros((n, 2)); phases = []
    for i in range(n):
        t = i*DT
        if t < .8: phase, v, w = 'stand', 0., 0.
        elif t < 4.: phase, v, w = 'forward', .45, 0.
        elif t < 6.: phase, v, w = 'left', .35, .55
        elif t < 7.2:
            scale = (7.2-t)/1.2; phase, v, w = 'brake_turn', .35*scale, .55*scale
        elif t < 9.2: phase, v, w = 'stop1', 0., 0.
        elif t < 11.2: phase, v, w = 'restart_right', .35, -.55
        elif t < 14.4: phase, v, w = 's_curve', .4, .4*np.sin(2*np.pi*(t-11.2)/3.2)
        elif t < 15.6: phase, v, w = 'final_brake', .4*(15.6-t)/1.2, 0.
        else: phase, v, w = 'stop2', 0., 0.
        v *= spec.get('speed_scale', 1.); w *= spec.get('mirror', 1.)
        twists[i] = v, w; phases.append(phase); yaw = poses[i, 2]
        delta = v/w*np.array([np.sin(yaw+w*DT)-np.sin(yaw), np.cos(yaw)-np.cos(yaw+w*DT)]) if abs(w)>1e-10 else DT*v*np.array([np.cos(yaw),np.sin(yaw)])
        poses[i+1, :2] = poses[i, :2]+delta; poses[i+1, 2] = wrap(yaw+w*DT)
    return poses, twists, phases

