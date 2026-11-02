"""Synthetic geometry, observations, common actuator, and evaluation-only truth."""
import math
import numpy as np
from numba import njit

KINDS = ("crossing", "head_on", "parallel")


def generate_scenes(count, seed):
    rng = np.random.default_rng(seed)
    scenes = []
    for kind in range(3):
        for j in range(count // 3):
            radius = rng.uniform(.15, .35)
            if kind == 0:
                xc, delta = rng.uniform(4, 8), rng.uniform(-2, 2)
                speed, phi = rng.uniform(.3, 1.6), rng.uniform(math.pi/4, 3*math.pi/4)
                side = rng.choice([-1, 1])
                vx, vy = speed*math.cos(phi), -side*speed*math.sin(phi)
                tc = xc-1+delta
                ox, oy = xc-vx*tc, -vy*tc
            elif kind == 1:
                ox, oy = rng.uniform(5, 9), rng.uniform(-.8, .8)
                vx, vy = -rng.uniform(.3, 1.2), 0.
            else:
                ox, oy = rng.uniform(2, 8), rng.choice([-1, 1])*rng.uniform(.4, 1.6)
                vx, vy = rng.uniform(.2, 1.6), 0.
            scenes.append({"base_id": len(scenes), "kind": KINDS[kind],
                           "obstacle": [ox, oy, vx, vy, radius],
                           "dropout_start": rng.uniform(1, 6),
                           "noise_seed": int(rng.integers(1, 2_000_000_000))})
    return scenes


def pack_scene(scene, mirror, condition):
    ox, oy, vx, vy, radius = scene["obstacle"]
    sign = 1 if mirror == 0 else -1
    return np.array([ox, sign*oy, vx, sign*vy, radius,
                     scene["dropout_start"], .03 if condition == "C" else .25,
                     0. if condition == "C" else .3, sign], dtype=float)


def noise_stream(scene):
    """Preallocate by time, never by controller visibility or RNG consumption."""
    return np.random.default_rng(scene["noise_seed"]).standard_normal((501, 3))


@njit
def wrap(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


@njit
def segment_distance(ax, ay, bx, by):
    dx, dy = bx-ax, by-ay
    norm = dx*dx+dy*dy
    fraction = min(1., max(0., -(ax*dx+ay*dy)/norm)) if norm > 0 else 0.
    return math.hypot(ax+fraction*dx, ay+fraction*dy)


@njit
def advance(robot, requested_v, requested_w):
    """Apply the same acceleration limits and integration in plant and planner."""
    v = max(0., min(1., min(robot[3]+.05, max(robot[3]-.075, requested_v))))
    w = max(-1.5, min(1.5, min(robot[4]+.15, max(robot[4]-.15, requested_w))))
    delta_heading = .025*(robot[4]+w)
    distance = .025*(robot[3]+v)
    direction = robot[2]+delta_heading/2
    return np.array([robot[0]+distance*math.cos(direction),
                     robot[1]+distance*math.sin(direction),
                     wrap(robot[2]+delta_heading), v, w])


@njit
def observe(robot, scene, noise, time):
    """Return measured fields only: visible, beta, theta, range, valid."""
    dx = scene[0]+scene[2]*time-robot[0]
    dy = scene[1]+scene[3]*time-robot[1]
    distance = math.hypot(dx, dy)
    beta = wrap(math.atan2(dy, dx)-robot[2])
    visible = distance <= 6 and abs(beta) <= math.pi/2
    obs = np.zeros(5)
    if visible:
        obs[0] = 1.
        obs[1] = wrap(beta+scene[8]*noise[0]*math.pi/360)
        obs[2] = min(math.pi, max(.001, 2*math.asin(min(1., scene[4]/distance))
                                 +noise[1]*math.pi/360))
        obs[3] = max(.05, distance+noise[2]*scene[6])
        obs[4] = 0. if scene[5] <= time < scene[5]+scene[7] else 1.
    return obs


@njit
def actual_clearance(before, after, scene, time):
    ax = before[0]-scene[0]-scene[2]*time
    ay = before[1]-scene[1]-scene[3]*time
    bx = after[0]-scene[0]-scene[2]*(time+.05)
    by = after[1]-scene[1]-scene[3]*(time+.05)
    return segment_distance(ax, ay, bx, by)-.2-scene[4]


@njit
def nominal_labels(scene):
    """Truth labels for evaluation only, never passed to a controller."""
    stop = 9.7
    ax, ay = 1-scene[0], -scene[1]
    bx, by = 10.7-scene[0]-scene[2]*stop, -scene[1]-scene[3]*stop
    clearance = segment_distance(ax, ay, bx, by)-.2-scene[4]
    first_time, expansion_sum, expansion_n = -1., 0., 0
    for k in range(194):
        t = k*.05
        dx, dy = scene[0]+scene[2]*t-(1+t), scene[1]+scene[3]*t
        distance = math.hypot(dx, dy)
        beta = math.atan2(dy, dx)
        if distance <= 6 and abs(beta) <= math.pi/2:
            if first_time < 0:
                first_time = t
            if t-first_time < .3 and distance > scene[4]:
                radial = (dx*(scene[2]-1)+dy*scene[3])/distance
                expansion = -2*scene[4]*radial/(distance*math.sqrt(distance*distance-scene[4]**2))
                expansion_sum += max(0., expansion)
                expansion_n += 1
    weak = expansion_n > 0 and expansion_sum/expansion_n < .1
    return clearance > .5, clearance <= 0, weak, clearance


@njit
def future_label(robot, scene, time):
    """Offline replay target: continue toward the goal for at most two seconds."""
    horizon = min(2., max(0., 10.7-robot[0]))
    ax = robot[0]-scene[0]-scene[2]*time
    ay = robot[1]-scene[1]-scene[3]*time
    bx, by = ax+(1-scene[2])*horizon, ay-scene[3]*horizon
    return 1. if segment_distance(ax, ay, bx, by) <= .2+scene[4] else 0.
