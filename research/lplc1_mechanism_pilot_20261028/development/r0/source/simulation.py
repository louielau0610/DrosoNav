"""Closed-loop driver; truth stays on the environment/evaluation side."""
import math
import time
import numpy as np
from numba import njit, objmode
from environment import observe, advance, actual_clearance, nominal_labels, future_label
from observations import update
from controllers import propose
from planner import select

METRICS = [
    "collision", "false_slow", "restricted_time", "timeout", "success",
    "minimum_clearance", "steps", "visible_steps", "expansion_active_steps",
    "expansion_saturated_steps", "no_feasible_steps", "no_feasible_without_inflation",
    "nominal_safe", "nominal_danger", "weak_expansion", "nominal_clearance",
    "first_alarm_time", "completed_time",
]


@njit(nogil=True)
def episode(scene, noise, mode, threshold, coefficients, width, weights, parameters,
            replay=False, measure=False, diagnose=False):
    robot = np.array([1., 0., 0., 1., 0.])
    state = np.zeros(16)
    state[5:8] = -1.
    state[10] = -1.
    history = np.zeros((11, 3))
    history[:, 0] = -1.
    features = np.zeros((500, 8)) if replay else np.zeros((0, 8))
    # q, label, beta, theta, e, looming, time, visible, z
    details = np.zeros((500, 9)) if replay else np.zeros((0, 9))
    timing = np.zeros((25, 4))
    n_timing, frames = 0, 0
    metrics = np.zeros(18)
    benign, danger, weak, nominal_clearance = nominal_labels(scene)
    metrics[12:16] = np.array([1. if benign else 0., 1. if danger else 0.,
                              1. if weak else 0., nominal_clearance])
    metrics[5], metrics[16] = math.inf, -1.
    z, slow_run = 0., 0
    t0, t1, t2, t3 = 0., 0., 0., 0.
    for step in range(500):
        now = step*.05
        obs = observe(robot, scene, noise[step], now)
        timed = measure and step % 20 == 0
        if timed:
            with objmode(t0="float64"):
                t0 = time.perf_counter()
        phi, track, q, looming, beta = update(
            obs, robot, now, scene[6], state, history, parameters)
        if timed:
            with objmode(t1="float64"):
                t1 = time.perf_counter()
        preference, next_z, raw = propose(mode, phi, q, beta, looming, z,
                                          threshold, width, coefficients)
        if timed:
            with objmode(t2="float64"):
                t2 = time.perf_counter()
        if replay:
            v, w, feasible = 1., 0., 99
            features[step] = phi
            details[step] = np.array([q, future_label(robot, scene, now), beta,
                                     obs[2], phi[5], looming, now, obs[0], z])
        else:
            v, w, feasible = select(robot, track, preference, weights, parameters)
        if timed:
            with objmode(t3="float64"):
                t3 = time.perf_counter()
            timing[n_timing] = np.array([t1-t0, t2-t1, t3-t2, t3-t0])
            n_timing += 1
        if not replay and feasible == 0:
            metrics[10] += 1
            if diagnose and track[0] > 0:
                uninflated = track.copy()
                uninflated[6:9] = 0.
                uninflated[9] = 1.
                _, _, count_uninflated = select(robot, uninflated, preference, weights, parameters)
                metrics[11] += 1. if count_uninflated > 0 else 0.
        metrics[7] += obs[0]
        metrics[8] += 1. if looming > 0 else 0.
        metrics[9] += 1. if looming >= 1 else 0.
        if preference < .7 and metrics[16] < 0:
            metrics[16] = now
        after = advance(robot, v, w)
        clearance = actual_clearance(robot, after, scene, now)
        metrics[5] = min(metrics[5], clearance)
        if benign and math.hypot(robot[0]-11, robot[1]) > 1 and after[3] < .7-1e-9:
            slow_run += 1
            if slow_run >= 6:
                metrics[1] = 1.
        else:
            slow_run = 0
        robot, z = after, next_z
        frames = step+1
        if clearance <= 0:
            metrics[0] = 1.
            break
        if math.hypot(robot[0]-11, robot[1]) <= .3:
            metrics[4] = 1.
            break
    metrics[6] = frames
    metrics[3] = 1. if metrics[0] == 0 and metrics[4] == 0 else 0.
    metrics[17] = frames*.05
    metrics[2] = metrics[17] if metrics[4] else 25.
    return metrics, timing[:n_timing], features[:frames], details[:frames]
