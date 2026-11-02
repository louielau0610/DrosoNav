"""One DWA-CV implementation shared by B0/B1/B2/M/A0/A1."""
import math
import numpy as np
from numba import njit
from environment import advance, segment_distance, wrap


@njit
def predicted_radius(track, tau, margin):
    uncertainty = (2*math.sqrt(track[6]**2+(tau*track[7])**2)
                   if track[9] > 0 else 2*track[6]+1.6*tau)
    return .2+track[5]+margin+uncertainty+1.6*track[8]


@njit
def candidate_select(robot, track, preference, weights, parameters, nv=9):
    table = np.full((nv*11, 10), np.nan)
    v0, v1 = max(0., robot[3]-.075), min(1., robot[3]+.05)
    w0, w1 = max(-1.5, robot[4]-.15), min(1.5, robot[4]+.15)
    best_cost, best_v, best_w = math.inf, max(0., robot[3]-.075), 0.
    best_tie, feasible = math.inf, 0
    horizon_steps = int(round(parameters[5]/.05))
    for iv in range(nv):
        v = v0+(v1-v0)*iv/(nv-1)
        for iw in range(11):
            w = w0+(w1-w0)*iw/10
            idx = iv*11+iw
            table[idx, :3] = np.array([v, w, 0.])
            future = robot.copy()
            minimum, valid = math.inf, True
            goal_minimum = math.hypot(robot[0]-11, robot[1])
            endpoint = robot.copy()
            # Include a complete acceleration-limited braking rollout after horizon.
            stop_steps = int(math.ceil(v/1.5/.05))+1
            for k in range(horizon_steps+stop_steps):
                tau = k*.05
                before = future
                if k < horizon_steps:
                    future = advance(before, v, w)
                else:
                    future = advance(before, 0., 0.)
                if k == horizon_steps-1:
                    endpoint = future.copy()
                if k < horizon_steps:
                    goal_minimum = min(goal_minimum, segment_distance(
                        before[0]-11, before[1], future[0]-11, future[1]))
                if track[0] > 0:
                    ax = before[0]-track[1]-track[3]*tau
                    ay = before[1]-track[2]-track[4]*tau
                    bx = future[0]-track[1]-track[3]*(tau+.05)
                    by = future[1]-track[2]-track[4]*(tau+.05)
                    dist = segment_distance(ax, ay, bx, by)
                    clearance = dist-predicted_radius(track, tau+.05, parameters[4])
                    minimum = min(minimum, clearance)
                    if clearance <= 0:
                        valid = False
                        break
            if not valid:
                continue
            feasible += 1
            goal = goal_minimum/10
            heading = (0. if goal_minimum <= .3 else
                       abs(wrap(math.atan2(-endpoint[1], 11-endpoint[0])-endpoint[2]))/math.pi)
            clearance_cost = 0. if math.isinf(minimum) else .05/(max(0., minimum)+.05)
            cost = (weights[0]*goal+weights[1]*heading+weights[2]*clearance_cost
                    +weights[3]*(v-1)**2+weights[4]*max(0., v-preference)**2
                    +weights[5]*((w-robot[4])/1.5)**2)
            soft = weights[4]*max(0., v-preference)**2
            table[idx] = np.array([v, w, 1., cost, cost-soft, soft, minimum, goal, heading, clearance_cost])
            tie = abs(w)+1e-6*(1-v)
            if cost < best_cost-1e-12 or (abs(cost-best_cost) <= 1e-12 and tie < best_tie):
                best_cost, best_v, best_w, best_tie = cost, v, w, tie
    # Max braking uses the common actuator, including angular deceleration.
    return best_v, best_w, feasible, table
