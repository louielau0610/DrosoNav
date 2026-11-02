"""Causal public preprocessing. No scene or simulator truth enters this module."""
import math
import numpy as np
from numba import njit
from environment import wrap

# State: previous beta/theta, beta/theta derivatives, consecutive visibility,
# first seen, last visible, last range, fitted vx/vy, radius estimate.
# Track: active, px-now, py-now, vx, vy, radius, sigma-p, sigma-v, range-age, fitted.
# Features: intercept, dB, cos beta, dB*cos beta, dB*cos 2beta, e, scaled CPA, scaled range-age.


@njit
def update(obs, robot, time, sigma_range, state, history, parameters):
    visible = obs[0] > 0
    if visible:
        if state[4] == 0:
            state[2:4] = 0.
        else:
            a = math.exp(-.05/parameters[3])
            state[2] = a*state[2]+(1-a)*wrap(obs[1]-state[0])/.05
            state[3] = a*state[3]+(1-a)*(obs[2]-state[1])/.05
        state[0], state[1] = obs[1], obs[2]
        state[4] += 1
        if state[5] < 0:
            state[5] = time
        state[6] = time
    else:
        state[4] = 0
        state[2:4] = 0.
    q = 1. if visible and state[4] >= 3 else 0.
    valid = visible and obs[4] > 0
    if valid:
        for j in range(10):
            history[j] = history[j+1]
        history[10, 0] = time
        history[10, 1] = robot[0]+obs[3]*math.cos(robot[2]+obs[1])
        history[10, 2] = robot[1]+obs[3]*math.sin(robot[2]+obs[1])
        state[7] = time
        measured_radius = obs[3]*math.sin(obs[2]/2)
        state[10] = measured_radius if state[10] < 0 else (
            math.exp(-.5)*state[10]+(1-math.exp(-.5))*measured_radius)
        state[11] = obs[3]
    track = np.zeros(10)
    range_age = max(0., time-state[7]) if state[7] >= 0 else 1.
    if state[7] >= 0 and (visible or time-state[6] <= .5):
        count, sumt, sumx, sumy = 0, 0., 0., 0.
        for j in range(11):
            if history[j, 0] >= 0 and history[j, 0] >= time-.500001:
                count += 1
                sumt += history[j, 0]
                sumx += history[j, 1]
                sumy += history[j, 2]
        sigma_p = math.sqrt(sigma_range**2+(state[11]*math.pi/360)**2)
        fitted = count >= 3
        vx, vy, sigma_v = state[8], state[9], state[12]
        if count > 0:
            mt, mx, my = sumt/count, sumx/count, sumy/count
            sxx, sxyx, sxyy = 0., 0., 0.
            for j in range(11):
                if history[j, 0] >= 0 and history[j, 0] >= time-.500001:
                    delta = history[j, 0]-mt
                    sxx += delta*delta
                    sxyx += delta*(history[j, 1]-mx)
                    sxyy += delta*(history[j, 2]-my)
            if fitted:
                vx, vy = sxyx/sxx, sxyy/sxx
                sigma_v = sigma_p/math.sqrt(sxx)
                state[8], state[9], state[12] = vx, vy, sigma_v
                px, py = mx+vx*(time-mt), my+vy*(time-mt)
            else:
                vx, vy = 0., 0.
                px, py = history[10, 1], history[10, 2]
        else:
            # Continue the last fitted velocity during a range gap.
            fitted = state[13] > 0
            px = state[14]+vx*.05
            py = state[15]+vy*.05
        state[13], state[14], state[15] = (1. if fitted else 0.), px, py
        track[:] = np.array([1., px, py, vx, vy, state[10], sigma_p,
                              sigma_v, range_age, 1. if fitted else 0.])
    beta = obs[1] if visible else 0.
    direction = 1. if beta > 0 else (-1. if beta < 0 else 0.)
    d_b = min(1., max(0., -direction*(state[2]+robot[4]))/.5) if q else 0.
    expansion = max(0., state[3])/max(obs[2], parameters[0]) if q else 0.
    looming = min(1., max(0., (expansion-parameters[1])/parameters[2]))
    cpa = 2.
    if track[0] > 0:
        rx, ry = track[1]-robot[0], track[2]-robot[1]
        vx = track[3]-robot[3]*math.cos(robot[2])
        vy = track[4]-robot[3]*math.sin(robot[2])
        vv = vx*vx+vy*vy
        tau = min(2., max(0., -(rx*vx+ry*vy)/vv)) if vv > 0 else 0.
        cpa = math.hypot(rx+vx*tau, ry+vy*tau)-.2-track[5]
    phi = np.array([1., d_b, math.cos(beta), d_b*math.cos(beta),
                    d_b*math.cos(2*beta), expansion,
                    min(2., max(0., cpa))/2, min(1., range_age/.5)])
    return phi, track, q, looming, beta
