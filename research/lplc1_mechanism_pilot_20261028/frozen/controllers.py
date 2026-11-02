"""Six small preference modules. They receive only common public features."""
import math
import numpy as np
from numba import njit

CENTERS = (np.arange(12)+.5)*math.pi/24
GAINS = 1-.8*np.exp(-CENTERS**2/(2*(math.pi/6)**2))


@njit
def raw_response(mode, phi, q, beta, width, coefficients):
    if not q or mode == 0:
        return 0.
    if mode == 1:
        gain = .2 if abs(beta) < width else 1.
    elif mode == 2:
        value = np.dot(coefficients, phi)
        return 1/(1+math.exp(-min(700., max(-700., value))))
    elif mode == 4:
        gain = GAINS.mean()
    else:
        index = min(11, int(abs(beta)/(math.pi/24)))
        gain = GAINS[index] if mode == 3 else GAINS[11-index]
    return gain*phi[1]


@njit
def propose(mode, phi, q, beta, looming, z, threshold, width, coefficients):
    raw = raw_response(mode, phi, q, beta, width, coefficients)
    directional = min(1., max(0., (z-threshold)/(1-threshold))) if mode else 0.
    speed_preference = 1-max(looming, directional)
    next_z = math.exp(-.5)*z+(1-math.exp(-.5))*raw
    return speed_preference, next_z, raw
