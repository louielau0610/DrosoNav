"""Shared box-constrained fore/aft allocation; geometry is an engineering prior."""
import numpy as np
from common.allocation import box_quadratic


def shift_geometry(activity, cosine, scale, limit):
    projection = scale*np.stack([-.03*(1+cosine), .04*cosine], axis=1)
    low = np.maximum(-limit, -activity)
    high = np.minimum(limit, 1-activity)
    minimum = np.sum(np.where(projection >= 0, projection*low, projection*high), axis=1)
    maximum = np.sum(np.where(projection >= 0, projection*high, projection*low), axis=1)
    return projection, low, high, minimum, maximum


def realize_shift(activity, shift, geometry):
    """Exact reachable shift with minimum S/P increment norm, within the same box."""
    projection, low, high, minimum, maximum = geometry
    target = np.clip(shift, minimum, maximum)
    delta = projection*target[:, None]/np.sum(projection**2, axis=1)[:, None]
    for leg in range(4):
        if np.all(delta[leg] >= low[leg]-1e-12) and np.all(delta[leg] <= high[leg]+1e-12):
            continue
        choices = []
        for axis in range(2):
            other = 1-axis
            if abs(projection[leg, other]) < 1e-14:
                continue
            for bound in (low[leg, axis], high[leg, axis]):
                candidate = np.zeros(2); candidate[axis] = bound
                candidate[other] = (target[leg]-projection[leg, axis]*bound)/projection[leg, other]
                if low[leg, other]-1e-10 <= candidate[other] <= high[leg, other]+1e-10:
                    choices.append(candidate)
        delta[leg] = min(choices, key=lambda candidate: candidate@candidate)
    return np.clip(activity+delta, 0., 1.)


def allocate_shift(requested, body_shift, contact, stiffness, lateral, intent, geometry, gain):
    """Balance leg targets against estimated support reaction and yaw proxies.

    Contact comes from delayed encoders/IMU. Joint PD geometry approximates
    relative fore/aft stiffness; this is not a measured force or a full WBC.
    Swing legs remain local. Intent raises target retention continuously.
    """
    support = contact*stiffness/np.mean(stiffness)
    matrix = np.stack([support, -lateral/.15*support])/max(support.sum(), 1.)
    target = matrix@body_shift
    weights = 1+4*np.clip(intent, 0., 1.)
    hessian = np.diag(weights)+gain*matrix.T@matrix
    linear = weights*requested+gain*matrix.T@target
    shift = box_quadratic(hessian, linear, geometry[3], geometry[4])
    return shift, matrix@(shift-body_shift)
