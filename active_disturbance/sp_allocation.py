"""Shared box-constrained fore/aft allocation; geometry is an engineering prior."""
import numpy as np


def shift_geometry(activity, cosine, scale, limit):
    projection = scale*np.stack([-.03*(1+cosine), .04*cosine], axis=1)
    low = np.maximum(-limit, -activity)
    high = np.minimum(limit, 1-activity)
    minimum = np.sum(np.where(projection >= 0, projection*low, projection*high), axis=1)
    maximum = np.sum(np.where(projection >= 0, projection*high, projection*low), axis=1)
    return projection, low, high, minimum, maximum


def box_quadratic(hessian, linear, low, high):
    """Minimize .5*x'Hx-linear'x for a positive-definite H and box bounds."""
    x = np.clip(np.linalg.solve(hessian, linear), low, high)
    working = np.where(x <= low, -1, np.where(x >= high, 1, 0))
    for _ in range(32):
        free = working == 0
        if free.any():
            target = x.copy()
            target[free] = np.linalg.solve(hessian[np.ix_(free, free)],
                linear[free]-hessian[np.ix_(free, ~free)]@x[~free])
            direction = target-x
            ratios = np.full(len(x), np.inf)
            positive, negative = direction > 1e-14, direction < -1e-14
            ratios[positive] = (high[positive]-x[positive])/direction[positive]
            ratios[negative] = (low[negative]-x[negative])/direction[negative]
            hit = int(np.argmin(ratios))
            if ratios[hit] < 1:
                x += max(0., ratios[hit])*direction
                working[hit] = 1 if direction[hit] > 0 else -1
                x[hit] = high[hit] if working[hit] == 1 else low[hit]
                continue
            x = target
        gradient = hessian@x-linear
        violation = np.where(working == -1, -gradient, np.where(working == 1, gradient, 0.))
        if violation.max() <= 1e-10:
            return np.clip(x, low, high)
        working[int(np.argmax(violation))] = 0
    raise RuntimeError('Fore/aft allocation did not converge')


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
