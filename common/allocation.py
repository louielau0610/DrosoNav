"""Small positive-definite quadratic allocation with actuator box bounds."""
import numpy as np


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
    raise RuntimeError('Box allocation did not converge')
