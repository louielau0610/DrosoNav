"""Opt-in bounded engineering readout of actual PFL3 activity (not DNa02 spikes)."""
import math
import numpy as np


def validate_gain(gain, model, recurrence):
    gain = float(gain)
    if not math.isfinite(gain) or not 0 <= gain <= .15:
        raise ValueError('plastic_readout_gain must be finite and in [0, 0.15]')
    if gain and (model != 'lif' or recurrence != 'full'):
        raise ValueError('Plastic activity readout requires formal lif/full')
    return gain


def activity_readout(rates, cx, gain):
    """Fixed projection fractions, side means, bounded difference; invalid => zero.

    A unit activity floor prevents amplifying weak activity. No learned weights
    are read directly: changes must propagate through actual neural activity.
    Gain is in normalized steering units, before existing filtering/guards.
    """
    result = dict(enabled=bool(gain), valid=True, left=0., right=0., signal=0., residual=0.)
    if gain == 0:
        return result
    a = np.asarray(rates)[cx.pfl3]
    left = np.asarray(cx.to_left) * cx.has_dn
    right = np.asarray(cx.to_right) * cx.has_dn
    if (not np.isfinite(a).all() or np.any(a < 0)
            or not np.isfinite(left).all() or not np.isfinite(right).all()
            or left.sum() <= 0 or right.sum() <= 0):
        result['valid'] = False
        return result
    l = float(a @ left / left.sum())
    r = float(a @ right / right.sum())
    signal = float(np.clip((l-r)/(l+r+1.), -1., 1.))
    result.update(left=l, right=r, signal=signal, residual=float(gain*signal))
    return result
