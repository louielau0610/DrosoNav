"""Opt-in goal-relative engineering readout; neural activity supplies amplitude.

This uses the analytic desired/physical heading error explicitly. It is not
an assertion that the connectome computed that error or that DNa02 spikes did.
"""
import math
import numpy as np
from plastic_readout import activity_readout

def goal_error_readout(rates,cx,gain,heading,desired):
    result=activity_readout(rates,cx,gain)
    if not np.isfinite([heading,desired]).all():
        result.update(valid=False,signal=0.,residual=0.);return result
    error=math.atan2(math.sin(desired-heading),math.cos(desired-heading))
    amplitude=(result['left']+result['right'])/(result['left']+result['right']+1.)
    signal=amplitude*math.sin(error) if result['valid'] else 0.
    result.update(signal=signal,residual=float(gain*signal),goal_error=error,neural_amplitude=amplitude)
    return result

def current_goal_readout(net,cx,gain,heading,desired):
    """Actual low-pass recurrent current in intrinsic rheobase units, not rates."""
    activity=np.maximum(net.I_readout,0.)/net.rheo
    result=goal_error_readout(activity,cx,gain,heading,desired)
    result['activity_source']='lowpass_recurrent_current/rheobase'
    return result
