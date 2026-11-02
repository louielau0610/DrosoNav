"""Explicit reward ablations; no commands used as measured movement."""
import math
import numpy as np
MODES=('legacy','progress','turn','combined')

def arrival_reference_speed(distance,v_max):
    """Existing arrival schedule only; not a model of obstacle-limited speed."""
    return float(v_max*(max(.35,distance/.9) if distance<.9 else 1.))

def components(previous_distance,distance,dt,v_max,w_max,previous_turn,heading):
    reference=arrival_reference_speed(previous_distance,v_max)
    progress=float(np.clip((previous_distance-distance)/dt/reference,-1,1))
    turn=0.
    if previous_turn is not None and heading is not None:
        old_heading,old_target=previous_turn
        wrap=lambda x:math.atan2(math.sin(x),math.cos(x))
        turn=float(np.clip((abs(wrap(old_target-old_heading))-abs(wrap(old_target-heading)))/(dt*w_max),-1,1))
    return dict(progress=progress,turn=turn,reference_speed=reference)
