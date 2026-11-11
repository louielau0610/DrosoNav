"""Wheel order and engineering body/wheel projection."""
import numpy as np

SIDE = np.array([-1., 1., -1., 1.])  # FR FL RR RL
RADIUS, HALF_TRACK = .09, .25
MAP = np.vstack([np.ones(4)*RADIUS/4, SIDE*RADIUS/(4*HALF_TRACK)])
