"""Explicit engineering target hold and yaw alignment, outside neural/CX maps."""
import math
from scoped_recovery import wrap, corridor_distance, choose_corridor

def stable_target(angles, ranges, heading, goal_bearing, target, side,
                  elapsed, last_switch, half_width=.19):
    clearance = corridor_distance(angles, ranges, wrap(target-heading), half_width)
    if clearance is None:
        return None, 'unknown', clearance
    if clearance >= .60:
        return (target, side), 'held_clear', clearance
    if elapsed-last_switch < .75:
        return (target, side), 'held_cooldown', clearance
    selection, _ = choose_corridor(angles, ranges, heading, goal_bearing, side, half_width)
    return selection, 'reselected_blocked' if selection is not None else 'blocked_no_route', clearance

def alignment_omega(heading, target):
    return max(-1., min(1., 2.*wrap(target-heading)))
