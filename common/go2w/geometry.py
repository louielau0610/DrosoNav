"""Planar footprint geometry for independent physical evaluation."""
import numpy as np

FOOTPRINT = np.array([.47, .32])  # conservative planar half-lengths in metres


def rectangle(center, half_size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*half_size @ np.array([[c, s], [-s, c]])+center


def polygon_clearance(a, b):
    """Exact distance between disjoint rectangles; negative SAT penetration."""
    overlaps = []
    for poly in (a, b):
        for edge in (poly[1]-poly[0], poly[2]-poly[1]):
            axis = np.array([-edge[1], edge[0]])/np.linalg.norm(edge)
            u, v = a@axis, b@axis
            overlaps.append(min(u.max(), v.max())-max(u.min(), v.min()))
    if min(overlaps) >= 0:
        return -float(min(overlaps))
    best = np.inf
    for points, poly in ((a, b), (b, a)):
        for i in range(4):
            start, d = poly[i], poly[(i+1)%4]-poly[i]
            t = np.clip((points-start)@d/(d@d), 0., 1.)
            best = min(best, float(np.linalg.norm(points-start-t[:, None]*d, axis=1).min()))
    return best
