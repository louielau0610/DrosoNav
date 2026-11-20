"""Planar footprint geometry for independent physical evaluation."""

import numpy as np

FOOTPRINT = np.array([0.47, 0.32])  # conservative planar half-lengths in metres


def rectangle(center, half_size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return (
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half_size @ np.array([[c, s], [-s, c]]) + center
    )


def footprint_boundary_clearance(pose, limits):
    """Signed gap from the conservative footprint to map bounds, separate from objects."""
    pose = np.asarray(pose)
    c, s = abs(np.cos(pose[..., 2])), abs(np.sin(pose[..., 2]))
    x_extent, y_extent = FOOTPRINT[0] * c + FOOTPRINT[1] * s, FOOTPRINT[0] * s + FOOTPRINT[1] * c
    lx, hx, ly, hy = limits
    return np.minimum.reduce(
        (
            pose[..., 0] - x_extent - lx,
            hx - pose[..., 0] - x_extent,
            pose[..., 1] - y_extent - ly,
            hy - pose[..., 1] - y_extent,
        )
    )


def polygon_clearance(a, b):
    """Exact distance between disjoint rectangles; negative SAT penetration."""
    overlaps = []
    for poly in (a, b):
        for edge in (poly[1] - poly[0], poly[2] - poly[1]):
            axis = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            u, v = a @ axis, b @ axis
            overlaps.append(min(u.max(), v.max()) - max(u.min(), v.min()))
    if min(overlaps) >= 0:
        return -float(min(overlaps))
    best = np.inf
    for points, poly in ((a, b), (b, a)):
        for i in range(4):
            start, d = poly[i], poly[(i + 1) % 4] - poly[i]
            t = np.clip((points - start) @ d / (d @ d), 0.0, 1.0)
            best = min(best, float(np.linalg.norm(points - start - t[:, None] * d, axis=1).min()))
    return best
