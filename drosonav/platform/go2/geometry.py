"""Planar footprint geometry for independent physical evaluation."""

import numpy as np

FOOTPRINT = np.array([0.47, 0.32])  # conservative planar half-lengths in metres


def rectangle(center, half_size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return (
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half_size @ np.array([[c, s], [-s, c]]) + center
    )


def footprint_boundary_clearance(pose, limits, extent=FOOTPRINT):
    """Signed gap from the conservative footprint to map bounds, separate from objects."""
    pose = np.asarray(pose)
    c, s = abs(np.cos(pose[..., 2])), abs(np.sin(pose[..., 2]))
    x_extent, y_extent = extent[0] * c + extent[1] * s, extent[0] * s + extent[1] * c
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


def rectangle_clearances(pose, half, centers, sizes, yaws):
    """Signed rectangle clearances, batched over the environment boxes."""
    delta = centers - pose[:2]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    co, so = np.cos(yaws), np.sin(yaws)
    orientation = yaws - pose[2]
    cosine, sine = np.cos(orientation), np.sin(orientation)
    ca, sa = abs(cosine), abs(sine)
    in_body = np.column_stack((delta[:, 0] * c + delta[:, 1] * s, -delta[:, 0] * s + delta[:, 1] * c))
    in_box = np.column_stack((delta[:, 0] * co + delta[:, 1] * so, -delta[:, 0] * so + delta[:, 1] * co))
    box_span = np.column_stack((sizes[:, 0] * ca + sizes[:, 1] * sa, sizes[:, 0] * sa + sizes[:, 1] * ca))
    body_span = np.column_stack((half[0] * ca + half[1] * sa, half[0] * sa + half[1] * ca))
    overlap_a = np.minimum(half, in_body + box_span) - np.maximum(-half, in_body - box_span)
    overlap_b = np.minimum(sizes, in_box + body_span) - np.maximum(-sizes, in_box - body_span)
    penetration = np.minimum(overlap_a.min(-1), overlap_b.min(-1))
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    local = sizes[:, None, :] * corners
    box_vertices = np.stack((
        cosine[:, None] * local[..., 0] - sine[:, None] * local[..., 1],
        sine[:, None] * local[..., 0] + cosine[:, None] * local[..., 1],
    ), -1) + in_body[:, None]
    bx, by = (half * corners).T
    body_vertices = np.stack((
        cosine[:, None] * bx + sine[:, None] * by,
        -sine[:, None] * bx + cosine[:, None] * by,
    ), -1) - in_box[:, None]
    gap_a = np.linalg.norm(np.maximum(abs(box_vertices) - half, 0.0), axis=-1).min(-1)
    gap_b = np.linalg.norm(np.maximum(abs(body_vertices) - sizes[:, None], 0.0), axis=-1).min(-1)
    return np.where(penetration >= 0.0, -penetration, np.minimum(gap_a, gap_b))
