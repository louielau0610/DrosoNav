"""Reward-only configuration-space distances for synthetic wheeled exits."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


GRID = (16, 35, 51)


def footprint_free(x, y, angle, spec, extent):
    c, s = np.cos(angle), np.sin(angle)
    ex, ey = extent
    pad_x, pad_y = ex*abs(c)+ey*abs(s), ex*abs(s)+ey*abs(c)
    xmin, xmax, ymin, ymax = spec["limits"]
    free = (x > xmin+pad_x) & (x < xmax-pad_x) & (y > ymin+pad_y) & (y < ymax-pad_y)
    for box in spec["objects"]:
        dx, dy = x-box["center"][0], y-box["center"][1]
        hx, hy = box["half_size"]
        yaw = box["yaw"]
        a, b = abs(np.cos(angle-yaw)), abs(np.sin(angle-yaw))
        co, si = np.cos(yaw), np.sin(yaw)
        free &= ((abs(c*dx+s*dy) > ex+a*hx+b*hy) | (abs(c*dy-s*dx) > ey+b*hx+a*hy) |
                 (abs(co*dx+si*dy) > hx+a*ex+b*ey) | (abs(co*dy-si*dx) > hy+b*ex+a*ey))
    return free


def wheel_distance(spec, extent):
    """Distance for translation/reversal and in-place rotation at collision-free poses."""
    heads, ny, nx = GRID
    xmin, xmax, ymin, ymax = spec["limits"]
    xs, ys = np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny)
    x, y = np.meshgrid(xs, ys)
    dx, dy = xs[1]-xs[0], ys[1]-ys[0]
    step = 2*np.pi/heads
    angles = np.arange(heads)*step
    free = np.stack([footprint_free(x, y, t, spec, extent) for t in angles])
    ids = np.arange(free.size).reshape(free.shape)
    rows, cols, costs = [], [], []
    def edges(a, b, ok, length):
        rows.append(a[ok])
        cols.append(b[ok])
        costs.append(np.full(len(rows[-1]), length))
    rotation_cost = np.linalg.norm(extent)*step
    for k, t in enumerate(angles):
        next_k = (k+1) % heads
        edges(ids[k], ids[next_k], free[k] & free[next_k] & footprint_free(x,y,t+step/2,spec,extent),
              rotation_cost)
        direction = np.array([np.cos(t)/dx, np.sin(t)/dy])
        u, v = np.rint(direction/abs(direction).max()).astype(int)
        src = np.s_[max(0,-v):min(ny,ny-v), max(0,-u):min(nx,nx-u)]
        dst = np.s_[max(0,v):min(ny,ny+v), max(0,u):min(nx,nx+u)]
        middle = footprint_free(x[src]+u*dx/2, y[src]+v*dy/2, t, spec, extent)
        edges(ids[k][src], ids[k][dst], free[k][src] & free[k][dst] & middle, np.hypot(u*dx,v*dy))
    far = max(b["center"][0]+np.asarray(b["half_size"])@abs(np.array([np.cos(b["yaw"]),np.sin(b["yaw"])]))
              for b in spec["objects"])
    tail = x[None] - (extent[0]*abs(np.cos(angles))+extent[1]*abs(np.sin(angles)))[:,None,None]
    target = free & (tail > far)
    if spec.get("rejoin_task"):
        target &= (abs(y)[None] <= max(0.10, dy)) & (np.cos(angles)[:,None,None] >= 0.978)
    terminals = np.flatnonzero(target)
    if not len(terminals):
        return None
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows),np.concatenate(cols))),
                       shape=(free.size,free.size)).tocsr()
    dist = dijkstra(graph,directed=False,indices=terminals,min_only=True).reshape(free.shape)
    # Extend the potential smoothly to off-grid poses while preserving heading periodicity.
    tiled = np.tile(dist,(3,1,1))
    extra, nearest = distance_transform_edt(~np.isfinite(tiled), sampling=(rotation_cost,dy,dx), return_indices=True)
    return (tiled[tuple(nearest)]+extra)[heads:2*heads].astype(np.float32)
