"""Differentiable planar plant and causal detection surrogate for the common curriculum."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.signal import lfilter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from torch.nn import functional as F

from channel_competition.bio_navigation import encode_observation
from common.go2.geometry import FOOTPRINT


DT = 0.1
WORLD_SLOTS = 9
POLICY_SLOTS = 8
RESPONSE = Path(__file__).with_name("data") / "go2_body_response.json"
GAMMA = 0.99
REWARD = dict(geodesic=4.0, progress=4.0, time=0.14, clearance=8.0, smooth=0.02, success=24.0, failure=20.0)
REWARD_V2 = dict(
    geodesic=4.0, progress=4.0, time=0.10, clearance=24.0, clearance_margin=0.32,
    smooth=0.02, success=24.0, failure=40.0, velocity_lag_max=0.28,
)


class World(NamedTuple):
    start: torch.Tensor
    goal: torch.Tensor
    limits: torch.Tensor
    extent: torch.Tensor
    response: torch.Tensor
    actors: torch.Tensor
    delays: torch.Tensor
    deadline: torch.Tensor
    batch_ids: torch.Tensor
    track_keys: torch.Tensor
    region: torch.Tensor
    initial_velocity: torch.Tensor
    geodesic: torch.Tensor
    time_cost: torch.Tensor
    progress_gain: torch.Tensor
    timeout_penalty: torch.Tensor
    wheel_decay: torch.Tensor
    wheel_gain: torch.Tensor
    rejoin: torch.Tensor
    direction: torch.Tensor
    starts_uncleared: torch.Tensor
    wheel_distance: torch.Tensor
    complete_packet: torch.Tensor
    action_delay: torch.Tensor
    clearance_gain: torch.Tensor
    clearance_margin: torch.Tensor
    failure_penalty: torch.Tensor


class Plant(NamedTuple):
    pose: torch.Tensor
    prior_pose: torch.Tensor
    velocity: torch.Tensor
    command: torch.Tensor
    elapsed: torch.Tensor
    tracks: torch.Tensor
    age: torch.Tensor
    prior_command: torch.Tensor
    aligned_ticks: torch.Tensor


def geodesic_map(spec, extent, shape=(57, 97)):
    """Static reward-only grid, with metric eight-neighbour distances to the goal."""
    xmin, xmax, ymin, ymax = spec["limits"]
    ny, nx = shape
    ys, xs = np.linspace(ymin, ymax, ny), np.linspace(xmin, xmax, nx)
    x, y = np.meshgrid(xs, ys)
    # Lateral body radius permits differently oriented approaches around corners.
    radius = extent[1]
    free = (x > xmin + radius) & (x < xmax - radius) & (y > ymin + radius) & (y < ymax - radius)
    for box in spec["objects"]:
        if "motion" in box:
            continue
        dx, dy = x - box["center"][0], y - box["center"][1]
        c, sn = np.cos(box["yaw"]), np.sin(box["yaw"])
        hx, hy = box["half_size"]
        u = np.maximum(np.abs(c*dx + sn*dy) - hx, 0)
        v = np.maximum(np.abs(c*dy - sn*dx) - hy, 0)
        free &= u*u + v*v > radius*radius
    ids = np.arange(x.size).reshape(shape)
    rows, cols, costs = [], [], []
    for a, b in ((0, 1), (1, 0), (1, 1), (1, -1)):
        j, i = np.nonzero(free)
        valid = (j+a < ny) & (i+b >= 0) & (i+b < nx)
        j, i = j[valid], i[valid]
        valid = free[j+a, i+b] & free[j+a, i] & free[j, i+b]
        j, i = j[valid], i[valid]
        rows.append(ids[j, i])
        cols.append(ids[j+a, i+b])
        costs.append(np.full(len(i), np.hypot(a*(ys[1]-ys[0]), b*(xs[1]-xs[0]))))
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(x.size, x.size)).tocsr()
    gx, gy = spec["goal"][:2]
    terminal = np.flatnonzero(free & (x >= gx)) if spec.get("region_task") and not spec.get("rejoin_task") else []
    if len(terminal) == 0:
        terminal = [np.argmin(np.where(free, (x-gx)**2 + (y-gy)**2, np.inf))]
    distance = dijkstra(graph, directed=False, indices=terminal, min_only=True).reshape(shape)
    missing = ~np.isfinite(distance)
    extra, nearest = distance_transform_edt(missing, sampling=(ys[1]-ys[0], xs[1]-xs[0]), return_indices=True)
    return (distance[tuple(nearest)] + extra).astype(np.float32)


def remaining_distance(world, pose):
    corners = world.limits
    bottom = corners[:, ::2]
    span = corners[:, 1::2] - bottom
    ny, nx = world.geodesic.shape[-2:]
    u, v = ((pose[:, :2] - bottom) / span).clamp(0, 1).unbind(-1)
    x, y = u*(nx-1), v*(ny-1)
    ix, iy = x.long(), y.long()
    jx, jy = (ix+1).clamp_max(nx-1), (iy+1).clamp_max(ny-1)
    fx, fy = x - ix, y - iy
    d, k = world.geodesic, world.batch_ids
    planar = torch.lerp(torch.lerp(d[k, iy, ix], d[k, iy, jx], fx),
                        torch.lerp(d[k, jy, ix], d[k, jy, jx], fx), fy)
    if world.wheel_distance.numel() == 0:
        return planar
    d = world.wheel_distance
    _, bins, ny, nx = d.shape
    x, y = u*(nx-1), v*(ny-1)
    ix, iy = x.long(), y.long()
    jx, jy = (ix+1).clamp_max(nx-1), (iy+1).clamp_max(ny-1)
    fx, fy = x-ix, y-iy
    angle = (pose[:, 2] * (bins/(2*np.pi))).remainder(bins)
    i = angle.long().clamp_max(bins-1)
    def at(heading):
        return torch.lerp(torch.lerp(d[k,heading,iy,ix],d[k,heading,iy,jx],fx),
                          torch.lerp(d[k,heading,jy,ix],d[k,heading,jy,jx],fx),fy)
    distance = torch.lerp(at(i), at((i+1)%bins), angle-i)
    return torch.where(distance >= 0, distance, planar)


def pack_worlds(specs, rng, steps, device, *, randomized, potential_horizon_m=0.0, timeout_penalty=0.0,
                time_cost=REWARD["time"], progress_gain=REWARD["progress"], route_axis=False, heading_potential=False,
                action_delay_max=0, clearance_gain=REWARD["clearance"], clearance_margin=0.19,
                failure_penalty=REWARD["failure"], velocity_lag_max=0.0):
    matrix = np.asarray(json.loads(RESPONSE.read_text(encoding="utf-8"))["body_response"])
    n = len(specs)
    actors = np.zeros((n, steps + 1, WORLD_SLOTS, 11), dtype=np.float32)
    extent = np.broadcast_to(FOOTPRINT, (n, 2)) * rng.uniform(0.8, 1.2, (n, 2)) if randomized else np.tile(FOOTPRINT, (n, 1))
    for i, spec in enumerate(specs):
        if "body_extent" in spec:
            extent[i] = spec["body_extent"]
    response = matrix[None] * rng.uniform(0.95, 1.05, (n, *matrix.shape))
    limits = [s["limits"] for s in specs]
    time = np.arange(steps + 1) * DT
    for i, spec in enumerate(specs):
        if randomized and spec["pattern"] == "short_exit":
            # Stage 1 includes slower longitudinal response and a stiffer yaw response.
            # This domain randomization starts from the shared legged-body fit.
            response[i, 0, 0] += 0.09
            response[i, 0, 3] -= 0.09
            response[i, 1, 1] -= 0.07
            response[i, 1, 4] += 0.07
            response[i, 2] *= 0.25
        vel_alpha = 0.0
        if velocity_lag_max > 0.0 and not spec.get("region_task", False):
            tau_v = float(rng.uniform(0.06, velocity_lag_max)) if randomized else min(0.18, float(velocity_lag_max))
            vel_alpha = float(-np.expm1(-DT / max(tau_v, 1e-4)))
        for j, box in enumerate(spec["objects"]):
            obj = actors[i, :, j]
            obj[:, :2] = box["center"]
            if "motion" in box:
                motion = box["motion"]
                offset = np.asarray(motion["offsets"])
                t = time % motion["times"][-1] if motion["repeat"] else time
                obj[:, :2] += np.stack([np.interp(t, motion["times"], component) for component in offset.T], -1)
                # A backwards finite difference at acquisition, including actor stops.
                obj[1:, 2:4] = (obj[1:, :2] - obj[:-1, :2]) / DT
                if vel_alpha > 0.0:
                    # Two-stage causal low-pass emulating the MuJoCo constant-acceleration KF velocity lag.
                    b, a = [vel_alpha], [1.0, -(1.0 - vel_alpha)]
                    obj[:, 2:4] = lfilter(b, a, lfilter(b, a, obj[:, 2:4], axis=0), axis=0).astype(np.float32)
            obj[:, 4] = np.linalg.norm(box["half_size"])
            obj[:, 7] = 1.0
            obj[:, 8:10] = box["half_size"]
            obj[:, 10] = box["yaw"]
    body = torch.float32
    floats = ([s["start"] for s in specs], [s["goal"] for s in specs], limits, extent, response, actors)
    region = np.asarray([s.get("region_task", False) for s in specs])
    wheel_decay = np.full((n, 2), 0.5)
    wheel_gain = np.ones((n, 2))
    if region.any():
        # Nominal wheeled time constants and gains are randomized around the measured response.
        r = int(region.sum())
        response[region] = 0.0
        decay = np.exp(-DT / rng.uniform([0.15, 0.075], [0.26, 0.15], (r, 2)))
        response[region, 0, 0], response[region, 1, 1] = decay.T
        gain = (1.0 - decay) * rng.uniform([0.77, 0.90], [0.94, 1.16], (r, 2))
        response[region, 0, 3], response[region, 1, 4] = gain.T
        wheel_decay[region], wheel_gain[region] = np.sqrt(decay), gain/(1.0-decay)
        response[region, 2, 2] = 0.2
        # The matrix tensor is assembled below after this domain-specific fit.
    delays = rng.integers(1, 4, (n,))
    delays[region] = 0
    maps = np.stack([geodesic_map(case, size) for case, size in zip(specs, extent)])
    if potential_horizon_m > 0:
        # Bounded distance keeps the stationary discount term below the time cost.
        maps = maps / (1.0 + maps / potential_horizon_m)
    starts = np.asarray([s["start"] for s in specs])
    axis = np.tile([1.0, 0.0], (n, 1))
    if route_axis:
        # The wheeled region marker is fixed in field x; legged physics uses
        # the supplied start-to-goal direction, including for partial routes.
        delta = np.asarray([s["goal"][:2] for s in specs]) - starts[:, :2]
        axis[~region] = delta[~region] / np.maximum(1e-10, np.linalg.norm(delta[~region], axis=1, keepdims=True))
    angle = np.arctan2(axis[:, 1], axis[:, 0])
    yaw = actors[:, 0, :, 10] - angle[:, None]
    far = (actors[:, 0, :, :2]*axis[:, None]).sum(-1) + actors[:, 0, :, 8]*abs(np.cos(yaw)) + actors[:, 0, :, 9]*abs(np.sin(yaw))
    heading = starts[:, 2]-angle
    initial_tail = (starts[:, :2]*axis).sum(-1) - extent[:, 0]*abs(np.cos(heading)) - extent[:, 1]*abs(np.sin(heading))
    starts_uncleared = ((far >= initial_tail[:, None]) & (actors[:, 0, :, 7]>0)).any(-1)
    pose_maps = np.empty((n,0,0,0), np.float32)
    axis_gain = np.full(n, progress_gain, np.float32)
    if heading_potential:
        from channel_competition.pose_potential import GRID, wheel_distance
        pose_maps = np.full((n,*GRID), -1., np.float32)
        for i in np.flatnonzero(region):
            distance = wheel_distance(specs[i], extent[i])
            if distance is not None:
                pose_maps[i] = distance/(1 + distance/potential_horizon_m) if potential_horizon_m > 0 else distance
                axis_gain[i] = 0.6
    action_delay = np.zeros(n, dtype=np.int64)
    if action_delay_max > 0:
        action_delay = rng.integers(0, action_delay_max + 1, (n,)) if randomized else np.full(n, min(1, action_delay_max), dtype=np.int64)
        action_delay[region] = 0
    return World(
        *(torch.as_tensor(x, dtype=body, device=device) for x in floats),
        torch.as_tensor(delays, device=device),
        torch.full((n,), steps, device=device, dtype=torch.long),
        torch.arange(n, device=device),
        torch.arange(1, WORLD_SLOTS + 1, device=device, dtype=body).expand(n, -1),
        torch.as_tensor(region, device=device),
        torch.as_tensor([s.get("initial_velocity", [0.0, 0.0, 0.0]) for s in specs], dtype=body, device=device),
        torch.as_tensor(maps, device=device),
        torch.full((n,), time_cost, dtype=body, device=device),
        torch.as_tensor(axis_gain, dtype=body, device=device),
        torch.full((n,), timeout_penalty, dtype=body, device=device),
        torch.as_tensor(wheel_decay, dtype=body, device=device), torch.as_tensor(wheel_gain, dtype=body, device=device),
        torch.as_tensor([s.get("rejoin_task", False) for s in specs], device=device),
        torch.as_tensor(axis, dtype=body, device=device), torch.as_tensor(starts_uncleared, device=device),
        torch.as_tensor(pose_maps, device=device),
        torch.tensor([s.get("complete_packet", False) for s in specs], device=device),
        torch.as_tensor(action_delay, device=device, dtype=torch.long),
        torch.full((n,), clearance_gain, dtype=body, device=device),
        torch.full((n,), clearance_margin, dtype=body, device=device),
        torch.full((n,), failure_penalty, dtype=body, device=device),
    )


def initial_plant(world):
    n = len(world.start)
    z = world.start.new_zeros
    return Plant(world.start, world.start, world.initial_velocity, z((n, 2)), world.delays * 0,
                 z((n, WORLD_SLOTS, 11)), z((n, WORLD_SLOTS)), z((n, 2)), world.delays * 0)


def rotate(xy, angle):
    c, s = angle.cos(), angle.sin()
    x, y = xy.unbind(-1)
    return torch.stack((x * c - y * s, x * s + y * c), -1)


def visible(pose, boxes):
    """A center and two silhouette rays in the delayed acquisition frame."""
    yaw = boxes[..., 10]
    view = boxes[..., :2] - pose[:, None, :2]
    tangent = F.normalize(torch.stack((-view[..., 1], view[..., 0]), -1), dim=-1, eps=1e-5)
    support = (rotate(tangent, -yaw).abs() * boxes[..., 8:10]).sum(-1)
    offset = tangent * (0.82 * support[..., None])
    rays = torch.stack((view, view + offset, view - offset), 2)
    delta = rotate(-view, -yaw)[:, None, None]
    local_rays = rotate(rays[:, :, :, None], -yaw[:, None, None])
    parallel = local_rays.abs() < 1e-6
    denom = torch.where(parallel, torch.ones_like(local_rays), local_rays)
    half = boxes[:, None, None, :, 8:10]
    a, b = (-half - delta) / denom, (half - delta) / denom
    inside = delta.abs() <= half
    enter = torch.where(parallel, torch.where(inside, -torch.inf, torch.inf), a.minimum(b)).amax(-1)
    leave = torch.where(parallel, torch.where(inside, torch.inf, -torch.inf), a.maximum(b)).amin(-1)
    other = ~torch.eye(WORLD_SLOTS, dtype=torch.bool, device=boxes.device)[None, :, None]
    blocked = (leave > enter.clamp_min(0.002)) & (enter < 0.985) & other & (boxes[:, None, None, :, 7] > 0)
    return ((~blocked.any(-1)) & (rays.square().sum(-1) < 25.0)).any(-1) & (boxes[..., 7] > 0)


def wheel_contours(world, plant, boxes):
    """Synthetic near-face boxes and off-route scan viewpoints for wheel adaptation."""
    tier = world.batch_ids % 4
    fraction = torch.where(world.region & ~world.complete_packet, tier/3.0, 0.0)
    camera_y = torch.lerp(plant.prior_pose[:, 1], world.start[:, 1], 0.65*fraction)
    camera = torch.stack((plant.prior_pose[:, 0], camera_y, plant.prior_pose[:, 2]), -1)
    facing = F.normalize(rotate(camera[:, None, :2]-boxes[..., :2], -boxes[..., 10]), dim=-1, eps=1e-5)
    half = boxes[..., 8:10]
    lost = half * (0.85*fraction[:, None, None]*facing.square())
    center = boxes[..., :2] + rotate(lost*facing.sign(), boxes[..., 10])
    observed_half = half-lost
    radius = torch.where(fraction[:, None] > 0, observed_half.norm(dim=-1), boxes[..., 4])
    measured = torch.cat((center, boxes[..., 2:4], radius[..., None], boxes[..., 5:8],
                          observed_half, boxes[..., 10:11]), -1)
    return camera, measured


def sense(world, plant, noise, *, partial_wheel=False):
    # No post-acquisition actor state enters the delayed box packet.
    age_steps = (plant.elapsed - world.delays).clamp_min(0)
    delayed = world.actors[world.batch_ids, age_steps]
    if partial_wheel:
        camera, measured = wheel_contours(world, plant, delayed)
        received = visible(camera.detach(), delayed)
        delayed = measured
    else:
        received = visible(plant.prior_pose.detach(), delayed)
    received = received & (plant.elapsed >= world.delays)[:, None] & (noise[:, 0, :WORLD_SLOTS] > -1.70)
    jitter = noise[:, 1:10, :5]
    if partial_wheel:
        received = torch.where(world.complete_packet[:,None], delayed[..., 7] > 0, received)
        jitter = torch.where(world.complete_packet[:,None,None], 0.0, jitter)
    delayed = torch.cat((
        delayed[..., :2] + 0.022 * jitter[..., :2],
        delayed[..., 2:4] + torch.where(world.region, 0.018, 0.058)[:, None, None] * jitter[..., 2:4],
        delayed[..., 4:5], (DT * world.delays)[:, None, None].expand(-1, WORLD_SLOTS, -1),
        delayed[..., 6:10], delayed[..., 10:11] + 0.035 * jitter[..., 4:5],
    ), -1)
    tracks = torch.where(received[..., None], delayed, plant.tracks)
    age = torch.where(received, DT * world.delays[:, None], plant.age + DT)
    valid = tracks[..., 7] * (age < 1.2)
    tracks = torch.cat((tracks[..., :5], age[..., None], (0.035 + 0.05 * age)[..., None],
                        valid[..., None], tracks[..., 8:]), -1)
    odometry = noise[:, 10]
    pose_noise = torch.cat((torch.where(world.region, 0.007, 0.012)[:, None] * odometry[:, :2],
                            torch.where(world.region, 0.018, 0.055)[:, None] * odometry[:, 2:3]), -1)
    pose = 0.4 * plant.prior_pose + 0.6 * plant.pose + pose_noise
    twist = plant.velocity[:, :2] + torch.stack((0.04 * odometry[:, 3], 0.055 * odometry[:, 4]), -1)
    if partial_wheel:
        pose = torch.where(world.complete_packet[:,None], plant.pose, pose)
        twist = torch.where(world.complete_packet[:,None], plant.velocity[:, :2], twist)
    ranges = (tracks[..., :2] - pose[:, None, :2]).square().sum(-1) + 1e4 * (1.0 - valid)
    indices = ranges.argsort(-1)[:, :POLICY_SLOTS]
    selected = tracks.gather(1, indices[..., None].expand(-1, -1, 11))
    cos, sin = pose[:, 2].cos().abs(), pose[:, 2].sin().abs()
    ex, ey = world.extent.unbind(-1)
    along, side = cos * ex + sin * ey, sin * ex + cos * ey
    xmin, xmax, ymin, ymax = world.limits.unbind(-1)
    reference = torch.stack((
        world.goal[:, 0].clamp(xmin + along, xmax - along),
        pose[:, 1].clamp(ymin + side, ymax - side), world.goal[:, 2],
    ), -1)
    goal = torch.where(world.region[:, None], reference, world.goal)
    # Field route references use only received boxes and measured pose.
    measured_far = tracks[..., 0] + tracks[..., 8]*tracks[..., 10].cos().abs() + tracks[..., 9]*tracks[..., 10].sin().abs()
    observed = tracks[..., 8] > 0
    past = observed.any(-1) & (pose[:, 0]-along > torch.where(observed, measured_far, -10.).amax(-1))
    lookahead = 2*ex
    line = torch.stack(((pose[:, 0] + lookahead).clamp(xmin, xmax),
                        (-lookahead*pose[:, 2].sin()).clamp(ymin, ymax), world.goal[:, 2]), -1)
    goal = torch.where(world.rejoin[:, None], torch.where(past[:, None], line, world.goal), goal)
    ego, boxes = encode_observation(pose, twist, goal, world.limits, selected, plant.command,
                                    torch.where(world.region, 0.02, 0.075))
    keys = world.track_keys.gather(1, indices) * selected[..., 7]
    return ego, torch.cat((boxes, keys[..., None]), -1), tracks, age


def signed_gaps(pose, boxes, extent, limits):
    """SAT separation for the proxy, with independently evaluated map limits."""
    yaw = pose[:, 2]
    delta = boxes[..., :2] - pose[:, None, :2]
    angle = boxes[..., 10]
    relative = angle - yaw[:, None]
    c, s = relative.cos().abs(), relative.sin().abs()
    ex, ey = extent[:, None].unbind(-1)
    hx, hy = boxes[..., 8:10].unbind(-1)
    actor_support = torch.stack((c * hx + s * hy, s * hx + c * hy), -1)
    body_support = torch.stack((c * ex + s * ey, s * ex + c * ey), -1)
    a = rotate(delta, -yaw[:, None]).abs() - extent[:, None] - actor_support
    b = rotate(delta, -angle).abs() - boxes[..., 8:10] - body_support
    object_gap = torch.where(boxes[..., 7] > 0, torch.cat((a, b), -1).amax(-1), 10.0).amin(-1)
    c, s = yaw.cos().abs(), yaw.sin().abs()
    x, y = pose[:, :2].unbind(-1)
    xpad, ypad = c * ex[:, 0] + s * ey[:, 0], s * ex[:, 0] + c * ey[:, 0]
    xmin, xmax, ymin, ymax = limits.unbind(-1)
    boundary = torch.stack((x - xpad - xmin, xmax - x - xpad, y - ypad - ymin, ymax - y - ypad), -1)
    return object_gap, boundary.amin(-1)


def response_features(velocity, command):
    curve = torch.tanh(command[:, :1] / 0.1)
    return torch.cat((velocity, command, curve, command[:, :1] * command[:, 1:2],
                      torch.ones_like(curve), curve.square()), -1)


def advance(world, plant, command, tracks, age, *, swept_wheel=False):
    delayed1 = torch.where((world.action_delay == 1)[:, None], plant.command, command)
    executed = torch.where((world.action_delay >= 2)[:, None], plant.prior_command, delayed1)
    basis = response_features(plant.velocity, executed)
    velocity = (world.response @ basis[..., None]).squeeze(-1)
    body_velocity = torch.stack((velocity[:, 0], velocity[:, 2]), -1)
    xy = plant.pose[:, :2] + DT * rotate(body_velocity, plant.pose[:, 2])
    heading = plant.pose[:, 2] + DT * velocity[:, 1]
    # The wheeled actuator has 0.15/0.10 s fore/yaw delays. Integrate the two
    # half-tick inputs through the exponential response and midpoint body poses.
    d = world.wheel_decay
    integrated = 1.0/(1.0-d) + 1.0/d.log()
    first_command = torch.stack((plant.prior_command[:, 0], plant.command[:, 1]), -1)
    start_v = plant.velocity[:, :2]
    middle_v = d*start_v + (1.0-d)*world.wheel_gain*first_command
    final_v = d*middle_v + (1.0-d)*world.wheel_gain*plant.command
    first_v = torch.lerp(start_v, middle_v, integrated)
    second_v = torch.lerp(middle_v, final_v, integrated)
    wheel_heading = plant.pose[:, 2]
    wheel_xy = plant.pose[:, :2]
    for index, interval in enumerate((first_v, second_v)):
        angle = wheel_heading + 0.25*DT*interval[:, 1]
        wheel_xy = wheel_xy + 0.5*DT*interval[:, :1]*torch.stack((angle.cos(), angle.sin()), -1)
        wheel_heading = wheel_heading + 0.5*DT*interval[:, 1]
        if swept_wheel and index == 0:
            midpoint = torch.cat((wheel_xy, wheel_heading[:, None]), -1)
    velocity = torch.where(world.region[:, None], torch.cat((final_v, torch.zeros_like(final_v[:, :1])), -1), velocity)
    xy = torch.where(world.region[:, None], wheel_xy, xy)
    heading = torch.where(world.region, wheel_heading, heading)
    pose = torch.cat((xy, heading[:, None]), -1)
    elapsed = plant.elapsed + 1
    boxes = world.actors[world.batch_ids, elapsed]
    gap, boundary = signed_gaps(pose, boxes, world.extent, world.limits)
    if swept_wheel:
        end_pressure = (0.15-torch.minimum(gap, boundary)).clamp(0, 0.20)
        mid_gap, mid_boundary = signed_gaps(midpoint, boxes, world.extent, world.limits)
        gap = torch.where(world.region, torch.minimum(gap, mid_gap), gap)
        boundary = torch.where(world.region, torch.minimum(boundary, mid_boundary), boundary)
    contact = gap < 0.0
    outside = boundary < 0.0
    # Tail clears the farther of the initial and current obstacle regions.
    axis = world.direction
    dx, dy = axis.unbind(-1)
    c, s = boxes[..., 10].cos(), boxes[..., 10].sin()
    support = boxes[..., 8]*(c*dx[:, None]+s*dy[:, None]).abs() + boxes[..., 9]*(c*dy[:, None]-s*dx[:, None]).abs()
    current = (boxes[..., :2]*axis[:, None]).sum(-1)
    original = (world.actors[:, 0, :, :2]*axis[:, None]).sum(-1)
    far = torch.maximum(original, current) + support
    far = torch.where(boxes[..., 7] > 0, far, -10.0).amax(-1)
    def body_tail(position, angle):
        c, s = angle.cos(), angle.sin()
        return (position*axis).sum(-1) - world.extent[:, 0]*(c*dx+s*dy).abs() - world.extent[:, 1]*(c*dy-s*dx).abs()

    tail = body_tail(xy, heading)
    cleared = (tail > far) & world.starts_uncleared
    empty_goal = ~boxes[..., 7].bool().any(-1) & ((xy-world.goal[:, :2]).square().sum(-1) < 0.25**2)
    cleared = cleared | empty_goal
    aligned = cleared & (xy[:, 1].abs() <= 0.10) & (heading.cos() >= 0.9781476007)
    ticks = torch.where(aligned, plant.aligned_ticks + 1, 0)
    success = cleared & (~world.rejoin | (ticks >= 4)) & ~contact & ~outside
    timeout = (elapsed >= world.deadline) & ~(success | contact | outside)
    done = success | contact | outside | timeout
    prior_tail = body_tail(plant.pose[:, :2], plant.pose[:, 2])
    lateral_cost = (xy[:, 1] - world.goal[:, 1]).abs() - (plant.pose[:, 1] - world.goal[:, 1]).abs()
    delta = 0.55 * ((xy - plant.pose[:, :2])*axis).sum(-1) + 0.45 * (tail - prior_tail) - 0.20 * lateral_cost * (~world.region)
    risk = F.softplus((world.clearance_margin - torch.minimum(gap, boundary)) * 12.0).square() / 144.0
    next_distance = torch.where(success, 0.0, remaining_distance(world, pose))
    potential = remaining_distance(world, plant.pose) - GAMMA * next_distance
    reward = (
        REWARD["geodesic"] * potential + world.progress_gain * delta - world.time_cost - world.clearance_gain * risk
        - REWARD["smooth"] * (command - plant.command).square().sum(-1)
        + REWARD["success"] * success - world.failure_penalty * (contact | outside) - world.timeout_penalty * timeout
    )
    if swept_wheel:
        # At a tight restart the measured body can gain angular room by backing
        # up. This bounded clearance potential supplies credit for that motion.
        old_gap, old_edge = signed_gaps(plant.pose, world.actors[world.batch_ids, plant.elapsed],
                                        world.extent, world.limits)
        prior_pressure = (0.15-torch.minimum(old_gap, old_edge)).clamp(0, 0.20)
        reward = reward + world.region * 18.0 * (prior_pressure-GAMMA*torch.where(success, 0.0, end_pressure))
    plant = Plant(pose, plant.pose, velocity, command, elapsed, tracks, age, plant.command, ticks)
    return plant, reward, done, success, contact, outside, torch.minimum(gap, boundary)
