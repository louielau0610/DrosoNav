"""Differentiable planar plant and causal detection surrogate for the common curriculum."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import encode_observation
from common.go2.geometry import FOOTPRINT


DT = 0.1
WORLD_SLOTS = 9
POLICY_SLOTS = 8
RESPONSE = Path(__file__).with_name("models") / "response.json"
REWARD = dict(progress=4.0, time=0.025, clearance=24.0, smooth=0.065, success=5.0, failure=7.0)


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


class Plant(NamedTuple):
    pose: torch.Tensor
    prior_pose: torch.Tensor
    velocity: torch.Tensor
    command: torch.Tensor
    elapsed: torch.Tensor
    tracks: torch.Tensor
    age: torch.Tensor
    prior_command: torch.Tensor


def pack_worlds(specs, rng, steps, device, *, randomized):
    matrix = np.asarray(json.loads(RESPONSE.read_text(encoding="utf-8"))["body_response"])
    n = len(specs)
    actors = np.zeros((n, steps + 1, WORLD_SLOTS, 11), dtype=np.float32)
    extent = np.broadcast_to(FOOTPRINT, (n, 2)) * rng.uniform(0.8, 1.2, (n, 2)) if randomized else np.tile(FOOTPRINT, (n, 1))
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
            obj[:, 4] = np.linalg.norm(box["half_size"])
            obj[:, 7] = 1.0
            obj[:, 8:10] = box["half_size"]
            obj[:, 10] = box["yaw"]
    body = torch.float32
    floats = ([s["start"] for s in specs], [s["goal"] for s in specs], limits, extent, response, actors)
    region = np.asarray([s.get("region_task", False) for s in specs])
    if region.any():
        # Nominal wheeled time constants and gains are randomized around the measured response.
        r = int(region.sum())
        response[region] = 0.0
        decay = np.exp(-DT / rng.uniform([0.15, 0.075], [0.26, 0.15], (r, 2)))
        response[region, 0, 0], response[region, 1, 1] = decay.T
        gain = (1.0 - decay) * rng.uniform([0.77, 0.90], [0.94, 1.16], (r, 2))
        response[region, 0, 3], response[region, 1, 4] = gain.T
        response[region, 2, 2] = 0.2
        # The matrix tensor is assembled below after this domain-specific fit.
    delays = rng.integers(1, 4, (n,))
    delays[region] = 0
    return World(
        *(torch.as_tensor(x, dtype=body, device=device) for x in floats),
        torch.as_tensor(delays, device=device),
        torch.full((n,), steps, device=device, dtype=torch.long),
        torch.arange(n, device=device),
        torch.arange(1, WORLD_SLOTS + 1, device=device, dtype=body).expand(n, -1),
        torch.as_tensor(region, device=device),
        torch.as_tensor([s.get("initial_velocity", [0.0, 0.0, 0.0]) for s in specs], dtype=body, device=device),
    )


def initial_plant(world):
    n = len(world.start)
    z = world.start.new_zeros
    return Plant(world.start, world.start, world.initial_velocity, z((n, 2)), world.delays * 0,
                 z((n, WORLD_SLOTS, 11)), z((n, WORLD_SLOTS)), z((n, 2)))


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


def sense(world, plant, noise):
    # No post-acquisition actor state enters the delayed box packet.
    age_steps = (plant.elapsed - world.delays).clamp_min(0)
    delayed = world.actors[world.batch_ids, age_steps]
    received = visible(plant.prior_pose.detach(), delayed)
    received = received & (plant.elapsed >= world.delays)[:, None] & (noise[:, 0, :WORLD_SLOTS] > -1.70)
    jitter = noise[:, 1:10, :5]
    delayed = torch.cat((
        delayed[..., :2] + 0.022 * jitter[..., :2],
        delayed[..., 2:4] + 0.058 * jitter[..., 2:4],
        delayed[..., 4:5], (DT * world.delays)[:, None, None].expand(-1, WORLD_SLOTS, -1),
        delayed[..., 6:10], delayed[..., 10:11] + 0.035 * jitter[..., 4:5],
    ), -1)
    tracks = torch.where(received[..., None], delayed, plant.tracks)
    age = torch.where(received, DT * world.delays[:, None], plant.age + DT)
    valid = tracks[..., 7] * (age < 1.2)
    tracks = torch.cat((tracks[..., :5], age[..., None], (0.035 + 0.05 * age)[..., None],
                        valid[..., None], tracks[..., 8:]), -1)
    odometry = noise[:, 10]
    pose_noise = torch.cat((0.012 * odometry[:, :2], 0.055 * odometry[:, 2:3]), -1)
    pose = 0.4 * plant.prior_pose + 0.6 * plant.pose + pose_noise
    twist = plant.velocity[:, :2] + torch.stack((0.04 * odometry[:, 3], 0.055 * odometry[:, 4]), -1)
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
    ego, boxes = encode_observation(pose, twist, goal, world.limits, selected, plant.command,
                                    torch.full_like(plant.velocity[:, 0], 0.075))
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


def advance(world, plant, command, tracks, age):
    forward = 0.5 * (plant.command[:, 0] + plant.prior_command[:, 0])
    delayed = torch.stack((forward, plant.command[:, 1]), -1)
    applied = torch.where(world.region[:, None], delayed, command)
    basis = response_features(plant.velocity, applied)
    velocity = (world.response @ basis[..., None]).squeeze(-1)
    body_velocity = torch.stack((velocity[:, 0], velocity[:, 2]), -1)
    xy = plant.pose[:, :2] + DT * rotate(body_velocity, plant.pose[:, 2])
    heading = plant.pose[:, 2] + DT * velocity[:, 1]
    pose = torch.cat((xy, heading[:, None]), -1)
    elapsed = plant.elapsed + 1
    boxes = world.actors[world.batch_ids, elapsed]
    gap, boundary = signed_gaps(pose, boxes, world.extent, world.limits)
    contact = gap < 0.0
    outside = boundary < 0.0
    # Tail clears the farther of the initial and current obstacle regions.
    support = (boxes[..., 8] * boxes[..., 10].cos().abs() + boxes[..., 9] * boxes[..., 10].sin().abs())
    far = torch.maximum(world.actors[:, 0, :, 0], boxes[..., 0]) + support
    far = torch.where(boxes[..., 7] > 0, far, -10.0).amax(-1)
    tail = xy[:, 0] - (world.extent * torch.stack((heading.cos(), heading.sin()), -1).abs()).sum(-1)
    success = (tail > far) & ~contact & ~outside
    done = success | contact | outside | (elapsed >= world.deadline)
    prior_heading = plant.pose[:, 2]
    prior_tail = plant.pose[:, 0] - (
        world.extent * torch.stack((prior_heading.cos(), prior_heading.sin()), -1).abs()
    ).sum(-1)
    lateral_cost = (xy[:, 1] - world.goal[:, 1]).abs() - (plant.pose[:, 1] - world.goal[:, 1]).abs()
    delta = 0.55 * (xy[:, 0] - plant.pose[:, 0]) + 0.45 * (tail - prior_tail) - 0.20 * lateral_cost * (~world.region)
    risk = F.softplus((0.19 - torch.minimum(gap, boundary)) * 12.0).square() / 144.0
    reward = (
        REWARD["progress"] * delta - REWARD["time"] - REWARD["clearance"] * risk
        - REWARD["smooth"] * (command - plant.command).square().sum(-1)
        + REWARD["success"] * success - REWARD["failure"] * (contact | outside)
    )
    plant = Plant(pose, plant.pose, velocity, command, elapsed, tracks, age, plant.command)
    return plant, reward, done, success, contact, outside, torch.minimum(gap, boundary)
