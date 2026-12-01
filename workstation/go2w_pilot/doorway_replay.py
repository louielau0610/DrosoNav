"""Replay a measured Go2-W box doorway with latency compensation and forward turning references."""
import argparse
from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np

from channel_competition.go2w_doorway import DoorwayRoute
from channel_competition.go2w_shadow import Go2WShadow
from common.go2w_mid360 import field_frame
from workstation.go2w_pilot.xt16_static_capture import scan_floor_mask


def scan_boxes(xyz, times, history, site, stamp):
    """Refit the observed floor in the sensor frame before deskew and connected-cell fitting."""
    keep = np.unique(np.r_[np.arange(0, len(xyz), 3), times.argmin(), times.argmax()])
    mask = scan_floor_mask(xyz, keep)
    if mask is None:
        return None
    return field_frame(xyz[keep], times[keep], history, site, stamp, max_age_s=None, cloud_height_mask=mask)["boxes"]


def planar_sample(frame, site):
    """Older archives retain XY and yaw in the field. Reconstruct only those components."""
    x, y, heading = frame["pose"]
    x0, y0, angle = site["field_in_world_xy_yaw"]
    c, s = np.cos(angle), np.sin(angle)
    pos = np.array([x0 + c*x - s*y, y0 + s*x + c*y, 0.])
    half = (heading + angle) / 2
    quat = np.array([0., 0., np.sin(half), np.cos(half)])
    return frame["odom_s"], pos, quat, np.asarray(frame["twist"]), frame["yaw_variance"]


def refitted_frames(records, site, archive):
    times_by_end = {}
    for label in ("previous", "event", "next"):
        if label + "_times" in archive:
            times = archive[label + "_times"]
            times_by_end[float(times.max())] = label, times
    history = deque(maxlen=16)
    for row in records:
        if row["kind"] == "frame":
            history.append(planar_sample(row, site))
            match = times_by_end.get(row["cloud_s"])
            if match is not None:
                label, times = match
                poses = history
                if label + "_poses" in archive:
                    poses = [(r[0], r[1:4], r[4:8], None, r[8]) for r in archive[label + "_poses"]]
                boxes = scan_boxes(archive[label + "_points"], times, poses, site, row["stamp_s"])
                if boxes is not None:
                    row = dict(row, boxes=boxes, refit_pose_source="planar_archive" if poses is history else "full_archive")
        yield row


def clear_turn_reference(gate, pose, boxes, goal):
    """Choose a short, forward arc with room for the rotating chassis on the observed scan."""
    delta = goal - pose[:2]
    horizon = min(gate.length / 2, np.linalg.norm(delta))
    if horizon < .01:
        return goal
    heading = np.array([np.cos(pose[2]), np.sin(pose[2])])
    left = np.array([-heading[1], heading[0]])
    max_curvature = 1. / np.linalg.norm(gate.body_half)
    goal_curvature = 2. * (delta @ left) / (delta @ delta)
    curvatures = np.unique(np.r_[np.linspace(-max_curvature, max_curvature, 17),
                                 np.clip(goal_curvature, -max_curvature, max_curvature)])[:, None]
    lengths = np.linspace(0., horizon, max(3, int(np.ceil(horizon / .05)) + 1))
    turn = curvatures * lengths
    forward = lengths * np.sinc(turn / np.pi)
    lateral = lengths * np.sinc(turn / (2*np.pi)) * np.sin(turn / 2)
    x = pose[0] + forward * heading[0] + lateral * left[0]
    y = pose[1] + forward * heading[1] + lateral * left[1]
    yaw = pose[2] + turn
    c, s = np.cos(yaw), np.sin(yaw)
    ox, oy = gate.body_offset
    bx, by = x + ox*c - oy*s, y + ox*s + oy*c
    hx, hy = gate.body_half
    clear = np.ones(len(curvatures), dtype=bool)
    for box in boxes:
        dx, dy = box["center"][0] - bx, box["center"][1] - by
        ex, ey = box["half_size"]
        ca, sa = np.cos(box["yaw"]), np.sin(box["yaw"])
        co, si = abs(c*ca + s*sa), abs(s*ca - c*sa)
        gap = np.maximum.reduce((abs(dx*c + dy*s) - hx - ex*co - ey*si,
                                 abs(-dx*s + dy*c) - hy - ex*si - ey*co,
                                 abs(dx*ca + dy*sa) - ex - hx*co - hy*si,
                                 abs(-dx*sa + dy*ca) - ey - hx*si - hy*co))
        clear &= gap.min(axis=1) > 0.
    if not np.any(clear):
        return goal
    ends = np.column_stack((x[:, -1], y[:, -1]))
    remaining = goal - ends
    error = np.arctan2(remaining[:, 1], remaining[:, 0]) - yaw[:, -1]
    turn_left = abs(np.arctan2(np.sin(error), np.cos(error)))
    cost = np.linalg.norm(remaining, axis=1) + turn_left / max_curvature
    return ends[np.argmin(np.where(clear, cost, np.inf))]


class ReplayRoute(DoorwayRoute):
    def update(self, boxes, predicted, stamp):
        goal, info = super().update(boxes, self.measured_pose, stamp)
        if goal is None or self.retrying:
            return goal, info
        far = self.mid + self.normal * (self.exit + self.length)
        delta = far - predicted[:2]
        ahead = delta @ self.normal
        if ahead > 0.:
            slope = delta @ self.tangent / ahead
            body_width = (self.body_half[1] + abs(self.body_offset[1])) * np.linalg.norm(delta) / ahead
            stations = np.array([self.entry, self.exit]) - self.exit - self.length
            if np.max(abs(slope * stations)) + body_width < self.width / 2:
                goal = far
        heading = np.array([np.cos(predicted[2]), np.sin(predicted[2])])
        if (goal - predicted[:2]) @ heading <= 0.:
            goal = clear_turn_reference(self, predicted, boxes, goal)
        return goal, dict(info, reference_xy_m=goal.tolist())


class DoorwayReplay(Go2WShadow):
    def __init__(self, site, *args, **kwargs):
        super().__init__(site, *args, **kwargs)
        if not self.doorway:
            raise ValueError("Expected an observed shifted doorway with field-flynav-core")
        self.route = ReplayRoute(site)

    def frame(self, frame, **kwargs):
        measured = np.asarray(frame["pose"], dtype=float)
        self.route.measured_pose = measured
        dt = frame.get("capture_ready_s", frame["stamp_s"]) - frame["odom_s"]
        v, w = frame["twist"]
        angle = w * dt
        distance = v * dt * np.sinc(angle / (2*np.pi))
        middle = measured[2] + angle / 2
        predicted = measured + [distance * np.cos(middle), distance * np.sin(middle), angle]
        proposal = super().frame(dict(frame, pose=predicted.tolist()), **kwargs)
        if proposal is not None:
            proposal.update(pose=measured.tolist(), policy_pose=predicted.tolist())
        return proposal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scan-archive", type=Path, help="XT-16 scan archive from the same capture")
    args = parser.parse_args()
    source_scans = np.load(args.scan_archive) if args.scan_archive else nullcontext()
    with source_scans as scans, args.capture.open(encoding="utf-8") as source, args.output.open("x", encoding="utf-8") as dest:
        records = map(json.loads, source)
        site = next(records)["site"]
        shadow = DoorwayReplay(site, "field-flynav-core", checkpoint=args.checkpoint,
                               runtime=args.runtime, backend="torchscript")
        shadow.navigator.trace_activity = ()
        for row in (refitted_frames(records, site, scans) if scans is not None else records):
            if row["kind"] == "frame":
                proposal = shadow.frame(row)
                if proposal:
                    if "refit_pose_source" in row:
                        proposal["refit_pose_source"] = row["refit_pose_source"]
                    dest.write(json.dumps(proposal, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
