"""Replay Go2-W field observations through a frozen network and log proposed commands."""

import argparse
import json
import math
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from channel_competition.bio_navigation import BioNavigator
from channel_competition.go2w_route import ObstacleRegionRoute, SingleObstacleRoute
from channel_competition.region_readout import RegionMotorReadout
from common.go2.dynamic_sensing import ObstacleTracks
from common.go2.localization import DT
from common.go2w_mid360 import validate_site, vector


def shared_motion(first, second):
    """Signed motion supported by both estimates along each field axis."""
    return np.where(first * second > 0.0, np.sign(first) * np.minimum(abs(first), abs(second)), 0.0)


def observe_box_motion(track, detection, stamp, previous_scan):
    # Partial views can shift a box center even when one visible edge stays still.
    c, s = np.abs([np.cos(detection["relative_yaw"]), np.sin(detection["relative_yaw"])])
    half_x, half_y = detection["half_size"]
    extent = np.array([c * half_x + s * half_y, s * half_x + c * half_y])
    center = detection["relative"]
    edges = np.stack((center - extent, center + extent))
    interval_velocity = np.zeros(2)
    observed_velocity = np.zeros(2)
    last = track.get("box_sample")
    if last is not None and last[0] == previous_scan and stamp > last[0]:
        edge_velocity = (edges - last[1]) / (stamp - last[0])
        interval_velocity = shared_motion(*edge_velocity)
        observed_velocity = shared_motion(last[2], interval_velocity)
    track["box_sample"] = (stamp, edges, interval_velocity)
    track["observed_velocity"] = observed_velocity


FIELD_PROFILES = ("field-v37", "field-v37-region", "field-v38", "field-flynav-core")


class Go2WShadow:
    def __init__(self, site, profile="field-v37", intent_seed=0, *, checkpoint=None, runtime=None, route_mode=None, backend="onnxruntime"):
        if profile not in FIELD_PROFILES:
            raise ValueError("Unknown Go2-W navigation profile")
        validate_site(site)
        course = SimpleNamespace(
            goal=np.array([*site["goal_field_xy_m"], 0.0]),
            limits=site["limits_field_xmin_xmax_ymin_ymax_m"],
        )
        if profile == "field-flynav-core":
            from channel_competition.flynav_core import FlyNavCoreNavigator

            self.navigator = FlyNavCoreNavigator(course, checkpoint, intent_seed=intent_seed, runtime=runtime, backend=backend)
        elif profile == "field-v38":
            from channel_competition.circuit_v38 import V38Navigator

            self.navigator = V38Navigator(course, intent_seed=intent_seed)
        else:
            self.navigator = BioNavigator(course, intent_seed=intent_seed)
        self.tracks = ObstacleTracks(measurement_std=site["box_measurement_std_m"], maximum_age_s=1.2)
        self.profile = profile
        region = profile == "field-v37-region" if route_mode is None else route_mode == "region"
        if route_mode is None and profile in ("field-v38", "field-flynav-core"):
            region = site.get("region_far_edge_m") is not None
        self.route = ObstacleRegionRoute(site) if region else SingleObstacleRoute(site)
        if profile == "field-v37-region":
            # Effective positive gains from the paired four-obstacle development branches.
            model = self.navigator.model
            for weight, gain in (
                (model.raw_local_goal, 2.5),
                (model.raw_local_hazard, 10.0),
                (model.raw_local_choice, 7.5),
            ):
                weight.detach().fill_(math.log(math.expm1(gain)))
            self.navigator.region_readout = RegionMotorReadout.from_checkpoint(self.route)
        self.box_motion = "edges"
        self.last_box_stamp = None
        self.next_id = 1
        self.epoch = self.last_frame_s = self.last_cloud = None

    def update_tracks(self, boxes, step, stamp=None):
        self.tracks.expire(step)
        measurements = []
        for box in boxes:
            center = vector(box["center"], 2, "box center")
            half = vector(box["half_size"], 2, "box half size")
            if (half <= 0).any() or not np.isfinite(box["yaw"]):
                raise ValueError("Invalid measured rectangle")
            measurements.append(
                dict(
                    relative=center,
                    half_size=half,
                    radius=float(np.linalg.norm(half)),
                    relative_yaw=box["yaw"],
                )
            )
        pairs = []
        for identity, track in self.tracks.tracks.items():
            x, _ = self.tracks.predict(track, (step - track["step"]) * DT)
            for k, detection in enumerate(measurements):
                distance = np.linalg.norm(detection["relative"] - x[:2])
                if distance <= 0.55:  # initial association gate, metres
                    pairs.append((distance, identity, k))
        used = set()
        for _, identity, k in sorted(pairs):
            if identity not in used and "identity" not in measurements[k]:
                measurements[k]["identity"] = identity
                used.add(identity)
        for detection in measurements:
            if "identity" not in detection:
                detection["identity"] = self.next_id
                self.next_id += 1
        # Centers and box axes are already in the field frame at acquisition.
        self.tracks.update([dict(step=step, detections=measurements)], {step: (np.zeros(3), 0.0)})
        stamp = step * DT if stamp is None else stamp
        for detection in measurements:
            observe_box_motion(
                self.tracks.tracks[detection["identity"]], detection, stamp, self.last_box_stamp
            )
        self.last_box_stamp = stamp

    def frame(self, frame):
        now, odom, start, cloud = vector(
            [frame[k] for k in ("stamp_s", "odom_s", "cloud_start_s", "cloud_s")], 4, "timestamps"
        )
        if not (0 <= now - start <= 0.30 and start <= cloud <= now and 0 <= now - odom <= 0.30):
            raise ValueError("Invalid acquisition times or stale sensor frame")
        if self.last_cloud is not None and (cloud <= self.last_cloud or now < self.last_frame_s):
            raise ValueError("Out-of-order sensor frame")
        if self.last_cloud is not None and cloud - self.last_cloud > 0.30:
            raise ValueError("Sensor stream interrupted; start a new shadow session")
        if frame["points"] <= 0 or not np.isfinite(frame["yaw_variance"]) or frame["yaw_variance"] <= 0:
            raise ValueError("Missing sensor returns or yaw variance")
        pose, twist = vector(frame["pose"], 3, "field pose"), vector(frame["twist"], 2, "body twist")
        if self.epoch is None:
            self.epoch = start
        self.last_cloud, self.last_frame_s = cloud, now
        acquisition, step = [round((t - self.epoch) / DT) for t in (cloud, now)]
        self.update_tracks(frame["boxes"], acquisition, cloud)
        if not frame.get("policy_tick", True):
            return None
        self.tracks.expire(step)
        nav = self.navigator
        target, route_info = self.route.update(frame["boxes"], pose, odom)
        nav.course.goal[:2] = target
        nav.command(pose, twist, frame["yaw_variance"], self.tracks, step)
        if not nav.trace:
            return None
        row = nav.trace.pop()
        return dict(
            kind="proposal",
            stamp_s=now,
            odom_age_s=now - odom,
            scan_age_s=now - cloud,
            points=frame["points"],
            retained_points=frame["retained_points"],
            boxes=len(frame["boxes"]),
            tracks=len(self.tracks.tracks),
            box_motion=self.box_motion,
            slot_ids=row["object_identities"],
            ego=row["observation"],
            objects=row["objects"],
            forward_mps=row["command"][0],
            yaw_rate_rps=row["command"][1],
            decision_ms=row["decision_ms"],
            profile=self.profile,
            route=route_info,
            pose=pose.tolist(),
            cloud_start_s=start,
        )


def replay(source, dest, profile, seed, checkpoint=None, runtime=None, backend="onnxruntime"):
    def emit(record):
        dest.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        dest.flush()

    header = json.loads(next(source, "{}"))
    if header.get("kind") != "session" or header.get("version") != 1:
        raise ValueError("Expected a version 1 MID-360 capture session")
    shadow = Go2WShadow(header["site"], profile, seed, checkpoint=checkpoint, runtime=runtime, backend=backend)
    emit(
        dict(
            kind="shadow_session",
            profile=profile,
            intent_seed=seed,
            site=header["site"],
            box_motion=shadow.box_motion,
        )
    )
    proposals = drops = frames = 0
    for line in source:
        record = json.loads(line)
        if record["kind"] == "drop":
            emit(record)
            drops += 1
        elif record["kind"] == "frame":
            started = perf_counter()
            try:
                proposal = shadow.frame(record)
            except ValueError as error:
                emit(dict(kind="invalid_session", reason=str(error), stamp_s=record["stamp_s"]))
                raise
            frames += 1
            if proposal is not None:
                proposal["shadow_compute_ms"] = 1000 * (perf_counter() - started)
                emit(proposal)
                proposals += 1
        else:
            raise ValueError("Unexpected capture record: " + str(record["kind"]))
    if not proposals:
        raise ValueError(f"No usable sensor frames ({drops} drops)")
    return dict(frames=frames, proposals=proposals, drops=drops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Capture JSONL or - for stdin")
    parser.add_argument("--output", required=True, help="New proposal log")
    parser.add_argument("--profile", choices=FIELD_PROFILES, default="field-v37")
    parser.add_argument("--checkpoint")
    parser.add_argument("--runtime", help="Exported single-tick FlyNavCore ONNX graph")
    parser.add_argument("--backend", choices=("onnxruntime", "openvino"), default="onnxruntime")
    parser.add_argument("--intent-seed", type=int, default=0)
    args = parser.parse_args()
    if args.profile == "field-flynav-core" and args.checkpoint is None:
        parser.error("--profile field-flynav-core requires --checkpoint")
    source = sys.stdin if args.input == "-" else open(args.input, encoding="utf-8")
    try:
        with open(args.output, "x", encoding="utf-8") as dest:
            print(json.dumps(replay(source, dest, args.profile, args.intent_seed, args.checkpoint, args.runtime, args.backend)),
                  file=sys.stderr)
    finally:
        if source is not sys.stdin:
            source.close()


if __name__ == "__main__":
    main()
