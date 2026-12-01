"""Replay Go2-W field observations through a frozen network and log proposed commands."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter, time
from types import SimpleNamespace

import numpy as np

from channel_competition.bio_navigation import BioNavigator
from channel_competition.go2w_route import ObstacleRegionRoute, SingleObstacleRoute
from channel_competition.region_readout import RegionMotorReadout
from common.go2.dynamic_sensing import ObstacleTracks
from common.go2.localization import DT
from common.go2w_mid360 import validate_site, vector
from common.go2w_route_drive import stream_is_current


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
YIELD_ACTIVITY = ("upstream_withdrawal", "yield_retreat", "yield_turn")


class Go2WShadow:
    def __init__(self, site, profile="field-v37", intent_seed=0, *, checkpoint=None, runtime=None, route_mode=None, backend="onnxruntime"):
        if profile not in FIELD_PROFILES:
            raise ValueError("Unknown Go2-W navigation profile")
        bounded = profile != "field-flynav-core"
        validate_site(site, require_field_limits=bounded)
        course = SimpleNamespace(
            goal=np.array([*site["goal_field_xy_m"], 0.0]),
            # The existing encoder clips these open-space distance channels to its finite maximum.
            limits=site["limits_field_xmin_xmax_ymin_ymax_m"] if bounded else [-np.inf, np.inf, -np.inf, np.inf],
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
        self.doorway = not bounded and site.get("scenario") == "shifted_doorway"
        if self.doorway:
            from channel_competition.go2w_doorway import DoorwayRoute

            self.route = DoorwayRoute(site)
        else:
            route_type = ObstacleRegionRoute if region else SingleObstacleRoute
            self.route = route_type(site, bounded=bounded)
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
        if self.doorway:
            from channel_competition.go2w_doorway import FACE_TOLERANCE_M

            for detection, (jamb, covered) in zip(measurements, self.route.box_labels(boxes)):
                detection.update(jamb=jamb, covered=covered)
        pairs = []
        for identity, track in self.tracks.tracks.items():
            x, _ = self.tracks.predict(track, (step - track["step"]) * DT)
            for k, detection in enumerate(measurements):
                distance = np.linalg.norm(detection["relative"] - x[:2])
                if distance <= 0.55:  # initial association gate, metres
                    if self.doorway:
                        if detection["jamb"] != track.get("jamb"):
                            continue
                        if detection["covered"] or track.get("covered"):
                            difference = np.sort(detection["half_size"]) - np.sort(track["half_size"])
                            if np.any(abs(difference) > FACE_TOLERANCE_M):
                                continue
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
        if self.doorway:
            seen = {d["jamb"] for d in measurements if d["jamb"] is not None}
            for identity, track in list(self.tracks.tracks.items()):
                # A single enlarged return is visible immediately. Retire its stale extent only
                # after the original jambs reappear on two consecutive scans without a match.
                if identity not in used and track.get("single_merge"):
                    recovered = seen.issuperset(track["covered"])
                    track["recoveries"] = track.get("recoveries", 0) + 1 if recovered else 0
                    if track["recoveries"] >= 2:
                        del self.tracks.tracks[identity]
                        self.tracks.expired += 1
        # Centers and box axes are already in the field frame at acquisition.
        self.tracks.update([dict(step=step, detections=measurements)], {step: (np.zeros(3), 0.0)})
        stamp = step * DT if stamp is None else stamp
        for detection in measurements:
            track = self.tracks.tracks[detection["identity"]]
            if self.doorway:
                track.update(jamb=detection["jamb"], covered=detection["covered"],
                             single_merge=bool(detection["covered"]) and detection["identity"] not in used,
                             recoveries=0)
            observe_box_motion(
                track, detection, stamp, self.last_box_stamp
            )
        self.last_box_stamp = stamp

    def frame(self, frame, *, neural=False):
        now, odom, start, cloud = vector(
            [frame[k] for k in ("stamp_s", "odom_s", "cloud_start_s", "cloud_s")], 4, "timestamps"
        )
        if not (start <= cloud <= now and odom <= now):
            raise ValueError("Invalid acquisition times")
        if self.profile != "field-flynav-core" and now - min(start, odom) > 0.30:
            raise ValueError("Stale sensor frame")
        if self.last_cloud is not None and (cloud <= self.last_cloud or now < self.last_frame_s):
            raise ValueError("Out-of-order sensor frame")
        if self.last_cloud is not None and not stream_is_current(cloud, self.last_cloud, self.profile):
            raise ValueError("Sensor stream interrupted; start a new shadow session")
        if frame["points"] <= 0 or not np.isfinite(frame["yaw_variance"]) or frame["yaw_variance"] <= 0:
            raise ValueError("Missing sensor returns or yaw variance")
        pose, twist = vector(frame["pose"], 3, "field pose"), vector(frame["twist"], 2, "body twist")
        if self.epoch is None:
            self.epoch = start
        self.last_cloud, self.last_frame_s = cloud, now
        acquisition, step = [round((t - self.epoch) / DT) for t in (cloud, now)]
        if self.doorway and self.route.jambs is None and frame.get("policy_tick", True):
            self.route.locate(frame["boxes"])
        self.update_tracks(frame["boxes"], acquisition, cloud)
        if not frame.get("policy_tick", True):
            return None
        self.tracks.expire(step)
        nav = self.navigator
        target, route_info = self.route.update(frame["boxes"], pose, odom)
        if target is None:
            return None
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
            **({name: row[name] for name in YIELD_ACTIVITY} if neural else {}),
        )


def warm_policy(sample, profile, seed, checkpoint, runtime, backend):
    """Prime the shared encoder and runtime on eight disposable, ordered sample decisions."""
    with sample.open(encoding="utf-8") as stream:
        shadow = Go2WShadow(json.loads(next(stream))["site"], profile, seed, checkpoint=checkpoint,
                            runtime=runtime, backend=backend)
        shadow.navigator.trace_activity = ()
        ticks = 0
        for frame in map(json.loads, stream):
            if frame["kind"] == "frame" and shadow.frame(frame) is not None:
                ticks += 1
                if ticks == 8:
                    return ticks
    raise ValueError("Warmup sample must supply eight decisions")


def replay(source, dest, profile, seed, checkpoint=None, runtime=None, backend="onnxruntime", *, live_clock=None, neural=False,
           warmup_ticks=0):
    def emit(record):
        dest.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        dest.flush()

    header = json.loads(next(source, "{}"))
    if header.get("kind") != "session" or header.get("version") != 1:
        raise ValueError("Expected a version 1 MID-360 capture session")
    shadow_type = Go2WShadow
    if profile == "field-flynav-core" and header["site"].get("doorway_observation") == "scan_floor_and_forward_turn":
        from workstation.go2w_pilot.doorway_replay import DoorwayReplay

        shadow_type = DoorwayReplay
    shadow = shadow_type(header["site"], profile, seed, checkpoint=checkpoint, runtime=runtime, backend=backend)
    if neural and not shadow.navigator.model.config.dynamic_v2:
        raise ValueError("Offline yield signals require a dynamic v2 checkpoint")
    if neural or (live_clock and profile == "field-flynav-core"):
        shadow.navigator.trace_activity = YIELD_ACTIVITY if neural else ()
    emit(
        dict(
            kind="shadow_session",
            profile=profile,
            intent_seed=seed,
            site=header["site"],
            box_motion=shadow.box_motion,
            checkpoint=Path(checkpoint).name if checkpoint else None,
            runtime_backend=backend if runtime else "pytorch_cpu",
            warmup_ticks=warmup_ticks,
            **({"route_mode": "doorway"} if shadow.doorway else {}),
            **({"policy_affinity": sorted(os.sched_getaffinity(0))} if live_clock and hasattr(os, "sched_getaffinity") else {}),
            stamp_source="proposal_ready_realtime" if live_clock else "capture_frame",
        )
    )
    proposals = drops = frames = 0
    for line in source:
        record = json.loads(line)
        if record["kind"] == "drop":
            drops += 1
            if profile != "field-flynav-core" or record.get("recoverable") is not True:
                emit(record)
        elif record["kind"] == "frame":
            started = perf_counter()
            try:
                proposal = shadow.frame(record, neural=neural)
            except ValueError as error:
                emit(dict(kind="invalid_session", reason=str(error), stamp_s=record["stamp_s"]))
                raise
            frames += 1
            if proposal is not None:
                proposal["shadow_compute_ms"] = 1000 * (perf_counter() - started)
                if live_clock:
                    proposal["frame_stamp_s"] = proposal["stamp_s"]
                    proposal["stamp_s"] = live_clock()
                    proposal["end_to_end_ms"] = 1000 * (proposal["stamp_s"] - proposal["cloud_start_s"])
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
    parser.add_argument("--runtime", help="Exported single-tick FlyNavCore policy")
    parser.add_argument("--backend", choices=("onnxruntime", "openvino", "torchscript"), default="onnxruntime")
    parser.add_argument("--intent-seed", type=int, default=0)
    parser.add_argument("--warmup-sample", type=Path, help="Prime a separate shadow before consuming the live stream")
    parser.add_argument("--ready-file", type=Path, help="Signal the capture process after offline warmup")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live-clock", action="store_true", help="Stamp live proposals at completion using the XT-16 host clock")
    mode.add_argument("--offline-neural", action="store_true", help="Include the three v2 yield signals during eager replay")
    args = parser.parse_args()
    if args.profile == "field-flynav-core" and args.checkpoint is None:
        parser.error("--profile field-flynav-core requires --checkpoint")
    if args.live_clock and args.input != "-":
        parser.error("--live-clock requires a current sensor stream on stdin")
    if args.offline_neural and (args.profile != "field-flynav-core" or args.runtime):
        parser.error("--offline-neural requires the v2 field-flynav-core PyTorch checkpoint")
    if args.ready_file and not args.warmup_sample:
        parser.error("--ready-file requires --warmup-sample")
    ticks = warm_policy(args.warmup_sample, args.profile, args.intent_seed, args.checkpoint,
                        args.runtime, args.backend) if args.warmup_sample else 0
    source = sys.stdin if args.input == "-" else open(args.input, encoding="utf-8")
    try:
        with open(args.output, "x", encoding="utf-8") as dest:
            if args.ready_file:
                args.ready_file.touch(exist_ok=False)
            print(json.dumps(replay(source, dest, args.profile, args.intent_seed, args.checkpoint, args.runtime, args.backend,
                                    live_clock=time if args.live_clock else None, neural=args.offline_neural, warmup_ticks=ticks)),
                  file=sys.stderr)
    finally:
        if source is not sys.stdin:
            source.close()


if __name__ == "__main__":
    main()
