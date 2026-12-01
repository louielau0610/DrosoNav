"""Explicitly armed consumer for live Go2-W route proposals."""

import argparse
import json
import math
import struct
import time
from pathlib import Path


PROPOSAL_STREAM_TIMEOUT_S = 1.0


def stream_is_current(now_s, last_s, profile):
    timeout_s = PROPOSAL_STREAM_TIMEOUT_S if profile == "field-flynav-core" else 0.30
    return last_s <= now_s <= last_s + timeout_s


def route_command(row, now_s, profile="field-v37"):
    if (
        row.get("kind") != "proposal"
        or row.get("profile") != profile
        or row.get("box_motion") != "edges"
    ):
        raise ValueError(f"Expected a {profile} route proposal")
    age = now_s - row["cloud_start_s"]
    if not math.isfinite(age) or age < 0:
        raise ValueError("Invalid acquisition time")
    if profile != "field-flynav-core" and age > 0.30:
        raise ValueError("Stale acquisition")
    status = row["route"]["status"]
    if profile == "field-flynav-core" and status == "outside_field":
        # Older proposal streams carried this advisory status together with the neural command.
        status = "approach"
    terminals = {
        "field-v37": ("rejoined",),
        "field-v37-region": ("passed",),
        "field-flynav-core": ("rejoined", "passed"),
    }
    if status == "outside_field" or status in terminals[profile]:
        return status, None
    if status != "approach" and not (profile != "field-v37-region" and status == "returning"):
        raise ValueError(f"Unexpected route state for {profile}: {status}")
    v, w = row["forward_mps"], row["yaw_rate_rps"]
    if not all(map(math.isfinite, (v, w))):
        raise ValueError("Invalid neural command")
    return status, dict(x=v, y=0.0, z=w)


def check_pilot_header(header, trial_id, site):
    expected = dict(kind="shadow_session", profile="field-flynav-core", checkpoint="flynav_core_v2_s101.pt",
                    intent_seed=0, runtime_backend="torchscript", stamp_source="proposal_ready_realtime", warmup_ticks=8)
    if any(header.get(k) != value for k, value in expected.items()) or header.get("site") != site:
        raise ValueError("Proposal header differs from the locked live pilot session")
    if site.get("scenario") == "shifted_doorway" and header.get("route_mode") != "doorway":
        raise ValueError("Box-door trial requires the doorway planner")
    if site.get("trial_id") != trial_id or site.get("region_far_edge_m") is None:
        raise ValueError("Trial ID or measured region finish missing in site.json")


def feedback_record(sport, wheel, epoch):
    """Preserve the latest received samples and their monotonic ages, including unhealthy samples."""
    def finite(value):
        return float(value) if math.isfinite(value) else None
    return dict(measured_velocity_mps=[finite(v) for v in sport[1].velocity] if sport else None,
                measured_wz_rps=finite(sport[1].yaw_speed) if sport else None,
                wheel_dq_rad_s=[finite(v) for v in wheel[1]] if wheel else None,
                sport_age_s=epoch-sport[0] if sport else None, wheel_age_s=epoch-wheel[0] if wheel else None,
                sport_mode=int(sport[1].mode) if sport else None, error_code=int(sport[1].error_code) if sport else None)


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from unitree_api.msg import Request, Response
    from unitree_go.msg import LowState, SportModeState, WirelessController

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposals")
    parser.add_argument("log")
    parser.add_argument("--profile", choices=("field-v37", "field-v37-region", "field-flynav-core"), default="field-v37")
    parser.add_argument("--pilot-trial", help="Record the authorized trial ID and detailed chassis telemetry")
    args = parser.parse_args()
    if args.pilot_trial and args.profile != "field-flynav-core":
        parser.error("--pilot-trial requires field-flynav-core")
    if args.pilot_trial:
        marker = json.loads(Path(args.log).with_name("started.json").read_text(encoding="utf-8"))
        if marker.get("trial_id") != args.pilot_trial or not marker.get("operator_authorization"):
            parser.error("Missing individual pilot start record")
    rclpy.init()
    node = rclpy.create_node("go2w_route_trial")
    pub = node.create_publisher(Request, "/api/sport/request", 10)
    now = time.monotonic
    sport = wheel = None
    last_remote = last_foreign = last_ack = -math.inf
    rejected = False
    own = {}
    pending_move_ids = set()

    def sport_cb(msg):
        nonlocal sport
        sport = (now(), msg)

    def wheel_cb(msg):
        nonlocal wheel, last_remote
        keys, lx, rx, ry, _, ly = struct.unpack_from("<H5f", bytes(msg.wireless_remote), 2)
        wheel = (now(), [float(m.dq) for m in msg.motor_state[12:16]])
        if keys or max(map(abs, (lx, rx, ry, ly))) > 0.12:
            last_remote = now()

    def remote_cb(msg):
        nonlocal last_remote
        if msg.keys or max(map(abs, (msg.lx, msg.ly, msg.rx, msg.ry))) > 0.12:
            last_remote = now()

    def request_cb(msg):
        nonlocal last_foreign
        ident = msg.header.identity
        if ident.api_id in (1003, 1008) and ident.id not in own:
            last_foreign = now()

    def response_cb(msg):
        nonlocal last_ack, rejected
        ident = msg.header.identity.id
        if own.get(ident) == 1008:
            if msg.header.status.code:
                rejected = True
            elif args.profile != "field-flynav-core" or ident in pending_move_ids:
                last_ack = now()
            pending_move_ids.discard(ident)

    def spin():
        rclpy.spin_once(node, timeout_sec=0.01)

    def clock_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def event(kind, **fields):
        if args.pilot_trial:
            log.write(json.dumps(dict(kind=kind, event_stamp_s=clock_s(), trial_id=args.pilot_trial, **fields),
                                 allow_nan=False) + "\n")

    def healthy(idle=False):
        if not sport or not wheel or now() - min(wheel[0], sport[0]) >= 0.35:
            return False
        msg = sport[1]
        if msg.error_code or msg.mode not in (1, 3) or len(wheel[1]) != 4:
            return False
        values = [*msg.velocity, msg.yaw_speed, *msg.imu_state.rpy, *wheel[1]]
        if not all(map(math.isfinite, values)) or max(map(abs, msg.imu_state.rpy[:2])) >= 0.25:
            return False
        return not idle or (
            msg.mode == 1
            and max(map(abs, msg.velocity[:2])) < 0.09
            and abs(msg.yaw_speed) < 0.15
            and max(map(abs, wheel[1])) < 0.18
        )

    def send(api, param=None):
        nonlocal last_ack
        msg = Request()
        ident = time.monotonic_ns()
        msg.header.identity.id, msg.header.identity.api_id = ident, api
        if param is not None:
            msg.parameter = json.dumps(param, allow_nan=False)
        own[ident] = api
        if api == 1008 and args.profile == "field-flynav-core":
            if not pending_move_ids:
                last_ack = now()
            pending_move_ids.add(ident)
        pub.publish(msg)
        return ident, clock_s()

    node.create_subscription(SportModeState, "/lf/sportmodestate", sport_cb, qos_profile_sensor_data)
    for topic in ("/lowstate", "/lf/lowstate"):
        node.create_subscription(LowState, topic, wheel_cb, qos_profile_sensor_data)
    node.create_subscription(
        WirelessController, "/wirelesscontroller", remote_cb, qos_profile_sensor_data
    )
    node.create_subscription(Request, "/api/sport/request", request_cb, 10)
    node.create_subscription(Response, "/api/sport/response", response_cb, 10)
    moved = takeover = False
    takeover_source = None
    reason = "Interrupted"
    log = open(args.log, "x", buffering=1)
    try:
        event("trial_start", profile=args.profile, stream_timeout_ms=round(1000 * PROPOSAL_STREAM_TIMEOUT_S))
        with open(args.proposals) as stream:
            if args.pilot_trial:
                site = json.loads(Path(args.log).with_name("site.json").read_text(encoding="utf-8"))
                check_pilot_header(json.loads(stream.readline()), args.pilot_trial, site)
            start = idle_since = now()
            while now() - idle_since < 1.1:
                spin()
                if not healthy(idle=True) or max(last_remote, last_foreign) > now() - 1.1:
                    idle_since = now()
                if now() - start > 7.0:
                    raise RuntimeError("Stationary feedback not established")
            if not pub.get_subscription_count() or not node.count_publishers("/api/sport/response"):
                raise RuntimeError("Chassis interface unavailable")
            stream.seek(0, 2)
            start = last_row = now()
            last_ack = start
            while now() - start < 45.0:
                spin()
                if max(last_remote, last_foreign) >= start:
                    takeover = True
                    takeover_source = "wireless_controller" if last_remote >= last_foreign else "external_chassis_request"
                    raise RuntimeError("Operator takeover")
                if not healthy():
                    raise RuntimeError("Chassis feedback stale or unhealthy")
                if rejected:
                    raise RuntimeError("Chassis rejected motion request")
                awaiting_ack = bool(pending_move_ids) if args.profile == "field-flynav-core" else moved
                if awaiting_ack and now() - last_ack > 0.45:
                    raise RuntimeError("Motion acknowledgement lost")
                if not stream_is_current(now(), last_row, args.profile):
                    raise RuntimeError("Live proposal stream interrupted")
                pos = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(pos)
                    continue
                row = json.loads(line)
                if args.pilot_trial and row.get("kind") in ("drop", "invalid_session"):
                    raise RuntimeError("Sensor stream: " + row["reason"])
                decision_time = clock_s()
                if args.pilot_trial and not stream_is_current(decision_time, row["stamp_s"], args.profile):
                    raise RuntimeError("Live proposal stream interrupted")
                status, param = route_command(row, decision_time, args.profile)
                last_row = now()
                sent = None
                if param is not None:
                    sent = send(1008, param)
                    moved = True
                record = dict(stamp_s=row["stamp_s"], route=row["route"], pose=row["pose"], command=param)
                if args.pilot_trial:
                    event("drive_step", **record, frame_stamp_s=row["frame_stamp_s"], cloud_start_s=row["cloud_start_s"],
                          api_id=1008 if sent else None, request_id=sent[0] if sent else None,
                          sent_stamp_s=sent[1] if sent else None, **feedback_record(sport, wheel, now()))
                else:
                    log.write(json.dumps(record) + "\n")
                if param is None:
                    if status == "outside_field":
                        raise RuntimeError(status)
                    reason = status
                    print(status, flush=True)
                    return
            raise RuntimeError("Trial time limit")
    except (Exception, KeyboardInterrupt) as error:
        reason = str(error) or type(error).__name__
        raise
    finally:
        try:
            stops = []
            if moved and not takeover:
                for _ in range(2):
                    stops.append(send(1003))
                    until = now() + 0.15
                    while now() < until:
                        spin()
            for ident, stamp in stops:
                event("stop_request", api_id=1003, request_id=ident, sent_stamp_s=stamp)
        finally:
            try:
                event("trial_end", reason=reason, motion_request_sent=moved, takeover_source=takeover_source,
                      remote_takeover_observed=takeover_source=="wireless_controller", **feedback_record(sport, wheel, now()))
            finally:
                log.close()
                node.destroy_node()
                rclpy.shutdown()


if __name__ == "__main__":
    main()
