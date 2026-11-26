"""Explicitly armed consumer for live Go2-W route proposals."""

import argparse
import json
import math
import struct
import time


def route_command(row, now_s, profile="field-v37"):
    if (
        row.get("kind") != "proposal"
        or row.get("profile") != profile
        or row.get("box_motion") != "edges"
    ):
        raise ValueError(f"Expected a {profile} route proposal")
    if not 0 <= now_s - row["cloud_start_s"] <= 0.30:
        raise ValueError("Stale acquisition")
    status = row["route"]["status"]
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


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from unitree_api.msg import Request, Response
    from unitree_go.msg import LowState, SportModeState, WirelessController

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposals")
    parser.add_argument("log")
    parser.add_argument("--profile", choices=("field-v37", "field-v37-region", "field-flynav-core"), default="field-v37")
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("go2w_route_trial")
    pub = node.create_publisher(Request, "/api/sport/request", 10)
    now = time.monotonic
    sport = wheel = None
    last_remote = last_foreign = last_ack = -math.inf
    rejected = False
    own = {}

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
            else:
                last_ack = now()

    def spin():
        rclpy.spin_once(node, timeout_sec=0.01)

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
        msg = Request()
        ident = time.monotonic_ns()
        msg.header.identity.id, msg.header.identity.api_id = ident, api
        if param is not None:
            msg.parameter = json.dumps(param, allow_nan=False)
        own[ident] = api
        pub.publish(msg)

    node.create_subscription(SportModeState, "/lf/sportmodestate", sport_cb, qos_profile_sensor_data)
    for topic in ("/lowstate", "/lf/lowstate"):
        node.create_subscription(LowState, topic, wheel_cb, qos_profile_sensor_data)
    node.create_subscription(
        WirelessController, "/wirelesscontroller", remote_cb, qos_profile_sensor_data
    )
    node.create_subscription(Request, "/api/sport/request", request_cb, 10)
    node.create_subscription(Response, "/api/sport/response", response_cb, 10)
    moved = takeover = False
    try:
        with open(args.proposals) as stream, open(args.log, "x", buffering=1) as log:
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
                    raise RuntimeError("Operator takeover")
                if not healthy() or rejected or (moved and now() - last_ack > 0.45):
                    raise RuntimeError("Chassis feedback or acknowledgement lost")
                if now() - last_row > 0.30:
                    raise RuntimeError("Live proposal stream interrupted")
                pos = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(pos)
                    continue
                row = json.loads(line)
                status, param = route_command(row, node.get_clock().now().nanoseconds * 1e-9, args.profile)
                last_row = now()
                if param is not None:
                    send(1008, param)
                    moved = True
                log.write(
                    json.dumps(
                        dict(stamp_s=row["stamp_s"], route=row["route"], pose=row["pose"], command=param)
                    )
                    + "\n"
                )
                if param is None:
                    if status == "outside_field":
                        raise RuntimeError(status)
                    print(status, flush=True)
                    return
            raise RuntimeError("Trial time limit")
    finally:
        if moved and not takeover:
            for _ in range(2):
                send(1003)
                until = now() + 0.15
                while now() < until:
                    spin()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
