"""Read-only ROS 1/2 MID-360 and body-odometry capture. Run from the checkout."""

import argparse
from collections import deque
import json
import os
import sys
from contextlib import nullcontext
from threading import Lock
from time import perf_counter

from common.go2w_input_check import InputCheck
from common.go2w_mid360 import (
    body_from_odom_child,
    decode_cloud,
    field_frame,
    odometry,
    validate_inputs,
    validate_site,
)


class Collector:
    def __init__(self, site, output, clock):
        self.site, self.output, self.clock = site, output, clock
        self.max_age_s = None if site["cloud_format"] == "hesai_pointcloud2" else 0.30
        self.history, self.pending = deque(maxlen=512), deque()
        self.lock = Lock()
        self.last_cloud = None
        self.write(dict(kind="session", version=1, site=site))

    def write(self, record):
        self.output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        self.output.flush()

    def receive(self, kind, msg):
        with self.lock:
            now = self.clock()
            try:
                if kind == "odom":
                    sample = odometry(msg, self.site)
                    if self.history and sample[0] <= self.history[-1][0]:
                        raise ValueError("Out-of-order odometry")
                    self.history.append(sample)
                else:
                    arrival_s = self.clock()
                    decode_start = perf_counter()
                    xyz, times = decode_cloud(msg, self.site)
                    end = float(times.max())
                    if self.last_cloud is not None and end <= self.last_cloud:
                        raise ValueError("Out-of-order scan")
                    self.last_cloud = end
                    if len(self.pending) >= 3:
                        self.pending.popleft()
                        self.write(
                            dict(kind="drop", stamp_s=now, reason="Odometry unavailable for queued scan")
                        )
                    self.pending.append((xyz, times, end, arrival_s, perf_counter() - decode_start))
            except ValueError as error:
                self.write(dict(kind="drop", stamp_s=now, reason=str(error)))
                return
            released = []
            while self.pending and self.history:
                xyz, times, end, arrival_s, decode_s = self.pending[0]
                if (
                    end > self.history[-1][0] + self.site.get("odom_endpoint_tolerance_s", 0.0)
                    and (self.max_age_s is None or now - end <= self.max_age_s)
                ):
                    break
                self.pending.popleft()
                try:
                    started = perf_counter()
                    frame = field_frame(xyz, times, self.history, self.site, now, max_age_s=self.max_age_s)
                    ready = self.clock()
                    if self.max_age_s is not None and ready - frame["cloud_start_s"] > self.max_age_s:
                        raise ValueError("Cloud processing exceeded freshness budget")
                except ValueError as error:
                    self.write(dict(kind="drop", stamp_s=now, reason=str(error)))
                else:
                    released.append(
                        dict(
                            kind="frame",
                            cloud_received_s=arrival_s,
                            capture_ready_s=ready,
                            capture_compute_ms=1000 * (decode_s + perf_counter() - started),
                            **frame,
                        )
                    )
            for i, frame in enumerate(released):
                # A 5 Hz odometry update can release two 10 Hz scans at once.
                # Track both in order and propose once from the freshest one.
                self.write(dict(frame, policy_tick=i == len(released) - 1))


def site_report(site):
    require_field_limits = not site.get("trial_id")
    required = [
        "body_frame",
        "field_in_world_xy_yaw",
        "goal_field_xy_m",
        "obstacle_z_world_min_max_m",
        "self_body_xmin_xmax_ymin_ymax_m",
        "box_measurement_std_m",
    ]
    if require_field_limits:
        required.append("limits_field_xmin_xmax_ymin_ymax_m")
    if site.get("cloud_format") != "registered":
        required.append("body_from_cloud_xyz_xyzw")
    if (
        site.get("body_frame")
        and site.get("odom_child_frame") != site["body_frame"]
        and site.get("odom_child_from_cloud_xyz_xyzw") is None
    ):
        required.append("body_from_odom_child_xyz_xyzw")
    missing = [name for name in required if site.get(name) is None or site.get(name) == ""]
    try:
        validate_inputs(site)
        if missing:
            raise ValueError("Fill the missing site measurements")
        validate_site(site, require_field_limits=require_field_limits)
    except (KeyError, TypeError, ValueError) as error:
        return dict(site_valid=False, missing=missing, error=str(error))
    mount = (
        body_from_odom_child(site).tolist() if site["odom_child_frame"] != site["body_frame"] else None
    )
    return dict(
        site_valid=True,
        missing=[],
        body_from_odom_child_xyz_xyzw=mount,
        heading_std_if_unreported_rad=site["heading_std_if_unreported_rad"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", help="New capture JSONL path, or - for a live pipe")
    mode.add_argument(
        "--check-inputs",
        action="store_true",
        help="Inspect both sensor streams for 8 s before calibration",
    )
    mode.add_argument(
        "--check-site",
        action="store_true",
        help="Validate the site file offline and print the chassis mount",
    )
    use_ros2 = os.environ.get("ROS_VERSION") == "2"
    argv = sys.argv[1:]
    if use_ros2 and "--ros-args" in argv:
        argv = argv[: argv.index("--ros-args")]
    args = parser.parse_args(argv)
    with open(args.site, encoding="utf-8") as source:
        site = json.load(source)
    if args.check_site:
        report = site_report(site)
        print(json.dumps(report, allow_nan=False))
        return 0 if report["site_valid"] else 2
    (validate_inputs if args.check_inputs else validate_site)(site)
    if os.environ.get("ROS_VERSION") not in ("1", "2"):
        parser.error("Source the ROS environment on the capture computer first")
    from nav_msgs.msg import Odometry

    if site["cloud_format"] == "livox_custom":
        from livox_ros_driver2.msg import CustomMsg as Cloud
    else:
        from sensor_msgs.msg import PointCloud2 as Cloud

    def receiver(output, clock):
        return InputCheck(site, clock) if args.check_inputs else Collector(site, output, clock)

    if args.check_inputs or args.output == "-":
        destination = nullcontext(sys.stdout)
    else:
        destination = open(args.output, "x", encoding="utf-8")
    with destination as output:
        if use_ros2:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data

            ros_args = sys.argv[sys.argv.index("--ros-args") :] if "--ros-args" in sys.argv else []
            rclpy.init(args=[sys.argv[0], *ros_args])
            node = rclpy.create_node("go2w_mid360_capture")
            collector = receiver(output, lambda: node.get_clock().now().nanoseconds * 1e-9)
            node.create_subscription(
                Odometry,
                site["odom_topic"],
                lambda m: collector.receive("odom", m),
                qos_profile_sensor_data,
            )
            node.create_subscription(
                Cloud,
                site["cloud_topic"],
                lambda m: collector.receive("cloud", m),
                qos_profile_sensor_data,
            )
            try:
                if args.check_inputs:
                    until = perf_counter() + 8.0
                    while rclpy.ok() and perf_counter() < until:
                        rclpy.spin_once(node, timeout_sec=0.1)
                else:
                    rclpy.spin(node)
            finally:
                node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
        else:
            import rospy

            rospy.init_node("go2w_mid360_capture", argv=[sys.argv[0]])
            collector = receiver(output, rospy.get_time)
            rospy.Subscriber(
                site["odom_topic"], Odometry, lambda m: collector.receive("odom", m), queue_size=30
            )
            rospy.Subscriber(
                site["cloud_topic"],
                Cloud,
                lambda m: collector.receive("cloud", m),
                queue_size=2,
                buff_size=2**22,
            )
            if args.check_inputs:
                from time import sleep

                sleep(8.0)
            else:
                rospy.spin()
        if args.check_inputs:
            report = collector.summary()
            print(json.dumps(report, allow_nan=False))
            if not report["transport_ok"]:
                raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
