"""Publish KISS-ICP sensor odometry from current XT-16 scans."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import rclpy
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP
from nav_msgs.msg import Odometry
from pyquaternion import Quaternion
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2

from common.go2w_mid360 import body_from_odom_child, decode_cloud, rotate
from xt16_registration import OdometryFault, TimedRegistration, UnverifiedScan
from imu_ring import ImuRingReader, deskew_points_with_gyro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-capture", required=True, help="Fresh stationary session directory")
    parser.add_argument("--capture-fd", type=int, default=1, help="Dedicated output descriptor for sensor JSONL")
    parser.add_argument("--seconds", required=True, type=float, help="Collection window including stationary alignment")
    parser.add_argument("--policy-ready", type=Path, help="Wait for policy warmup before subscribing to the first live scan")
    parser.add_argument("--field-site", type=Path, help="Measured pilot geometry for this trial")
    parser.add_argument("--odom-stride", type=int, default=3, help="Point stride passed to KISS-ICP registration")
    parser.add_argument("--voxel-size", type=float, default=0.22, help="KISS-ICP local map voxel size in metres")
    parser.add_argument("--max-range", type=float, default=10.0, help="KISS-ICP maximum scan range in metres")
    parser.add_argument("--max-points-per-voxel", type=int, default=15, help="KISS-ICP voxel point cap")
    parser.add_argument("--max-iterations", type=int, default=25, help="KISS-ICP ICP iteration limit")
    parser.add_argument("--convergence-criterion", type=float, default=0.0005, help="KISS-ICP convergence threshold")
    parser.add_argument("--fixed-threshold", type=float, default=0.20, help="Fixed ICP threshold in metres (<=0 for adaptive)")
    parser.add_argument("--deskew", action="store_true", help="Enable KISS-ICP built-in constant-velocity deskew")
    parser.add_argument("--imu-ring", type=Path, help="Shared-memory IMU gyro ring buffer for rotational deskew")
    args = parser.parse_args()
    config = KISSConfig()
    config.data.min_range = 0.8
    config.data.max_range = args.max_range
    config.data.deskew = bool(args.deskew)
    config.mapping.voxel_size = args.voxel_size
    config.mapping.max_points_per_voxel = args.max_points_per_voxel
    config.registration.max_num_threads = 2
    config.registration.max_num_iterations = args.max_iterations
    config.registration.convergence_criterion = args.convergence_criterion
    if args.fixed_threshold > 0:
        config.adaptive_threshold.fixed_threshold = args.fixed_threshold
    estimator = KissICP(config)
    imu_reader = ImuRingReader(args.imu_ring) if args.imu_ring else None
    rclpy.init()
    node = rclpy.create_node("go2w_xt16_kiss_odometry")
    pub = node.create_publisher(Odometry, "/go2w_xt16/odometry", qos_profile_sensor_data)
    site = dict(cloud_frame="rslidar", cloud_format="hesai_pointcloud2")
    last_scan_end = 0.0
    from xt16_static_capture import StaticCapture
    capture = StaticCapture(args.static_capture, lambda: node.get_clock().now().nanoseconds * 1e-9,
                            os.fdopen(args.capture_fd, "w", buffering=1),
                            json.loads(args.field_site.read_text(encoding="utf-8")) if args.field_site else None)
    mount = body_from_odom_child(capture.site)
    body_origin = -rotate(mount[3:] * [-1., -1., -1., 1.], mount[:3])
    registration = TimedRegistration(estimator, np.r_[body_origin, 1.] if args.field_site else None)
    first_unverified_pair = None
    raw_directory = None
    if capture.site.get("doorway_observation") == "scan_floor_and_forward_turn":
        raw_directory = Path(args.static_capture) / "raw_scans"
        raw_directory.mkdir()
    stats = dict(affinity=sorted(os.sched_getaffinity(0)), subscription_depth=1, callbacks=0, drops_before_alignment=0,
                 first_cloud_s=None, last_cloud_s=None, max_scan_interval_s=0., scan_gaps=[], odometry_reviews=[])

    def drop(reason, *, terminal=False):
        if capture.aligned:
            capture.write_drop(reason, capture.clock(), terminal=terminal)
        else:
            stats["drops_before_alignment"] += 1
            print(reason, file=sys.stderr, flush=True)

    def receive(cloud):
        nonlocal last_scan_end, first_unverified_pair
        stats["callbacks"] += 1
        try:
            points, times = decode_cloud(cloud, site)
        except ValueError as error:
            drop(str(error))
            return
        start, end = float(times.min()), float(times.max())
        if raw_directory is not None:
            np.savez(raw_directory / ("%d.npz" % round(end * 1e9)), points=points, times=times)
        previous = stats["last_cloud_s"]
        if previous is None:
            stats["first_cloud_s"] = end
        else:
            gap = end - previous
            stats["max_scan_interval_s"] = max(stats["max_scan_interval_s"], gap)
            if gap > .15:  # The XT-16 scans at 10 Hz. Depth-one DDS can overwrite unread scans.
                stats["scan_gaps"].append(dict(end_s=end, interval_s=gap, inferred_missing=max(1, round(gap/.1)-1)))
        stats["last_cloud_s"] = end
        now = node.get_clock().now().nanoseconds * 1e-9
        if end <= last_scan_end or not 0.03 <= end - start <= 0.22 or not end <= now:
            drop("Future, incomplete or out-of-order XT-16 cloud")
            return
        last_scan_end = end
        odom_stride = max(1, args.odom_stride)
        try:
            pose = registration.register(points, times, start, end, stride=odom_stride)
        except UnverifiedScan as error:
            drop(str(error))
            if capture.aligned and first_unverified_pair is None:
                first_unverified_pair = registration.previous_scan, (points, times)
            return
        except OdometryFault as error:
            drop(str(error), terminal=True)
            previous_scan = registration.previous_scan
            if previous_scan is not None:
                np.savez(Path(args.static_capture) / "odometry_fault_scans.npz",
                         previous_points=previous_scan[0], previous_times=previous_scan[1],
                         rejected_points=points, rejected_times=times)
            raise
        if registration.last_review is not None:
            stats["odometry_reviews"].append(registration.last_review)
            print(json.dumps(registration.last_review), file=sys.stderr, flush=True)
        msg = Odometry()
        msg.header.frame_id = "xt16_odom"
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(round(end * 1e9), 10**9)
        msg.child_frame_id = site["cloud_frame"]
        p = msg.pose.pose.position
        p.x, p.y, p.z = map(float, pose[:3, 3])
        q = msg.pose.pose.orientation
        q.w, q.x, q.y, q.z = map(float, Quaternion(matrix=pose[:3, :3]).elements)
        pub.publish(msg)
        capture.receive(msg, points, times)

    if args.policy_ready:
        deadline = monotonic() + 60
        while not args.policy_ready.is_file():
            if monotonic() >= deadline:
                raise RuntimeError("Shadow did not signal successful warmup")
            sleep(.05)
    qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(PointCloud2, "/rslidar_points", receive, qos)
    try:
        until = monotonic() + args.seconds
        while rclpy.ok() and monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not capture.aligned:
            raise RuntimeError("No stationary site alignment during the acquisition window")
    finally:
        capture.save_box_event()
        if first_unverified_pair is not None:
            previous, rejected = first_unverified_pair
            np.savez(Path(args.static_capture) / "first_unverified_scans.npz",
                     previous_points=previous[0], previous_times=previous[1],
                     rejected_points=rejected[0], rejected_times=rejected[1])
        (Path(args.static_capture) / "input_summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
