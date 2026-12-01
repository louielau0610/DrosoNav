"""Synthetic ROS-shaped messages; no robot or ROS graph required."""

import io
import json
from itertools import islice
from pathlib import Path
import unittest
from types import SimpleNamespace as NS

import numpy as np

from common.go2w_capture import Collector, site_report
from common.go2w_input_check import InputCheck
from common.go2w_mid360 import body_from_odom_child, decode_cloud, odometry, rotate, validate_site
from channel_competition.go2w_shadow import Go2WShadow, replay


def quat(yaw):
    return np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])


def header(t, frame):
    ns = round(t * 1e9)
    return NS(frame_id=frame, stamp=NS(sec=ns // 10**9, nanosec=ns % 10**9))


def body(t):
    return np.array([0.5 * (t - 10), 0.0, 0.4]), quat((t - 10) * 0.9)


def odom_message(t):
    p, q = body(t)
    return NS(
        header=header(t, "odom"),
        child_frame_id="base",
        pose=NS(
            pose=NS(position=NS(x=p[0], y=p[1], z=p[2]), orientation=NS(**dict(zip("xyzw", q)))),
            covariance=[0.0] * 35 + [0.01],
        ),
        twist=NS(twist=NS(linear=NS(x=0.5), angular=NS(z=0.9))),
    )


def site():
    return dict(
        odom_topic="/example/odom",
        cloud_topic="/example/lidar",
        body_frame="base",
        world_frame="odom",
        odom_child_frame="base",
        body_from_odom_child_xyz_xyzw=None,
        twist_source="odometry",
        cloud_frame="laser",
        cloud_format="livox_custom",
        body_from_cloud_xyz_xyzw=[0.18, 0, 0.12, *quat(0.35)],
        field_in_world_xy_yaw=[0.4, -0.2, np.pi / 2],
        goal_field_xy_m=[4.0, 0.0],
        limits_field_xmin_xmax_ymin_ymax_m=[-3.0, 5.0, -4.0, 4.0],
        obstacle_z_world_min_max_m=[0.1, 0.7],
        self_body_xmin_xmax_ymin_ymax_m=[-0.4, 0.4, -0.25, 0.25],
        box_measurement_std_m=0.07,
        heading_std_if_unreported_rad=None,
    )


def scan(t, settings):
    mount = np.array(settings["body_from_cloud_xyz_xyzw"])
    points = []
    for j, (y, offset) in enumerate(zip(np.linspace(-0.49, 0.49, 43), np.linspace(0, 0.08, 43))):
        p, q = body(t + offset)
        world = [2.25, y, 0.45] if j > 1 else ([2.25, y, 0.0] if j == 0 else p)
        b = rotate(q * [-1, -1, -1, 1], world - p)
        xyz = rotate(mount[3:] * [-1, -1, -1, 1], b - mount[:3])
        points.append(NS(x=xyz[0], y=xyz[1], z=xyz[2], offset_time=round(offset * 1e9)))
    return NS(header=header(t, "laser"), timebase=round(t * 1e9), points=points)


class Mid360Tests(unittest.TestCase):
    def test_doorway_merge_preserves_jamb_and_reports_a_separate_obstacle(self):
        settings = dict(site(), scenario="shifted_doorway", region_far_edge_m=2.3, door_clear_width_m=1.)
        weight = Path(__file__).resolve().parents[1] / "channel_competition/models/flynav_core/flynav_core_s101.pt"
        shadow = Go2WShadow(settings, "field-flynav-core", checkpoint=weight)
        right, left = [dict(center=[2., y], half_size=[.3,.3], yaw=0.) for y in (-.8,.8)]
        enlarged = dict(center=[2.,.5], half_size=[.35,.85], yaw=0.)
        middle = dict(center=[1.9,0.], half_size=[.12,.15], yaw=0.)
        shadow.route.locate([right, left])
        def update(step, boxes):
            shadow.update_tracks(boxes, step)
            return shadow.tracks.tracks
        tracks = update(0, [right, left])
        left_id = next(i for i,t in tracks.items() if t["jamb"] == 1)
        tracks = update(5, [right, enlarged, middle])
        merge_id = next(i for i,t in tracks.items() if t["covered"])
        middle_id = next(i for i,t in tracks.items() if np.allclose(t["x"][:2], middle["center"]))
        np.testing.assert_allclose(tracks[merge_id]["half_size"], enlarged["half_size"])
        np.testing.assert_allclose(tracks[left_id]["half_size"], left["half_size"])
        self.assertIn(merge_id, update(10, [right, left, middle]))
        self.assertNotIn(merge_id, update(15, [right, left, middle]))
        self.assertIn(middle_id, tracks)
        self.assertEqual(tracks[left_id]["step"], 15)
        update(20, [right, enlarged])
        tracks = update(25, [right, enlarged])
        confirmed = next(i for i,t in tracks.items() if t["covered"])
        update(30, [right, left])
        self.assertIn(confirmed, update(35, [right, left]))

    def test_hesai_cloud_timestamps_are_absolute_seconds(self):
        settings = dict(site(), cloud_format="hesai_pointcloud2")
        validate_site(settings)
        points = np.array([(1., 2., 3., 10.), (2., 3., 4., 10.08)],
                          dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("timestamp", "<f8")])
        fields = [NS(name=name, offset=points.dtype.fields[name][1],
                     datatype=8 if name == "timestamp" else 7) for name in points.dtype.names]
        msg = NS(header=header(10., "laser"), fields=fields, is_bigendian=False,
                 height=1, width=2, point_step=20, row_step=40, data=points.tobytes())
        xyz, times = decode_cloud(msg, settings)
        np.testing.assert_allclose(xyz, [[1, 2, 3], [2, 3, 4]])
        np.testing.assert_allclose(times, [10., 10.08])
        with self.assertRaisesRegex(ValueError, "scan stamps"):
            decode_cloud(msg, dict(settings, cloud_format="livox_pointcloud2"))

    def test_flynav_core_drive_maps_signed_outputs_and_accepts_both_route_finishes(self):
        from common.go2w_route_drive import route_command

        row = dict(kind="proposal", profile="field-flynav-core", box_motion="edges",
                   cloud_start_s=10., forward_mps=-0.12, yaw_rate_rps=0.43,
                   route={"status": "returning"})
        with self.assertRaises(ValueError):
            route_command(row, 10.1)
        self.assertEqual(route_command(row, 10.3103, row["profile"]),
                         ("returning", dict(x=-0.12, y=0., z=0.43)))
        with self.assertRaisesRegex(ValueError, "acquisition time"):
            route_command(row, 9.9, row["profile"])
        for status in ("passed", "rejoined"):
            row["route"]["status"] = status
            self.assertEqual(route_command(row, 10.1, row["profile"]), (status, None))

    def test_region_reference_tracks_lateral_offset_until_the_rear_clears(self):
        # Along this course the finish coordinate is field y, lateral offset is field x.
        shadow = Go2WShadow(
            dict(site(), goal_field_xy_m=[0.0, 3.5], region_far_edge_m=2.5), "field-v37-region"
        )
        route = shadow.route
        for x in (-0.8, 0.8):
            target, status = route.update([], [x, 2.8, np.pi / 2], 1.0)
            np.testing.assert_allclose(target, [x, 3.5])
            self.assertEqual(status["status"], "approach")
            self.assertEqual(route.update([], [x, 3.0, np.pi / 2], 2.0)[1]["status"], "passed")
        self.assertEqual(route.update([], [4.9, 3.0, 0], 2.0)[1]["status"], "outside_field")
        close = type(route)(dict(site(), goal_field_xy_m=[3.0, 0.0], region_far_edge_m=2.8))
        target, _ = close.update([], [2.9, 0.4, 0.0], 0.0)
        self.assertGreater(target[0] - 0.4, 2.8)

    def test_region_consumer_accepts_only_its_armed_profile_and_stops_at_the_finish(self):
        from common.go2w_route_drive import route_command

        row = dict(kind="proposal", profile="field-v37-region", box_motion="edges",
                   cloud_start_s=10.0, forward_mps=-0.1, yaw_rate_rps=0.3, route={"status": "approach"})
        with self.assertRaises(ValueError):
            route_command(row, 10.1)
        self.assertEqual(route_command(row, 10.1, "field-v37-region")[1], dict(x=-0.1, y=0.0, z=0.3))
        row["route"]["status"] = "passed"
        self.assertEqual(route_command(row, 10.1, "field-v37-region"), ("passed", None))

    def test_region_motor_readout_reflects_steering_and_ignores_slot_order(self):
        import torch

        settings = dict(site(), goal_field_xy_m=[4.7, 0.0], region_far_edge_m=4.2)
        readout = Go2WShadow(settings, "field-v37-region").navigator.region_readout
        pose = torch.tensor([[4.32, 0.4, 0.8]])
        ego = torch.zeros(1, 13)
        ego[:, 2], ego[:, 3] = pose[:, 2].sin(), pose[:, 2].cos()
        ego[:, 4:8] = torch.tensor([[0.2, 0.3, 0.1, -0.2]])
        objects = torch.zeros(1, 8, 13)
        objects[0, 0, [0, 1, 7, 8, 9, 11]] = torch.tensor([0.17, -0.15, 1.0, 0.15, 0.3, 1.0])
        native = torch.tensor([[0.3, -0.15]])
        with torch.no_grad():
            actual = readout(pose, ego, objects, native)
            pose[:, 1:] *= -1
            ego[:, [2, 5, 7]] *= -1
            objects[..., [1, 10]] *= -1
            reflection = torch.tensor([1.0, -1.0])
            reflected = readout(pose, ego, objects.flip(1), native * reflection)
        torch.testing.assert_close(reflected, actual * reflection)

    def test_site_report_keeps_missing_field_measurements_visible(self):
        profile = Path(__file__).resolve().parents[1] / "common" / "go2w_orin_mid360.json"
        settings = json.loads(profile.read_text(encoding="utf-8"))
        incomplete = site_report(settings)
        self.assertFalse(incomplete["site_valid"])
        self.assertEqual(len(incomplete["missing"]), 8)
        self.assertIn("body_from_cloud_xyz_xyzw", incomplete["missing"])
        for name in incomplete["missing"]:
            settings[name] = site()[name]
        complete = site_report(settings)
        self.assertTrue(complete["site_valid"])
        np.testing.assert_allclose(
            complete["body_from_odom_child_xyz_xyzw"], body_from_odom_child(settings)
        )
        settings["body_from_cloud_xyz_xyzw"][-1] = 0.0
        self.assertFalse(site_report(settings)["site_valid"])

    def test_orin_wire_and_batched_odometry(self):
        settings = dict(
            site(),
            cloud_format="livox_pointcloud2",
            point_time_field="offset_time",
            max_odom_gap_s=0.25,
            odom_endpoint_tolerance_s=0.00005,
        )
        dtype = np.dtype(
            dict(
                names=["x", "y", "z", "offset_time"],
                formats=["<f4", "<f4", "<f4", "<u4"],
                offsets=[0, 4, 8, 18],
                itemsize=22,
            )
        )
        data = np.zeros(5, dtype)
        data["x"], data["y"], data["z"] = 1.0, np.linspace(-0.24, 0.24, 5), 0.1
        data["offset_time"] = np.linspace(0, 100010000, 5).astype("uint32")
        msg = NS(
            fields=[
                NS(name=n, offset=dtype.fields[n][1], datatype=6 if n == "offset_time" else 7)
                for n in dtype.names
            ],
            width=5,
            height=1,
            point_step=22,
            row_step=110,
            is_bigendian=False,
            data=data.tobytes(),
        )
        output = io.StringIO()
        now = 10.0
        collector = Collector(settings, output, lambda: now)
        check = InputCheck(settings, lambda: now)
        for kind, t, now in [
            ("odom", 10.0, 10.04),
            ("cloud", 10.0, 10.101),
            ("cloud", 10.1, 10.201),
            ("odom", 10.2, 10.24),
        ]:
            if kind == "cloud":
                msg.header = header(t, "laser")
                item = msg
            else:
                item = odom_message(t)
            collector.receive(kind, item)
            check.receive(kind, item)
        rows = [json.loads(line) for line in output.getvalue().splitlines()][1:]
        self.assertEqual([r["policy_tick"] for r in rows], [False, True])
        self.assertAlmostEqual(rows[-1]["cloud_s"], 10.20001)
        report = check.summary()
        self.assertTrue(report["transport_ok"])
        self.assertEqual(report["paired_scans"], 2)
        self.assertAlmostEqual(report["max_odom_gap_s"], 0.20)
        self.assertAlmostEqual(report["max_paired_scan_age_s"], 0.24)
        self.assertAlmostEqual(report["arrival_age_range_s"]["cloud"][0], 0.101)
        shadow = Go2WShadow(settings, "field-v37", 0)
        self.assertIsNone(shadow.frame(rows[0]))
        self.assertIsNotNone(shadow.frame(rows[1]))
        # An actual 1 ms overshoot must wait for more odometry.
        check.clouds = [(10.1, 10.201, 10.205, 5)]
        self.assertEqual(check.summary()["paired_scans"], 0)
        self.assertFalse(InputCheck(settings, lambda: now).summary()["transport_ok"])
        now = 9.0
        future = InputCheck(settings, lambda: now)
        future.receive("odom", odom_message(10.0))
        report = future.summary()
        self.assertFalse(report["transport_ok"])
        self.assertEqual(report["arrival_age_range_s"]["odom"], [-1.0, -1.0])

    def test_mount_composition_from_lidar_measurement_and_lio_calibration(self):
        settings = dict(
            site(),
            twist_source="pose_difference",
            odom_child_frame="laser",
            body_from_cloud_xyz_xyzw=[0.2, 0.1, 0.5, *quat(0.6)],
            odom_child_from_cloud_xyz_xyzw=[-0.011, -0.02329, 0.04412, *quat(0.2)],
        )
        validate_site(settings)
        b_i = body_from_odom_child(settings)
        p_l = np.array([0.7, -0.2, 0.3])
        p_i = rotate(quat(0.2), p_l) + [-0.011, -0.02329, 0.04412]
        np.testing.assert_allclose(
            rotate(b_i[3:], p_i) + b_i[:3], rotate(quat(0.6), p_l) + [0.2, 0.1, 0.5]
        )

    def test_deskew_field_alignment_and_frozen_replay(self):
        settings = site()
        validate_site(settings)
        output = io.StringIO()
        now = 10.0
        collector = Collector(settings, output, lambda: now)
        for tick in range(32):
            now = 10 + tick * 0.02
            collector.receive("odom", odom_message(now))
            if tick % 5 == 4:
                collector.receive("cloud", scan(now - 0.08, settings))
        rows = [json.loads(line) for line in output.getvalue().splitlines()][1:]
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row["kind"], "frame")
            self.assertEqual(row["retained_points"], 41)
            self.assertEqual(len(row["boxes"]), 1)
            box = row["boxes"][0]
            np.testing.assert_allclose(box["center"], [0.2, -1.85], atol=0.065)
            np.testing.assert_allclose(box["half_size"], [0.5, 0.05], atol=0.055)
            self.assertLess(abs(np.sin(box["yaw"])), 0.03)
        predictions = io.StringIO()
        stats = replay(io.StringIO(output.getvalue()), predictions, "field-v37", 7)
        results = [json.loads(line) for line in predictions.getvalue().splitlines()][1:]
        self.assertEqual(stats, dict(frames=6, proposals=6, drops=0))
        self.assertEqual(len(results[0]["ego"]), 13)
        self.assertEqual(np.shape(results[0]["objects"]), (8, 13))
        self.assertEqual(results[-1]["slot_ids"], [1])
        np.testing.assert_allclose(results[-1]["objects"][0][2:4], [0.0, 0.0], atol=0.04)
        np.testing.assert_allclose(
            results[1]["ego"][6:8],
            [results[0]["forward_mps"] / 0.75, results[0]["yaw_rate_rps"] / 1.1],
            atol=1e-6,
        )

    def test_temporary_pose_loss_does_not_emit_a_pilot_command_or_end_the_stream(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "channel_competition/models/flynav_core/flynav_core_s101.pt"
        with (root / "deployment/first_trial/frames.jsonl").open() as stream:
            header = next(stream)
            frames = list(islice((line for line in stream if json.loads(line).get("kind") == "frame"), 4))
        skipped = json.dumps(dict(kind="drop", recoverable=True, reason="unverified scan")) + "\n"
        fatal = json.dumps(dict(kind="drop", reason="nonfinite odometry")) + "\n"
        def run(records):
            output = io.StringIO()
            replay(iter([header, *records]), output, "field-flynav-core", 0, checkpoint)
            return [json.loads(line) for line in output.getvalue().splitlines()][1:]
        baseline = run(frames)
        self.assertGreater(len(baseline), 1)
        actual = run([frames[0], skipped, *frames[1:], fatal])
        self.assertEqual(actual[-1]["reason"], "nonfinite odometry")
        commands = lambda rows: [(r["stamp_s"], r["forward_mps"], r["yaw_rate_rps"]) for r in rows]
        self.assertEqual(commands(actual[:-1]), commands(baseline))

    def test_pointcloud2_absolute_ns_padding_and_invalid_time(self):
        settings = dict(site(), cloud_format="livox_pointcloud2")
        dtype = np.dtype(
            dict(
                names=["x", "y", "z", "timestamp"],
                formats=[">f4", ">f4", ">f4", ">f8"],
                offsets=[0, 4, 8, 16],
                itemsize=24,
            )
        )
        buf = bytearray(2 * 30)
        data = np.ndarray((2, 1), dtype, buffer=buf, strides=(30, 24))
        data["x"] = 2.5
        data["timestamp"][:, 0] = [10e9, 10.1e9]
        msg = NS(
            header=header(10.0, "laser"),
            fields=[
                NS(name=n, offset=dtype.fields[n][1], datatype=8 if n == "timestamp" else 7)
                for n in dtype.names
            ],
            width=1,
            height=2,
            point_step=24,
            row_step=30,
            is_bigendian=True,
            data=buf,
        )
        xyz, times = decode_cloud(msg, settings)
        np.testing.assert_allclose(xyz[:, 0], 2.5)
        np.testing.assert_allclose(times, [10.0, 10.1])
        data["timestamp"][:, 0] = [0.0, 0.1]
        with self.assertRaisesRegex(ValueError, "stamps"):
            decode_cloud(msg, settings)

    def test_child_pose_conversion_velocity_and_missing_covariance(self):
        from common.go2w_mid360 import field_frame

        settings = dict(
            site(),
            twist_source="pose_difference",
            odom_child_frame="imu",
            body_from_odom_child_xyz_xyzw=[0.3, 0.0, 0.0, *quat(0.4)],
        )
        validate_site(settings)
        history = []
        for t in np.linspace(10.0, 10.1, 6):
            message = odom_message(t)
            message.child_frame_id = "imu"
            p, q = body(t)
            child = p + rotate(q, np.array([0.3, 0.0, 0.0]))
            message.pose.pose.position = NS(**dict(zip("xyz", child)))
            message.pose.pose.orientation = NS(**dict(zip("xyzw", quat((t - 10) * 0.9 + 0.4))))
            sample = odometry(message, settings)
            np.testing.assert_allclose(sample[1], p, atol=1e-8)
            np.testing.assert_allclose(sample[2], q, atol=1e-8)
            history.append(sample)
        xyz, times = decode_cloud(scan(10.0, settings), settings)
        frame = field_frame(xyz, times, history, settings, 10.1)
        np.testing.assert_allclose(frame["twist"], [0.5, 0.9], atol=0.003)
        message.pose.covariance[35] = 0.0
        with self.assertRaisesRegex(ValueError, "variance"):
            odometry(message, settings)
        with self.assertRaisesRegex(ValueError, "Stale"):
            field_frame(xyz, times, history, settings, 12.0)
        delayed = field_frame(xyz, times, history, settings, 10.3103, max_age_s=None)
        np.testing.assert_allclose(delayed["pose"], frame["pose"])

    def test_visible_edge_motion_and_reacquisition(self):
        shadow = Go2WShadow(site(), "field-v37", 0)

        def observe(step, center, half):
            shadow.update_tracks([dict(center=center, half_size=half, yaw=np.pi / 2)], step)
            return shadow.tracks.tracks[1]["observed_velocity"]

        # The lower y edge stays fixed as the visible box grows. The whole box moves along x.
        for i in range(4):
            velocity = observe(5 * i, [1.0 + 0.04 * i, 0.03 * i], [0.20 + 0.03 * i, 0.1])
        np.testing.assert_allclose(velocity, [0.4, 0.0], atol=1e-8)
        shadow.update_tracks([], 20)
        for i in range(3):
            velocity = observe(25 + 5 * i, [1.16, 0.09 - 0.04 * i], [0.29, 0.1])
            np.testing.assert_allclose(velocity, [0.0, -0.4 if i == 2 else 0.0], atol=1e-8)

    def test_v37_must_clear_box_and_hold_route_heading_before_stop(self):
        from channel_competition.go2w_route import SingleObstacleRoute
        from common.go2w_route_drive import route_command

        settings = dict(
            site(), goal_field_xy_m=[0.0, 4.0], limits_field_xmin_xmax_ymin_ymax_m=[-3.0, 3.0, -2.0, 6.0]
        )
        route = SingleObstacleRoute(settings)
        box = dict(center=[0.0, 1.65], half_size=[0.35, 0.05], yaw=0.0)

        def check(x, y, angle, stamp):
            _, info = route.update([box], [x, y, np.pi / 2 + angle], stamp)
            row = dict(
                kind="proposal",
                profile="field-v37",
                box_motion="edges",
                route=info,
                cloud_start_s=stamp - 0.15,
                forward_mps=0.25,
                yaw_rate_rps=-0.2,
            )
            return route_command(row, stamp)

        self.assertEqual(check(0.0, 0.0, 0.0, 1.0)[0], "approach")
        self.assertEqual(check(0.8, 2.5, -0.4, 2.0)[0], "returning")
        self.assertEqual(check(0.0, 3.0, -0.5, 3.0)[0], "returning")
        self.assertEqual(check(0.03, 3.3, 0.02, 3.2)[1]["x"], 0.25)
        self.assertEqual(check(0.03, 3.4, 0.02, 3.6), ("rejoined", None))

    def test_return_reference_stays_ahead_at_original_marker(self):
        from channel_competition.go2w_route import SingleObstacleRoute

        settings = dict(site(), goal_field_xy_m=[4.0, 0.0],
                        limits_field_xmin_xmax_ymin_ymax_m=[-2.0, 6.0, -2.55, 2.55])
        route = SingleObstacleRoute(settings)
        box = dict(center=[1.81, 0.0], half_size=[0.20, 0.35], yaw=0.0)
        route.update([box], [0.0, 0.0, 0.0], 0.0)
        poses = [[3.97, 0.37, np.deg2rad(-24.2)], [3.97, -0.37, np.deg2rad(24.2)]]
        for angle in np.deg2rad([-36., -24.2, 24.2, 36.]):
            poses.append([4.0, -route.lookahead * np.sin(angle), angle])
        for pose in poses:
            target, info = route.update([], pose, 1.0)
            self.assertEqual(info["status"], "returning")
            self.assertAlmostEqual(target[0] - pose[0], route.lookahead)

    def test_empty_scan_differs_from_occlusion_and_stream_loss(self):
        settings = site()
        empty = NS(header=header(10.0, "laser"), timebase=10**10, points=[])
        with self.assertRaisesRegex(ValueError, "Empty"):
            decode_cloud(empty, settings)
        shadow = Go2WShadow(settings, "field-v37", 0)
        for i in range(19):
            t = 10 + i * 0.1
            boxes = [dict(center=[1.0 + i * 0.05, 0.0], half_size=[0.3, 0.1], yaw=0.0)] if i < 6 else []
            frame = dict(
                stamp_s=t,
                odom_s=t,
                cloud_start_s=t - 0.08,
                cloud_s=t,
                pose=[0.0, 0.0, 0.0],
                twist=[0.0, 0.0],
                yaw_variance=0.01,
                points=100,
                retained_points=10 if boxes else 0,
                boxes=boxes,
            )
            row = shadow.frame(frame)
            if i == 5:
                self.assertGreater(row["objects"][0][2], 0.15)
            if i == 6:
                self.assertAlmostEqual(row["objects"][0][5], 0.05)
        self.assertEqual(row["slot_ids"], [])
        with self.assertRaisesRegex(ValueError, "interrupted"):
            shadow.frame(dict(frame, stamp_s=15.0, odom_s=15.0, cloud_start_s=15.0, cloud_s=15.0))

    def test_registered_scan_uses_world_points_once(self):
        from common.go2w_mid360 import field_frame

        settings = dict(
            site(), cloud_format="registered", cloud_frame="odom", body_from_cloud_xyz_xyzw=None
        )
        validate_site(settings)
        xyz = np.array([[2.25, y, 0.45] for y in np.linspace(-0.49, 0.49, 30)], dtype="<f4")
        msg = NS(
            header=header(10.18, "odom"),
            fields=[NS(name=n, offset=4 * i, datatype=7) for i, n in enumerate("xyz")],
            width=len(xyz),
            height=1,
            point_step=12,
            row_step=xyz.nbytes,
            is_bigendian=False,
            data=xyz.tobytes(),
        )
        points, times = decode_cloud(msg, settings)
        history = [odometry(odom_message(t), settings) for t in (10.12, 10.16, 10.20)]
        frame = field_frame(points, times, history, settings, 10.20)
        np.testing.assert_allclose(frame["boxes"][0]["center"], [0.2, -1.85], atol=0.055)


if __name__ == "__main__":
    unittest.main()
