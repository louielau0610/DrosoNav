"""Offline checks for formal accounting, site provenance and recorded field feedback."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from channel_competition.go2w_doorway import DoorwayRoute
from common.go2w_mid360 import boxes_from_xy, obstacle_height_mask
from common.go2w_route_drive import check_pilot_header, feedback_record, route_command, stream_is_current
from workstation.go2w_pilot.trial_ledger import begin, finish, ledger
from workstation.go2w_pilot.xt16_static_capture import StaticCapture, fit_floor_plane, pilot_geometry


class PilotTests(unittest.TestCase):
    def test_first_enlarged_return_archives_the_adjacent_raw_scans(self):
        with TemporaryDirectory() as tmp:
            site = dict(scenario="shifted_doorway", trial_id=Path(tmp).name, measurement_source="fixture",
                        mount_source="fixture", region_far_edge_m=2.3, door_clear_width_m=1.,
                        goal_field_xy_m=[4.,0.], self_body_xmin_xmax_ymin_ymax_m=[-.35,.36,-.22,.23],
                        body_from_cloud_xyz_xyzw=[0.,0.,0.,0.,0.,0.,1.])
            capture = StaticCapture(tmp, None, None, site)
            right, left = [dict(center=[2.,y], half_size=[.3,.3], yaw=0.) for y in (-.8,.8)]
            enlarged = dict(center=[2.,.6], half_size=[.31,.9], yaw=0.)
            for t, boxes in enumerate(([right,left], [right,enlarged], [right,left]), 1):
                capture.history = [(float(t), np.zeros(3), np.array([0.,0.,0.,1.]), None, .01)]
                capture.record_box_event(dict(stamp_s=t, boxes=boxes), np.full((2,3),t), np.array([t-.1,t]))
            with np.load(Path(tmp)/"first_doorway_box_growth.npz") as saved:
                for t, label in enumerate(("previous", "event", "next"), 1):
                    np.testing.assert_array_equal(saved[label+"_points"], np.full((2,3),t))
                    np.testing.assert_array_equal(saved[label+"_times"], [t-.1,t])
                    self.assertEqual(saved[label+"_poses"][0,0], t)
            self.assertIsNone(capture.box_event_route)

    def test_crossing_requires_the_whole_footprint_to_use_the_opening(self):
        site = dict(goal_field_xy_m=[4., 0.], region_far_edge_m=2.3, door_clear_width_m=1.,
                    self_body_xmin_xmax_ymin_ymax_m=[-.35,.36,-.22,.23])
        boxes = [dict(center=[2., y], half_size=[.3,.3], yaw=0.) for y in (-.8,.8)]
        def path(samples):
            route = DoorwayRoute(site)
            return [route.update(boxes, [x, y, 0.], i)[1]["status"] for i,(x,y) in enumerate(samples)]
        self.assertEqual(path([(0,0), (2,0), (2.4,0), (2.7,0)]), ["approach"]*3 + ["passed"])
        for offset in (.35, -.35, 2.):
            self.assertEqual(path([(0,offset), (3,offset), (3,0)])[-1], "approach")
        self.assertEqual(path([(0,2), (3,2), (0,2), (0,0), (3,0)])[-1], "passed")
        self.assertEqual(path([(3,0)])[0], "approach")

    def test_open_space_preserves_signed_command_from_older_proposal(self):
        row = dict(kind="proposal", profile="field-flynav-core", box_motion="edges", cloud_start_s=9.,
                   route={"status":"outside_field"}, forward_mps=-.12, yaw_rate_rps=.4)
        self.assertEqual(route_command(row, 9.1, row["profile"]), ("approach",dict(x=-.12,y=0.,z=.4)))

    def test_l_shaped_returns_fit_the_box_faces(self):
        samples = np.linspace(0, .6, 90)
        points = np.vstack((np.column_stack((samples, samples*0)), np.column_stack((samples*0,samples))))
        c,s = np.cos(.28),np.sin(.28)
        rotation = np.array([[c,s],[-s,c]])
        box, = boxes_from_xy(points @ rotation + [2.,-.6], fit_faces=True)
        np.testing.assert_allclose(box["center"], [.3,.3] @ rotation + [2.,-.6], atol=.035)
        np.testing.assert_allclose(box["half_size"], [.3,.3], atol=.035)

    def test_sloped_floor_does_not_merge_with_obstacles(self):
        x, y = np.meshgrid(np.linspace(-4, 4, 65), np.linspace(-3, 3, 61))
        floor = np.column_stack((x.ravel(), y.ravel(), (.02*x + .01*y - .55).ravel()))
        raised = floor[::13] + [0., 0., .11]
        points = np.vstack((floor, raised))
        a, b, c = fit_floor_plane(points)
        site = dict(ground_slope_world_xy=[a, b], obstacle_z_world_min_max_m=[c+.07, c+1.35])
        np.testing.assert_array_equal(obstacle_height_mask(points, site), np.arange(len(points)) >= len(floor))

    def test_live_stream_accepts_d06_gap_and_expires_after_one_second(self):
        start = 10.0
        profile = "field-flynav-core"
        self.assertTrue(stream_is_current(start + 0.3072, start, profile))
        self.assertTrue(stream_is_current(start + 0.400288256, start, profile))
        self.assertTrue(stream_is_current(start + 0.609258, start, profile))
        self.assertTrue(stream_is_current(start + 1.000, start, profile))
        self.assertFalse(stream_is_current(start + 1.001, start, profile))
        self.assertFalse(stream_is_current(start - 0.001, start, profile))
        self.assertFalse(stream_is_current(start + 0.3072, start, "field-v37"))

    def test_pending_and_failed_starts_stay_in_sequence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(scenarios=[dict(scenario="shifted_doorway",trial_ids=["S1_01","S1_02"])])
            (root/"protocol.json").write_text(json.dumps(plan))
            for trial in plan["scenarios"][0]["trial_ids"]:
                d = root/"shifted_doorway"/trial
                d.mkdir(parents=True)
                (d/"site.json").write_text(json.dumps(dict(trial_id=trial,scenario="shifted_doorway")))
                for name in ("capture.jsonl","proposals.jsonl"):
                    (d/name).write_text('{}\n')
            begin(root,"S1_01","offline test")
            with self.assertRaises(ValueError):
                begin(root,"S1_02","offline test")
            finish(root,"S1_01","sensor_drop","test stream stopped before first command","not_pressed")
            begin(root,"S1_02","offline test")
            record = ledger(root)
            self.assertEqual((record["total_started"],record["pending_adjudication"]),(2,1))
            self.assertEqual(record["trials"][0]["outcome"]["outcome"],"sensor_drop")

    def test_measured_geometry_and_live_session_match(self):
        measured = dict(trial_id="S1_01",scenario="shifted_doorway",measurement_source="test fixture",mount_source="test fixture",
                        region_far_edge_m=2., door_clear_width_m=1.,goal_field_xy_m=[3.,0.],
                        limits_field_xmin_xmax_ymin_ymax_m=[-1.,4.,-2.,2.],self_body_xmin_xmax_ymin_ymax_m=[-.5,.5,-.3,.3],
                        body_from_cloud_xyz_xyzw=[.1,0,.2,0,0,0,1])
        site = pilot_geometry(measured,"S1_01")
        header = dict(site=deepcopy(site),kind="shadow_session",profile="field-flynav-core",checkpoint="flynav_core_v2_s101.pt",
                      intent_seed=0,runtime_backend="torchscript",stamp_source="proposal_ready_realtime",warmup_ticks=8)
        with self.assertRaisesRegex(ValueError, "doorway planner"):
            check_pilot_header(header,"S1_01",site)
        header["route_mode"] = "doorway"
        self.assertNotIn("limits_field_xmin_xmax_ymin_ymax_m", site)
        check_pilot_header(header,"S1_01",site)
        header["site"]["region_far_edge_m"] += .1
        with self.assertRaises(ValueError):
            check_pilot_header(header,"S1_01",site)

    def test_feedback_measurements_are_timestamped_separately(self):
        message = SimpleNamespace(velocity=[.3,0.,0.],yaw_speed=-.1,mode=3,error_code=0)
        sample = feedback_record((1.,message),(1.125,[1,2,3,4]),1.25)
        self.assertEqual((sample["sport_age_s"],sample["wheel_age_s"]),(.25,.125))
        self.assertEqual(sample["wheel_dq_rad_s"],[1.,2.,3.,4.])
        self.assertEqual(sample["measured_velocity_mps"],[.3,0.,0.])
