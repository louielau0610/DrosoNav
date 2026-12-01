"""Align a diagnostic field while stationary and record full XT-16 observations."""
from collections import deque
import json
from time import perf_counter
from pathlib import Path

import numpy as np

from common.go2w_mid360 import field_frame, odometry, rotate, validate_site, yaw_angle


OBSTACLE_HEIGHT_M = (.07, 1.35)
DOORWAY_REFIT = "scan_floor_and_forward_turn"


def fit_floor_plane(world):
    """Fit z = ax + by + c to ground returns in the stationary alignment annulus."""
    z = world[:, 2]
    hist, edges = np.histogram(z, bins=np.arange(-1.1, -.25, .015))
    if hist.max() < 80:
        return None
    peak = edges[hist.argmax()] + .0075
    candidates = world[np.abs(z - peak) < .15][::4]
    support = candidates
    for tolerance in (.04, .025, None):
        if len(support) < 20:
            return None
        design = np.column_stack((support[:, :2], np.ones(len(support))))
        plane, _, rank, _ = np.linalg.lstsq(design, support[:, 2], rcond=None)
        if rank < 3:
            return None
        if tolerance is not None:
            residual = candidates[:, 2] - (plane[0]*candidates[:, 0] + plane[1]*candidates[:, 1] + plane[2])
            support = candidates[np.abs(residual) < tolerance]
    return plane


def scan_floor_mask(points, keep):
    radial = np.hypot(points[:, 0], points[:, 1])
    plane = fit_floor_plane(points[(radial > 1.6) & (radial < 4.8)])
    if plane is None:
        return None
    a, b, z = plane
    p = points[keep]
    h = p[:, 2] - (a*p[:, 0] + b*p[:, 1] + z)
    lo, hi = OBSTACLE_HEIGHT_M
    return (h >= lo) & (h <= hi)


def pilot_geometry(measured, trial_id):
    """Use surveyed field geometry; determine only origin, heading and floor at session start."""
    keys = ("scenario", "trial_id", "measurement_source", "mount_source", "goal_field_xy_m",
            "self_body_xmin_xmax_ymin_ymax_m",
            "body_from_cloud_xyz_xyzw", "region_far_edge_m")
    config = {k: measured[k] for k in keys}
    if config["trial_id"] != trial_id or not config["measurement_source"] or not config["mount_source"]:
        raise ValueError("Supply the trial ID and the field and mount measurement sources")
    if config["scenario"] == "shifted_doorway":
        width = float(measured["door_clear_width_m"])
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Supply the measured door clear width in metres")
        config["door_clear_width_m"] = width
        if measured.get("doorway_observation") == DOORWAY_REFIT:
            config["doorway_observation"] = DOORWAY_REFIT
        if "box_centers_xy_m" in measured:
            config["box_centers_xy_m"] = measured["box_centers_xy_m"]
    elif config["scenario"] not in ("oblique_crossing", "rear_pursuit"):
        raise ValueError("Unknown pilot scenario")
    if not 0 < config["region_far_edge_m"] < np.linalg.norm(config["goal_field_xy_m"]):
        raise ValueError("Place the region finish between the measured start and goal")
    config.update(body_from_odom_child_xyz_xyzw=config["body_from_cloud_xyz_xyzw"],
                  start_field_xy_yaw=[0., 0., 0.], calibration_scope="Surveyed pilot field with per-start stationary alignment",
                  scenario_notes=measured.get("scenario_notes", ""))
    return config


class StaticCapture:
    def __init__(self, directory, clock, stream, field_site=None):
        self.directory = Path(directory)
        self.clock = clock
        self.stream = stream
        self.aligned = False
        self.box_event_route = None
        self.previous_box_scan = None
        self.box_event_scans = {}
        self.poses = []
        self.floors = []
        self.site = dict(
            odom_topic="/go2w_xt16/odometry", cloud_topic="/rslidar_points",
            cloud_format="hesai_pointcloud2", world_frame="xt16_odom",
            body_frame="go2w_chassis", odom_child_frame="rslidar", cloud_frame="rslidar",
            twist_source="pose_difference", max_odom_gap_s=.22, odom_endpoint_tolerance_s=.00005,
            heading_std_if_unreported_rad=.08, box_measurement_std_m=.025,
            goal_field_xy_m=[4.,0.], limits_field_xmin_xmax_ymin_ymax_m=[-2.,6.,-2.55,2.55],
            self_body_xmin_xmax_ymin_ymax_m=[-.47,.47,-.32,.32],
            calibration_scope="Static-only nominal XT-16 mounting geometry, provisional uncertainty and virtual field.",
        )
        mount = [.14543,0.,.13312,0.,0.,0.,1.]
        self.site["body_from_cloud_xyz_xyzw"] = mount
        self.site["body_from_odom_child_xyz_xyzw"] = mount
        if field_site is not None:
            self.site.pop("limits_field_xmin_xmax_ymin_ymax_m")
            self.site.update(pilot_geometry(field_site, self.directory.name))
            if self.site["scenario"] == "shifted_doorway":
                from channel_competition.go2w_doorway import DoorwayRoute

                self.box_event_route = DoorwayRoute(self.site)

    def record_box_event(self, frame, points, times):
        """Keep the preceding, triggering and next processed scan with their exact pose histories."""
        route = self.box_event_route
        current = (points, times, list(self.history), frame["stamp_s"])
        if self.box_event_scans:
            self.box_event_scans["next"] = current
            self.save_box_event()
            return
        if route.jambs is None:
            route.locate(frame["boxes"])
        event = any(covered for _, covered in route.box_labels(frame["boxes"]))
        if event:
            self.box_event_scans["event"] = current
            if self.previous_box_scan is not None:
                self.box_event_scans["previous"] = self.previous_box_scan
        else:
            self.previous_box_scan = current

    def save_box_event(self):
        if self.box_event_scans:
            data = {}
            for label, (xyz, stamps, history, now) in self.box_event_scans.items():
                data[label + "_points"] = xyz
                data[label + "_times"] = stamps
                data[label + "_poses"] = np.asarray([[t, *pos, *q, var] for t, pos, q, _, var in history])
                data[label + "_frame_stamp_s"] = now
            np.savez(self.directory / "first_doorway_box_growth.npz", **data)
            self.box_event_scans.clear()
            self.box_event_route = self.previous_box_scan = None

    def receive(self, msg, points, times):
        sample = odometry(msg, self.site)
        if self.aligned:
            self.history.append(sample)
            started = perf_counter()
            now = self.clock()
            keep = np.unique(np.r_[np.arange(0, len(points), 3), times.argmin(), times.argmax()])
            details = {}
            mask = None
            if self.site.get("doorway_observation") == DOORWAY_REFIT:
                mask = scan_floor_mask(points, keep)
                details = dict(floor_source="scan" if mask is not None else "alignment",
                               pose_history=[[t, *pos, *q, var] for t, pos, q, _, var in self.history])
            try:
                frame = field_frame(points[keep], times[keep], self.history, self.site, now, max_age_s=None,
                                    cloud_height_mask=mask)
            except ValueError as error:
                self.write_drop(str(error), now)
                return
            ready = self.clock()
            self.write(dict(kind="frame", raw_points=len(points), capture_ready_s=ready,
                            capture_compute_ms=(perf_counter()-started)*1000, policy_tick=True, **frame, **details))
            if self.box_event_route is not None:
                self.record_box_event(frame, points, times)
            return

        _, pos, quat, _, _ = sample
        radial = np.linalg.norm(points[:, :2],axis=1)
        mount = np.asarray(self.site["body_from_cloud_xyz_xyzw"])
        floor_points = rotate(mount[3:], points[(radial > 1.6) & (radial < 4.8)]) + mount[:3]
        plane = fit_floor_plane(rotate(quat, floor_points) + pos)
        if plane is not None:
            self.floors.append(plane)
        self.poses.append(sample)
        if len(self.poses) < 25 or len(self.floors) < 15:
            return
        positions = np.asarray([s[1] for s in self.poses])
        headings = np.unwrap([yaw_angle(s[2]) for s in self.poses])
        floors = np.asarray(self.floors)
        if np.max(np.ptp(positions,axis=0)) > .035 or np.ptp(headings) > .06 or np.ptp(floors[:, 2]) > .055:
            raise RuntimeError("Static site alignment did not converge")
        slope_x, slope_y, floor = np.median(floors, axis=0).tolist()
        self.site["ground_slope_world_xy"] = [slope_x, slope_y]
        self.site["field_in_world_xy_yaw"] = [*np.median(positions[:,:2],axis=0).tolist(), float(np.median(headings))]
        self.site["obstacle_z_world_min_max_m"] = [floor+h for h in OBSTACLE_HEIGHT_M]
        validate_site(self.site, require_field_limits="trial_id" not in self.site)
        with (self.directory/"site.json").open("x") as site_file:
            json.dump(self.site, site_file, indent=2)
        self.history = deque(self.poses, maxlen=16)
        self.aligned = True
        self.write(dict(kind="session", version=1, site=self.site))

    def write_drop(self, reason, stamp, *, terminal=False):
        record = dict(kind="drop", stamp_s=stamp, reason=reason)
        if "trial_id" in self.site and not terminal:
            record["recoverable"] = True
        self.write(record)

    def write(self, record):
        print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=self.stream, flush=True)
