"""Read-only sensor contract check, before chassis and field calibration."""

from collections import Counter
from threading import Lock

import numpy as np

from common.go2w_mid360 import decode_cloud, stamp_s, validate_inputs


class InputCheck:
    def __init__(self, site, clock):
        validate_inputs(site)
        self.site, self.clock = site, clock
        self.clouds, self.odom = [], []
        self.received, self.errors = Counter(), Counter()
        self.arrival_ages = {"cloud": [], "odom": []}
        self.fields = []
        self.yaw_variance = None
        self.lock = Lock()

    def receive(self, kind, msg):
        with self.lock:
            self.received[kind] += 1
            now = self.clock()
            try:
                if kind == "cloud":
                    xyz, times = decode_cloud(msg, self.site)
                    start, end = float(times.min()), float(times.max())
                    if self.clouds and end <= self.clouds[-1][1]:
                        raise ValueError("Out-of-order scan")
                    self.fields = [f.name for f in getattr(msg, "fields", [])]
                    self.arrival_ages[kind].append(now - start)
                    if not 0 <= now - start <= 0.30:
                        raise ValueError("Cloud age outside acquisition budget")
                    self.clouds.append((start, end, now, len(xyz)))
                else:
                    stamp = stamp_s(msg)
                    if (msg.header.frame_id, msg.child_frame_id) != (
                        self.site["world_frame"],
                        self.site["odom_child_frame"],
                    ):
                        raise ValueError("Odometry frame pair differs from site configuration")
                    if self.odom and stamp <= self.odom[-1][0]:
                        raise ValueError("Out-of-order odometry")
                    self.arrival_ages[kind].append(now - stamp)
                    if not 0 <= now - stamp <= 0.30:
                        raise ValueError("Odometry age outside acquisition budget")
                    pose = msg.pose.pose
                    q, pos = pose.orientation, pose.position
                    if not np.isfinite([pos.x, pos.y, pos.z]).all() or not np.isclose(
                        np.linalg.norm([q.x, q.y, q.z, q.w]), 1.0, atol=0.01
                    ):
                        raise ValueError("Invalid odometry pose")
                    var = float(msg.pose.covariance[35])
                    self.yaw_variance = var if np.isfinite(var) and var > 0 else None
                    self.odom.append((stamp, now))
            except ValueError as err:
                self.errors[str(err)] += 1

    def summary(self):
        with self.lock:
            stamps = np.array([r[0] for r in self.odom])
            spans = np.diff(stamps)
            gap = self.site.get("max_odom_gap_s", 0.12)
            tolerance = self.site.get("odom_endpoint_tolerance_s", 0.0)
            pair_ages = []
            for start, end, arrival, _ in self.clouds:
                left = int(np.searchsorted(stamps, start, side="right")) - 1
                if left < 0 and len(stamps) and start >= stamps[0] - tolerance:
                    left = 0
                right = max(1, int(np.searchsorted(stamps, end - tolerance, side="left")))
                if left < 0 or right >= len(stamps) or len(stamps) < 2:
                    continue
                if np.any(spans[left:right] > gap):
                    continue
                # The right-hand pose must already have arrived by the deadline.
                age = max(self.odom[right][1], arrival) - start
                if age <= 0.30:
                    pair_ages.append(age)
            scans = np.diff([r[0] for r in self.clouds])
            return dict(
                transport_ok=bool(pair_ages) and not self.errors,
                cloud_received=self.received["cloud"],
                odom_received=self.received["odom"],
                paired_scans=len(pair_ages),
                errors=dict(self.errors),
                cloud_hz=float(1 / np.median(scans)) if len(scans) else None,
                odom_hz=float(1 / np.median(spans)) if len(spans) else None,
                max_odom_gap_s=float(spans.max()) if len(spans) else None,
                max_paired_scan_age_s=max(pair_ages, default=None),
                arrival_age_range_s={
                    kind: [min(ages), max(ages)] if ages else None
                    for kind, ages in self.arrival_ages.items()
                },
                points_per_valid_scan=[r[3] for r in self.clouds],
                fields=self.fields,
                last_reported_yaw_variance=self.yaw_variance,
            )
