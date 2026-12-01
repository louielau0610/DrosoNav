"""Go2-W route references and whole-body finish conditions in the calibrated field."""

import math

import numpy as np


def support(box, direction):
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    return abs(direction @ [c, s]) * box["half_size"][0] + abs(direction @ [-s, c]) * box["half_size"][1]


class FieldRoute:
    def __init__(self, site, *, bounded=True):
        self.goal = np.array(site["goal_field_xy_m"], dtype=float)
        self.length = np.linalg.norm(self.goal)
        if self.length <= 0:
            raise ValueError("The route needs a goal ahead of the field origin")
        self.along = self.goal / self.length
        self.left = np.array([-self.along[1], self.along[0]])
        xmin, xmax, ymin, ymax = site["self_body_xmin_xmax_ymin_ymax_m"]
        self.body = dict(
            center=np.array([(xmin + xmax) / 2, (ymin + ymax) / 2]),
            half_size=[(xmax - xmin) / 2, (ymax - ymin) / 2],
        )
        self.lookahead = xmax - xmin
        self.bounded = bounded
        limits = site.get("limits_field_xmin_xmax_ymin_ymax_m")
        self.limits = np.array(limits if limits is not None else [-np.inf, np.inf, -np.inf, np.inf]).reshape(2, 2)

    def body_geometry(self, pose):
        xy, yaw = np.asarray(pose[:2]), pose[2]
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        side = np.array([-forward[1], forward[0]])
        body = dict(self.body, yaw=yaw)
        center = xy + forward * self.body["center"][0] + side * self.body["center"][1]
        progress, cross = float(xy @ self.along), float(xy @ self.left)
        heading = math.atan2(forward @ self.left, forward @ self.along)
        rear = float(center @ self.along - support(body, self.along))
        if not self.bounded:
            return progress, cross, heading, rear, False, None
        extents = np.array([support(body, axis) for axis in np.eye(2)])
        offset = center - xy
        center_limits = self.limits - offset[:, None] + np.stack((extents, -extents), axis=1)
        outside = np.any(xy < center_limits[:, 0]) or np.any(xy > center_limits[:, 1])
        return progress, cross, heading, rear, outside, center_limits


class SingleObstacleRoute(FieldRoute):
    def __init__(self, site, *, bounded=True):
        super().__init__(site, bounded=bounded)
        self.far_edge = self.aligned_since = None

    def update(self, boxes, pose, stamp):
        progress, cross, heading, rear, outside, _ = self.body_geometry(pose)
        if self.far_edge is None:
            candidates = []
            for box in boxes:
                distance = self.along @ box["center"]
                if (
                    progress < distance < self.length
                    and abs(self.left @ box["center"])
                    <= support(box, self.left) + self.body["half_size"][1]
                ):
                    candidates.append((distance, distance + support(box, self.along)))
            if candidates:
                self.far_edge = float(min(candidates)[1])
        clear = self.far_edge is not None and rear > self.far_edge
        target = self.goal.copy()
        status = "seeking_obstacle" if self.far_edge is None else "approach"
        if clear:
            status = "returning"
            # Correct the lateral displacement of a point one body length ahead.
            # Rejoining is a line-following task. Keep a forward reference even
            # when the body is abreast of the original goal marker.
            station = progress + self.lookahead
            target = self.along * station - self.left * self.lookahead * math.sin(heading)
            if self.bounded:
                target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        if clear and abs(cross) <= 0.10 and abs(heading) <= math.radians(12):
            if self.aligned_since is None:
                self.aligned_since = stamp
            if stamp - self.aligned_since >= 0.30:
                status = "rejoined"
        else:
            self.aligned_since = None
        if outside:
            status = "outside_field"
        return target, dict(
            status=status,
            lateral_m=cross,
            heading_rad=heading,
            obstacle_far_edge_m=self.far_edge,
            reference_xy_m=target.tolist(),
        )


class ObstacleRegionRoute(FieldRoute):
    """Pass the specified longitudinal station with the entire body at any lateral offset."""

    def __init__(self, site, *, bounded=True):
        super().__init__(site, bounded=bounded)
        if site.get("region_far_edge_m") is None:
            raise ValueError("Set region_far_edge_m to the obstacle region's far edge in metres")
        self.far_edge = float(site["region_far_edge_m"])
        if not 0 < self.far_edge < self.length:
            raise ValueError("region_far_edge_m must lie between the start and the forward reference")
        # A reference for the body centre must also let the rear cross the station.
        rear_reach = np.linalg.norm(np.abs(self.body["center"]) + self.body["half_size"])
        if self.length <= self.far_edge + rear_reach:
            self.goal = self.along * (self.far_edge + 2 * rear_reach)

    def update(self, boxes, pose, stamp):
        _, cross, heading, rear, outside, limits = self.body_geometry(pose)
        target = self.goal + cross * self.left
        if limits is not None:
            target = np.clip(target, limits[:, 0], limits[:, 1])
        status = "outside_field" if outside else ("passed" if rear > self.far_edge else "approach")
        return target, dict(
            status=status,
            lateral_m=cross,
            heading_rad=heading,
            obstacle_far_edge_m=self.far_edge,
            reference_xy_m=target.tolist(),
        )
