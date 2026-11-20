"""Single stationary obstacle trial in the calibrated start-to-goal field frame."""

import math

import numpy as np


def support(box, direction):
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    return abs(direction @ [c, s]) * box["half_size"][0] + abs(direction @ [-s, c]) * box["half_size"][1]


class SingleObstacleRoute:
    def __init__(self, site):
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
        self.limits = np.array(site["limits_field_xmin_xmax_ymin_ymax_m"]).reshape(2, 2)
        self.far_edge = self.aligned_since = None

    def update(self, boxes, pose, stamp):
        xy, yaw = np.asarray(pose[:2]), pose[2]
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        side = np.array([-forward[1], forward[0]])
        body = dict(self.body, yaw=yaw)
        center = xy + forward * self.body["center"][0] + side * self.body["center"][1]
        progress, cross = float(xy @ self.along), float(xy @ self.left)
        heading = math.atan2(forward @ self.left, forward @ self.along)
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
        clear = (
            self.far_edge is not None and center @ self.along - support(body, self.along) > self.far_edge
        )
        target = self.goal.copy()
        status = "seeking_obstacle" if self.far_edge is None else "approach"
        if clear:
            status = "returning"
            # Correct the lateral displacement of a point one body length ahead.
            station = min(progress + self.lookahead, self.length)
            target = self.along * station - self.left * self.lookahead * math.sin(heading)
            target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        if clear and abs(cross) <= 0.10 and abs(heading) <= math.radians(12):
            if self.aligned_since is None:
                self.aligned_since = stamp
            if stamp - self.aligned_since >= 0.30:
                status = "rejoined"
        else:
            self.aligned_since = None
        extents = np.array([support(body, axis) for axis in np.eye(2)])
        if np.any(center - extents < self.limits[:, 0]) or np.any(center + extents > self.limits[:, 1]):
            status = "outside_field"
        return target, dict(
            status=status,
            lateral_m=cross,
            heading_rad=heading,
            obstacle_far_edge_m=self.far_edge,
            reference_xy_m=target.tolist(),
        )
