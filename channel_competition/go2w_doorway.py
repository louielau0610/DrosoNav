"""Plan through the aperture between two stationary boxes in start-field coordinates."""
from itertools import combinations

import numpy as np


# XY clustering uses 10 cm cells. Compare half-extents with one cell per face.
FACE_TOLERANCE_M = .10


def rectangle(center, half_size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * half_size
    return local @ [[c, s], [-s, c]] + center


def opening(first, second):
    """Closest jamb points. Average tied solutions on overlapping parallel faces."""
    edges = np.vstack((np.diff(first[:3], axis=0), np.diff(second[:3], axis=0)))
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    a, b = first @ normals.T, second @ normals.T
    separated = (a.max(axis=0) < b.min(axis=0)) | (b.max(axis=0) < a.min(axis=0))
    if not np.any(separated):
        return None
    pairs = []
    for vertices, edges in ((first, second), (second, first)):
        direction = np.roll(edges, -1, axis=0) - edges
        for vertex in vertices:
            t = np.clip(np.sum((vertex - edges) * direction, axis=1) / np.sum(direction**2, axis=1), 0., 1.)
            for nearest in edges + t[:, None] * direction:
                pairs.append((vertex, nearest) if vertices is first else (nearest, vertex))
    pairs = np.asarray(pairs)
    distances = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
    return pairs[distances <= distances.min() + 1e-7].mean(axis=0)


class DoorwayRoute:
    def __init__(self, site):
        goal = np.asarray(site["goal_field_xy_m"], dtype=float)
        self.forward = goal / np.linalg.norm(goal)
        self.left = np.array([-self.forward[1], self.forward[0]])
        self.far_edge = float(site["region_far_edge_m"])
        self.measured_width = float(site["door_clear_width_m"])
        self.box_centers = site.get("box_centers_xy_m")
        xmin, xmax, ymin, ymax = site["self_body_xmin_xmax_ymin_ymax_m"]
        self.body_offset = np.array([(xmin+xmax)/2, (ymin+ymax)/2])
        self.body_half = np.array([(xmax-xmin)/2, (ymax-ymin)/2])
        self.length = xmax - xmin
        self.jambs = None
        self.box_shapes = []
        self.previous_pose = None
        self.clean_entry = False
        self.crossed = False
        self.retrying = False

    def locate(self, boxes):
        candidates = []
        for box in boxes:
            center = np.asarray(box["center"], dtype=float)
            station = center @ self.forward
            if 0. < station < self.far_edge:
                candidates.append((center, rectangle(center, box["half_size"], box["yaw"])))
        best = None
        for u, v in combinations(candidates, 2):
            (rc, right), (lc, left) = sorted((u, v), key=lambda item: item[0] @ self.left)
            if self.box_centers is not None:
                anchors = sorted(np.asarray(self.box_centers), key=lambda xy: xy @ self.left)
                if max(np.linalg.norm(rc-anchors[0]), np.linalg.norm(lc-anchors[1])) > self.length/2:
                    continue
            end = max(np.max(right @ self.forward), np.max(left @ self.forward))
            if abs(end - self.far_edge) > self.length/2:
                continue
            pair = opening(right, left)
            if pair is None:
                continue
            span = pair[1] - pair[0]
            width = np.linalg.norm(span)
            if span @ self.left <= 0:
                continue
            score = abs(end-self.far_edge) + abs(width-self.measured_width)
            if best is None or score < best[0]:
                best = score, pair, np.vstack((right, left))
        if best is None or np.linalg.norm(best[1][1]-best[1][0]) <= 2*self.body_half[1]:
            return
        _, self.jambs, vertices = best
        self.box_shapes = []
        for corners in vertices.reshape(2, 4, 2):
            half = np.linalg.norm(np.diff(corners[:3], axis=0), axis=1) / 2
            self.box_shapes.append((corners.mean(axis=0), np.sort(half)))
        self.mid = self.jambs.mean(axis=0)
        span = self.jambs[1] - self.jambs[0]
        self.width = np.linalg.norm(span)
        self.tangent = span / self.width
        self.normal = np.array([self.tangent[1], -self.tangent[0]])
        stations = (vertices - self.mid) @ self.normal
        self.entry, self.exit = stations.min(), stations.max()
        entrance = self.mid + self.normal*self.entry
        self.approach_length = np.linalg.norm(entrance)
        self.approach = entrance / self.approach_length

    def box_labels(self, boxes):
        """Identify the closest compatible return per jamb and enlarged returns covering jamb centers."""
        labels = [[None, ()] for _ in boxes]
        nearest = {}
        for k, box in enumerate(boxes):
            center = np.asarray(box["center"])
            half = np.asarray(box["half_size"])
            sides = np.sort(half)
            c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
            covered = []
            for jamb, (anchor, nominal) in enumerate(self.box_shapes):
                dx, dy = anchor - center
                local = np.abs([c*dx + s*dy, -s*dx + c*dy])
                if np.any(local > half + FACE_TOLERANCE_M):
                    continue
                if np.any(sides > nominal + FACE_TOLERANCE_M):
                    covered.append(jamb)
                elif np.all(sides >= nominal - FACE_TOLERANCE_M):
                    distance = np.hypot(dx, dy)
                    if jamb not in nearest or distance < nearest[jamb][0]:
                        nearest[jamb] = distance, k
            labels[k][1] = tuple(covered)
        for jamb, (_, k) in nearest.items():
            labels[k][0] = jamb
        return labels

    def observe_passage(self, pose):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        center = pose[:2] + self.body_offset @ [[c, s], [-s, c]]
        corners = rectangle(center, self.body_half, pose[2]) - self.mid
        depth = corners @ self.normal
        if depth.max() < 0.:
            self.clean_entry, self.crossed, self.retrying = True, False, False
        elif depth.min() <= 0.:
            self.crossed = False
            # Only the footprint slice on the gate line has to fit between the jambs.
            lateral = corners @ self.tangent
            d2, l2 = np.roll(depth, -1), np.roll(lateral, -1)
            cut = (depth < 0.) != (d2 < 0.)
            hits = lateral[cut] - depth[cut] * (l2[cut] - lateral[cut]) / (d2[cut] - depth[cut])
            on_line = np.r_[hits, lateral[np.abs(depth) < 1e-9]]
            if len(on_line) and np.max(np.abs(on_line)) >= self.width/2:
                self.clean_entry = False
        elif self.clean_entry:
            self.crossed = True
        else:
            self.retrying = True
        return depth.min()

    def update(self, boxes, pose, stamp):
        if self.jambs is None:
            self.locate(boxes)
            if self.jambs is None:
                return None, {"status": "locating_doorway"}
        pose = np.asarray(pose, dtype=float)
        # Interpolate swept poses, including a turn or a complete crossing between scans.
        old = self.previous_pose if self.previous_pose is not None else pose
        delta = pose - old
        delta[2] = (delta[2] + np.pi) % (2*np.pi) - np.pi
        travel = np.linalg.norm(delta[:2]) + abs(delta[2]) * (np.linalg.norm(self.body_half)+np.linalg.norm(self.body_offset))
        count = max(1, int(np.ceil(travel / .04)))
        for fraction in range(1, count+1):
            rear = self.observe_passage(old + delta * (fraction/count))
        self.previous_pose = pose.copy()
        station = (pose[:2] - self.mid) @ self.normal
        on_approach = pose[:2] @ self.approach
        lookahead = 1.5*self.length
        if self.retrying:
            target = self.mid + self.normal * (self.entry-self.length)
        elif station < self.entry and on_approach + lookahead < self.approach_length:
            target = self.approach * (on_approach + lookahead)
        else:
            target_station = np.clip(station + lookahead, self.entry, self.exit + 1.5*self.length)
            target = self.mid + self.normal * target_station
        passed = self.crossed and rear > self.exit
        return target, dict(status="passed" if passed else "approach", route_mode="doorway",
                            jambs_xy_m=self.jambs.tolist(), reference_xy_m=target.tolist(),
                            door_clear_width_m=float(self.width), crossed_opening=bool(self.crossed),
                            rear_past_exit_m=float(rear - self.exit),
                            lateral_m=float((pose[:2]-self.mid) @ self.tangent),
                            obstacle_far_edge_m=self.far_edge)
