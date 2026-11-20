"""Simulation-only obstacle schedules, visibility, footprint and contact evaluation."""

import numpy as np
from common.go2.geometry import FOOTPRINT, rectangle, polygon_clearance, footprint_boundary_clearance
from common.go2.dynamic_sensing import intersects


class DynamicCourse:
    def __init__(self, spec):
        self.spec = spec
        length = spec.get("length", 8.0)
        self.start = np.array(spec.get("start", [0.0, 0.0, 0.0]))
        self.goal = np.array(spec.get("goal", [length, 0.0, 0.0]))
        self.limits = spec.get("limits", [-1.0, length + 1.3, -2.8, 2.8])
        if "objects" in spec:
            objects = [dict({"yaw": 0.0}, **o) for o in spec["objects"]]
            self.actors = [dict(o, moving=True) for o in objects if "motion" in o]
            self.obstacles = [dict(o, moving=False) for o in objects if "motion" not in o]
        else:
            self.obstacles = [
                dict(name="parking_cap", center=[length + 0.81, 0.0], half_size=[0.06, 0.9], yaw=0.0)
            ]
            self.actors = [
                dict(
                    name="crossing",
                    center=[0.38 * length, -1.9],
                    half_size=[0.23, 0.30],
                    yaw=0.0,
                    moving=True,
                ),
                dict(
                    name="occupying",
                    center=[0.67 * length, 0.0],
                    half_size=[0.28, 0.34],
                    yaw=0.0,
                    moving=True,
                ),
            ]
        self.objects = self.actors + self.obstacles
        self.landmarks = dict(tag17=self.goal[:2] + [0.0, 3.0], tag42=self.goal[:2] + [0.0, -3.0])

    def centers(self, time):
        centers = np.array([obj["center"] for obj in self.actors], dtype=float).reshape(-1, 2)
        if "objects" in self.spec:
            for j, obj in enumerate(self.actors):
                motion = obj["motion"]
                stamp = time % motion["times"][-1] if motion.get("repeat", False) else time
                offsets = np.asarray(motion["offsets"])
                centers[j] += [np.interp(stamp, motion["times"], offsets[:, k]) for k in range(2)]
            return centers
        if self.spec.get("dynamic", False):
            t = max(0.0, time - self.spec.get("phase", 0.0))
            centers[0, 1] = -1.9 * np.cos(np.pi * max(0.0, t - 1.5) / 6.0)
            centers[1, 1] = 2.3 * np.clip((t - 18.0) / 4.0, 0.0, 1.0)
            if self.spec.get("second_motion") == "persistent":
                centers[1, 1] = 0.0
            elif self.spec.get("second_motion") == "independent":
                # Environment-only test schedule; none of these parameters
                # are present in the navigation map or detector packets.
                centers[1, 1] = 1.5 * np.sin(0.6 * (time - self.spec.get("second_phase", 0.0)))
        centers[:, 1] *= self.spec.get("mirror", 1)
        return centers

    def object_centers(self, time):
        return np.concatenate(
            (
                self.centers(time),
                np.array([o["center"] for o in self.obstacles], dtype=float).reshape(-1, 2),
            )
        )

    def visible(self, position, centers):
        if not self.spec.get("occlusion", False):
            return list(self.landmarks)
        boxes = [(w["center"], w["half_size"]) for w in self.obstacles]
        boxes += [(center, obj["half_size"]) for center, obj in zip(centers, self.actors)]
        return [
            identity
            for identity, point in self.landmarks.items()
            if not any(intersects(position, point, center, half) for center, half in boxes)
        ]

    def clearance(self, pose, centers):
        body = rectangle(pose[:2], FOOTPRINT, pose[2])
        walls = [rectangle(w["center"], w["half_size"], w["yaw"]) for w in self.obstacles]
        walls += [rectangle(c, o["half_size"], o["yaw"]) for c, o in zip(centers, self.actors)]
        boundary = footprint_boundary_clearance(pose, self.limits)
        return min([boundary] + [polygon_clearance(body, wall) for wall in walls])


class MovingWorld:
    """Prescribed collidable mocap bodies, plus robot-only contact evaluation."""

    def __init__(self, base, course):
        self.course, self.origin = course, base.data.time
        self.mocap = [base.model.body(o["name"] + "_body").mocapid[0] for o in course.actors]
        self.obstacle_ids = {base.model.geom(o["name"]).id for o in course.obstacles + course.actors}
        self.robot_ids = set(range(base.model.ngeom)) - self.obstacle_ids - {base.floor_id}
        self.collided, self.contact_steps = False, 0
        self.contact_events, self.active_pairs, self.pair_steps = [], set(), {}
        self.place(base, 0.0)

    def place(self, base, time):
        base.data.mocap_pos[self.mocap, :2] = self.course.centers(time)

    def __call__(self, base):
        pairs = {
            tuple(sorted((int(c.geom1), int(c.geom2))))
            for c in base.data.contact
            if c.dist <= 0.0
            and (
                (int(c.geom1) in self.obstacle_ids and int(c.geom2) in self.robot_ids)
                or (int(c.geom2) in self.obstacle_ids and int(c.geom1) in self.robot_ids)
            )
        }
        for pair in pairs:
            self.pair_steps[pair] = self.pair_steps.get(pair, 0) + 1
            if pair not in self.active_pairs:
                self.contact_events.append(
                    dict(
                        physics_time_s=float(base.data.time - self.origin),
                        geometry_time_s=float(base.data.time - self.origin - base.model.opt.timestep),
                        geom_ids=list(pair),
                        bodies=[base.model.body(base.model.geom_bodyid[g]).name for g in pair],
                        pair=[base.model.geom(g).name for g in pair],
                    )
                )
        self.active_pairs = pairs
        contact = bool(pairs)
        self.collided |= contact
        self.contact_steps += int(contact)
        self.place(base, base.data.time - self.origin)
