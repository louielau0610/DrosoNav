"""Analytic delayed ego detections, geometric occlusion and causal motion tracks."""

from collections import deque
import numpy as np
from drosonav.platform.go2.localization import DT


def intersects(start, end, center, half_size):
    """Open line segment against an axis-aligned box in the task plane."""
    start, end, center, half = map(np.asarray, (start, end, center, half_size))
    d = end - start
    lo, hi = 0.0, 1.0
    for k in range(2):
        if abs(d[k]) < 1e-12:
            if abs(start[k] - center[k]) > half[k]:
                return False
        else:
            a, b = sorted(
                ((center[k] - half[k] - start[k]) / d[k], (center[k] + half[k] - start[k]) / d[k])
            )
            lo, hi = max(lo, a), min(hi, b)
    return hi > max(lo, 0.001) and lo < 0.999


def surface_visible(position, identity, centers, objects, maximum_range):
    """Sample box corners and nearest points on each face, not just its center.

    Axis-aligned analytic sensing: any unobstructed surface sample within range
    makes the object detectable. This remains an approximation to image sensing.
    """
    center = np.asarray(centers[identity])
    half = np.asarray(objects[identity]["half_size"])
    low, high = center - half, center + half
    nearest = np.clip(position, low, high)
    points = np.array(
        [
            [low[0], nearest[1]],
            [high[0], nearest[1]],
            [nearest[0], low[1]],
            [nearest[0], high[1]],
            [low[0], low[1]],
            [low[0], high[1]],
            [high[0], low[1]],
            [high[0], high[1]],
        ]
    )
    distances = np.linalg.norm(points - position, axis=1)
    for index in np.argsort(distances):
        if distances[index] > maximum_range:
            break
        if not any(
            k != identity and intersects(position, points[index], centers[k], o["half_size"])
            for k, o in enumerate(objects)
        ):
            return True
    return False


class ObstacleDetections:
    def __init__(self, seed, noise=0.025, period=5, delay=4, maximum_range=5.0):
        self.rng = np.random.default_rng(seed + 610031)
        self.noise, self.period, self.delay, self.maximum_range = noise, period, delay, maximum_range
        self.queue = deque()

    def sample(self, pose, centers, objects, walls, step):
        if step % self.period == 0:
            # Static and moving geometry share the same delayed sensory interface.
            objects = list(objects) + list(walls)
            centers = np.concatenate(
                (
                    np.asarray(centers).reshape(-1, 2),
                    np.array([w["center"] for w in walls], dtype=float).reshape(-1, 2),
                )
            )
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[c, s], [-s, c]])
            detections = []
            for j, obj in enumerate(objects):
                delta = centers[j] - pose[:2]
                relative = rotation @ delta + self.rng.normal(0.0, self.noise, 2)
                if surface_visible(pose[:2], j, centers, objects, self.maximum_range):
                    detections.append(
                        dict(
                            identity=obj["name"],
                            relative=relative,
                            radius=float(np.linalg.norm(obj["half_size"])),
                            half_size=list(obj["half_size"]),
                            relative_yaw=float(obj.get("yaw", 0.0) - pose[2]),
                        )
                    )
            self.queue.append(dict(step=step, detections=detections))
        frames = []
        while self.queue and self.queue[0]["step"] <= step - self.delay:
            frames.append(self.queue.popleft())
        return frames


class ObstacleTracks:
    """Six-state causal position/velocity/acceleration filters.

    Transform only with the saved estimated pose at acquisition. Future motion
    estimation uses jerk covariance, never an event trajectory.
    """

    def __init__(self, jerk_std=0.35, measurement_std=0.025, maximum_age_s=1.2):
        self.jerk_std, self.measurement_std = jerk_std, measurement_std
        self.maximum_age_s = maximum_age_s
        self.tracks = {}
        self.updates = 0
        self.expired = 0

    def predict(self, track, dt):
        f = np.eye(6)
        f[:2, 2:4] = np.eye(2) * dt
        f[:2, 4:] = np.eye(2) * dt**2 / 2
        f[2:4, 4:] = np.eye(2) * dt
        q = np.array(
            [
                [dt**5 / 20, dt**4 / 8, dt**3 / 6],
                [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                [dt**3 / 6, dt**2 / 2, dt],
            ]
        )
        return f @ track["x"], f @ track["p"] @ f.T + self.jerk_std**2 * np.kron(q, np.eye(2))

    def update(self, frames, history):
        for frame in frames:
            stamp = frame["step"]
            pose, _ = history[stamp]
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[c, -s], [s, c]])
            for detection in frame["detections"]:
                delta = rotation @ detection["relative"]
                z = pose[:2] + delta
                # Tracks are conditional on the shared estimated navigation
                # frame. Its common yaw offset is not independent detector
                # noise on every frame; doing that destroys velocity evidence.
                noise = np.eye(2) * (self.measurement_std**2 + 0.004**2)
                identity = detection["identity"]
                if (
                    identity not in self.tracks
                    or (stamp - self.tracks[identity]["step"]) * DT > self.maximum_age_s
                ):
                    covariance = np.zeros((6, 6))
                    covariance[:2, :2] = noise
                    covariance[2:4, 2:4] = np.eye(2) * 0.3**2
                    covariance[4:, 4:] = np.eye(2) * 0.6**2
                    self.tracks[identity] = dict(
                        x=np.r_[z, 0.0, 0.0, 0.0, 0.0],
                        p=covariance,
                        step=stamp,
                        radius=detection["radius"],
                    )
                else:
                    track = self.tracks[identity]
                    x, p = self.predict(track, (stamp - track["step"]) * DT)
                    gain = np.linalg.solve(p[:2, :2] + noise, p[:2]).T
                    x += gain @ (z - x[:2])
                    a = np.eye(6)
                    a[:, :2] -= gain
                    track.update(x=x, p=a @ p @ a.T + gain @ noise @ gain.T, step=stamp)
                self.tracks[identity].update(
                    half_size=np.asarray(detection["half_size"]),
                    yaw=float(detection["relative_yaw"] + pose[2]),
                )
                self.updates += 1

    def expire(self, step):
        """Release stale slots by observation age, without declaring objects gone."""
        stale = [
            identity
            for identity, track in self.tracks.items()
            if (step - track["step"]) * DT > self.maximum_age_s
        ]
        for identity in stale:
            del self.tracks[identity]
        self.expired += len(stale)

    def budget(self):
        return dict(
            model="constant acceleration",
            tracks=len(self.tracks),
            means=6 * len(self.tracks),
            covariance_scalars=36 * len(self.tracks),
            updates=self.updates,
            maximum_age_s=self.maximum_age_s,
            expired_tracks=self.expired,
        )
