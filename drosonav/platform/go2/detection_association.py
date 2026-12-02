"""One-to-one association of delayed box detections in the estimated world frame."""

import numpy as np

from drosonav.platform.go2.localization import DT

MATCH_DISTANCE_M = 0.55


def nearest_matches(centers, predictions, gate=MATCH_DISTANCE_M):
    """Return a prediction key or None for each measured center."""
    pairs = []
    for key, position in predictions.items():
        for index, center in enumerate(centers):
            distance = float(np.linalg.norm(position - center))
            if distance <= gate:
                pairs.append((distance, key, index))
    assigned = [None] * len(centers)
    used = set()
    for _, key, index in sorted(pairs):
        if assigned[index] is None and key not in used:
            assigned[index] = key
            used.add(key)
    return assigned


class DetectionAssociation:
    def __init__(self, remember_axes=True):
        self.next_id = 1
        self.remember_axes = remember_axes
        self.track_axes = {}
        self.axis_landmarks = {}

    def heading_keys(self, keys, centers, boxes, active):
        """An expired velocity track may still have a nearby, unambiguous orientation landmark."""
        if not self.remember_axes:
            return keys
        self.track_axes = {key: axis for key, axis in self.track_axes.items() if key in active}
        occupied = set(self.track_axes.values())
        options = {}
        for key, center, box in zip(keys, centers, boxes):
            if key not in self.track_axes:
                options[key] = [
                    axis
                    for axis, (last, radius) in self.axis_landmarks.items()
                    if axis not in occupied
                    and abs(box["radius"] - radius) <= 0.05
                    and np.linalg.norm(center - last) <= MATCH_DISTANCE_M
                ]
        candidates = [axis for matches in options.values() for axis in matches]
        for key, matches in options.items():
            self.track_axes[key] = (
                matches[0] if len(matches) == 1 and candidates.count(matches[0]) == 1 else key
            )
        axes = [self.track_axes[key] for key in keys]
        for axis, position, box in zip(axes, centers, boxes):
            self.axis_landmarks[axis] = (position, box["radius"])
        return axes

    def update(self, frames, tracks, pose_history):
        associated = []
        for frame in frames:
            stamp = frame["step"]
            pose, _ = pose_history[stamp]
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[c, -s], [s, c]])
            boxes = frame["detections"]
            centers = [pose[:2] + rotation @ box["relative"] for box in boxes]
            predictions = {}
            for key, track in tracks.tracks.items():
                elapsed = (stamp - track["step"]) * DT
                if 0.0 <= elapsed <= tracks.maximum_age_s:
                    predicted, _ = tracks.predict(track, elapsed)
                    predictions[key] = predicted[:2]
            keys = nearest_matches(centers, predictions)
            for index, key in enumerate(keys):
                if key is None:
                    keys[index] = self.next_id
                    self.next_id += 1
            axes = self.heading_keys(keys, centers, boxes, predictions)
            measured = [
                dict(
                    identity=key,
                    axis_identity=axis,
                    relative=box["relative"],
                    radius=box["radius"],
                    relative_yaw=box["relative_yaw"],
                    half_size=box["half_size"],
                )
                for box, key, axis in zip(boxes, keys, axes)
            ]
            identified = dict(step=stamp, detections=measured)
            tracks.update([identified], pose_history)
            associated.append(identified)
        return associated
