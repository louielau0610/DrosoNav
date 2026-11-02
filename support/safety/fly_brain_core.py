"""Rate-model step from a cached MaleCNS graph to a ground-car command."""

from pathlib import Path

import numpy as np
from scipy import sparse


# Floor texture dominates the lower image and washes out which side is closer.
HORIZON_KEEP = 0.34


def _keep_horizon(image):
    """Zero the ground so only the upper field reaches the optic lobe."""
    kept = np.array(image, copy=True)
    height = kept.shape[0]
    cut = max(int(height * HORIZON_KEEP), 1)
    kept[cut:] = 0
    return kept


def _active_tail(values):
    if len(values) == 0:
        return 0.0
    return float(np.quantile(values, 0.98))


class FlyBrain:
    """One carried state vector on a frozen signed connectome."""

    def __init__(
        self, matrix, l1_index, l1_u, l1_v, l2_index, l2_u, l2_v,
        left_index, right_index, center_index, proprio_v, proprio_w,
    ):
        self.matrix = matrix
        self.l1_index = l1_index
        self.l1_u = l1_u
        self.l1_v = l1_v
        self.l2_index = l2_index
        self.l2_u = l2_u
        self.l2_v = l2_v
        self.l1_side = None
        self.l2_side = None
        self.left_index = left_index
        self.right_index = right_index
        self.center_index = center_index
        self.proprio_v = proprio_v
        self.proprio_w = proprio_w
        self.gains = None
        self.leaks = None
        self.loom_left = None
        self.loom_right = None
        self.loom_center = None
        self.steer_scale = None
        self.brake_scale_trained = None
        self._pixels = None
        self._weighted_matrix = None
        self._weighted_gains = None

    @classmethod
    def load(cls, path):
        cache = np.load(path)
        size = len(cache['indptr']) - 1
        matrix = sparse.csr_matrix(
            (cache['data'], cache['indices'], cache['indptr']),
            shape=(size, size), dtype=np.float32,
        )
        brain = cls(
            matrix,
            cache['l1_index'], cache['l1_u'], cache['l1_v'],
            cache['l2_index'], cache['l2_u'], cache['l2_v'],
            cache['left_index'], cache['right_index'], cache['center_index'],
            cache['proprio_v'], cache['proprio_w'],
        )
        side_path = Path(path).with_name('fly_eye_sides.npz')
        if side_path.is_file():
            sides = np.load(side_path)
            brain.l1_side = np.asarray(sides['l1_side'], dtype=np.uint8)
            brain.l2_side = np.asarray(sides['l2_side'], dtype=np.uint8)
        return brain

    @property
    def size(self):
        return int(self.matrix.shape[0])

    def zeros(self):
        return np.zeros(self.size, dtype=np.float32)

    def bind_image(self, height, width):
        """Cache pixel coordinates for this camera size."""
        def pixels(u_coord, v_coord):
            x_coord = np.clip((u_coord * (width - 1)).astype(np.int32), 0, width - 1)
            y_coord = np.clip((v_coord * (height - 1)).astype(np.int32), 0, height - 1)
            return x_coord, y_coord

        l1_x, l1_y = pixels(self.l1_u, self.l1_v)
        l2_x, l2_y = pixels(self.l2_u, self.l2_v)
        self._pixels = (height, width, l1_x, l1_y, l2_x, l2_y)

    @staticmethod
    def _pixel(u_coord, v_coord, height, width):
        x_coord = np.clip((u_coord * (width - 1)).astype(np.int32), 0, width - 1)
        y_coord = np.clip((v_coord * (height - 1)).astype(np.int32), 0, height - 1)
        return x_coord, y_coord

    def _paint_eye(self, current, image, gain, side):
        """ON into L1 and OFF into L2 for one soma side. side 0 is left."""
        height, width = image.shape[:2]
        on_events = image[:, :, 2].astype(np.float32) * (gain / 255.0)
        off_events = image[:, :, 0].astype(np.float32) * (gain / 255.0)
        if side is None:
            l1_x, l1_y = self._pixel(self.l1_u, self.l1_v, height, width)
            l2_x, l2_y = self._pixel(self.l2_u, self.l2_v, height, width)
            current[self.l1_index] = on_events[l1_y, l1_x]
            current[self.l2_index] = off_events[l2_y, l2_x]
            return
        l1_pick = self.l1_side == side
        l1_x, l1_y = self._pixel(self.l1_u[l1_pick], self.l1_v[l1_pick], height, width)
        current[self.l1_index[l1_pick]] = on_events[l1_y, l1_x]
        l2_pick = self.l2_side == side
        l2_x, l2_y = self._pixel(self.l2_u[l2_pick], self.l2_v[l2_pick], height, width)
        current[self.l2_index[l2_pick]] = off_events[l2_y, l2_x]

    def _paint_pooled(self, current, image, gain, side):
        """One level per eye, from the upper field, onto that lobe's L1 and L2."""
        # Stay in the linear part of tanh. gain here is not the camera gain.
        level = float(image[:, :, 2].mean() + image[:, :, 0].mean()) / 255.0
        del gain
        current[self.l1_index[self.l1_side == side]] = level
        current[self.l2_index[self.l2_side == side]] = level

    def drive(self, bgr, linear, angular, gain, right_bgr=None, pool_eyes=False):
        """ON events into L1, OFF events into L2, body speed into the cord.

        With soma sides loaded, ``bgr`` feeds the left optic lobe and
        ``right_bgr`` feeds the right one.
        """
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f'expected HxWx3 BGR events, got {bgr.shape}')
        current = np.zeros(self.size, dtype=np.float32)
        bgr = _keep_horizon(bgr)
        if pool_eyes and self.l1_side is not None and right_bgr is not None:
            self._paint_pooled(current, bgr, gain, 0)
            self._paint_pooled(current, _keep_horizon(right_bgr), gain, 1)
        elif self.l1_side is None or right_bgr is None:
            self._paint_eye(current, bgr, gain, None)
        else:
            self._paint_eye(current, bgr, gain, 0)
            self._paint_eye(current, _keep_horizon(right_bgr), gain, 1)
        current[self.proprio_v] = np.float32(np.clip(linear / 0.60, -1.0, 1.0))
        current[self.proprio_w] = np.float32(np.clip(angular / 1.0, -1.0, 1.0))
        return current

    def load_trained(self, path):
        """Load learned gains and leaks. The measured wiring stays put."""
        trained = np.load(path)
        gains = np.asarray(trained['gains'], dtype=np.float32)
        leaks = np.asarray(trained['leaks'], dtype=np.float32)
        if gains.shape != self.matrix.data.shape:
            raise ValueError(
                f'gain count {gains.shape} != synapses {self.matrix.data.shape}'
            )
        if leaks.shape != (self.size,):
            raise ValueError(f'leak count {leaks.shape} != neurons {self.size}')
        self.gains = gains
        self.leaks = leaks
        self.loom_left = np.asarray(trained['loom_left'], dtype=np.int32)
        self.loom_right = np.asarray(trained['loom_right'], dtype=np.int32)
        self.loom_center = np.asarray(trained['loom_center'], dtype=np.int32)
        self.steer_scale = float(trained['steer_scale'])
        self.brake_scale_trained = float(trained['brake_scale'])

    def step(self, rates, current, alpha, substeps):
        """Leaky tanh update. ``rates`` is updated in place and returned."""
        for _ in range(int(substeps)):
            if self.gains is None:
                synaptic = self.matrix.dot(rates)
            else:
                if self._weighted_gains is not self.gains:
                    self._weighted_matrix = self.matrix.copy()
                    self._weighted_matrix.data *= self.gains
                    self._weighted_gains = self.gains
                synaptic = self._weighted_matrix.dot(rates)
            mix = np.float32(alpha) if self.leaks is None else self.leaks
            rates *= (np.float32(1.0) - mix)
            rates += mix * np.tanh(synaptic + current).astype(np.float32, copy=False)
        return rates

    def looming(self, rates):
        """Active tail of the trained readout populations."""
        def tail(index):
            if index is None or len(index) == 0:
                return 0.0
            return _active_tail(rates[index])

        return (
            tail(self.loom_left),
            tail(self.loom_right),
            tail(self.loom_center),
        )

    def sides(self, rates):
        """Compare the active tail of each side so quiet columns do not dilute it."""
        return (
            _active_tail(rates[self.left_index]),
            _active_tail(rates[self.right_index]),
            _active_tail(rates[self.center_index]),
        )


# Lidar sits at the chassis center. The collision box is 0.70 m by 0.60 m.
HALF_LENGTH = 0.35
HALF_WIDTH = 0.30
FRONT_MARGIN = 0.70
REAR_MARGIN = 0.35


def scan_angles(size, angle_min, angle_increment):
    angles = angle_min + np.arange(size) * angle_increment
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def body_extent(angles):
    """Distance from the lidar to the rectangular body along each ray."""
    cosine = np.abs(np.cos(angles))
    sine = np.abs(np.sin(angles))
    reach_x = np.full(angles.shape, np.inf)
    reach_y = np.full(angles.shape, np.inf)
    reach_x[cosine > 1e-6] = HALF_LENGTH / cosine[cosine > 1e-6]
    reach_y[sine > 1e-6] = HALF_WIDTH / sine[sine > 1e-6]
    return np.minimum(reach_x, reach_y)


def body_gaps(ranges, angle_min, angle_increment, range_min):
    """Clearance outside the body. Invalid returns are treated as open space."""
    values = np.asarray(ranges, dtype=np.float64)
    if values.size == 0 or angle_increment == 0.0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    angles = scan_angles(values.size, angle_min, angle_increment)
    gap = np.full(values.shape, np.inf)
    valid = np.isfinite(values) & (values > range_min)
    gap[valid] = values[valid] - body_extent(angles)[valid]
    return angles, gap


def _sector_min(gap, mask):
    if not np.any(mask):
        return float('inf')
    return float(np.min(gap[mask]))


def apply_body_guard(
    linear, angular, ranges, angle_min, angle_increment,
    max_linear, max_angular, range_min=0.12, turn_margin=None,
):
    """Slow before the nose, refuse to drive into the tail, turn into open space."""
    angles, gap = body_gaps(ranges, angle_min, angle_increment, range_min)
    if angles.size == 0:
        return linear, angular, float('inf'), float('inf'), float('inf'), float('inf')
    front = _sector_min(gap, np.abs(angles) <= np.deg2rad(50.0))
    rear = _sector_min(gap, np.abs(angles) >= np.deg2rad(130.0))
    left = _sector_min(gap, (angles > np.deg2rad(20.0)) & (angles < np.deg2rad(160.0)))
    right = _sector_min(gap, (angles < np.deg2rad(-20.0)) & (angles > np.deg2rad(-160.0)))
    if linear > 0.0 and np.isfinite(front):
        scale = float(np.clip((front - FRONT_MARGIN) / 0.80, 0.0, 1.0))
        linear *= scale
    margin = FRONT_MARGIN if turn_margin is None else float(turn_margin)
    if front < margin:
        linear = min(linear, 0.0)
        angular = 0.60 if left >= right else -0.60
    else:
        if left < 0.12 and angular > 0.0:
            angular = 0.0
        if right < 0.12 and angular < 0.0:
            angular = 0.0
    if linear < 0.0 and rear < REAR_MARGIN:
        linear = 0.0
    linear = float(np.clip(linear, -0.16, max_linear))
    angular = float(np.clip(angular, -max_angular, max_angular))
    return linear, angular, front, rear, left, right


def velocity_command(
    left, right, center, nearest, cruise, steer_gain, brake_scale,
    stop_range, max_linear, max_angular,
):
    """Steer away from the busier side of the eye. Lidar can cancel forward speed."""
    brake = float(np.clip(center / brake_scale, 0.0, 1.0)) if brake_scale > 0 else 0.0
    linear = cruise * (1.0 - brake)
    angular = steer_gain * (right - left)
    linear = float(np.clip(linear, -0.12, max_linear))
    angular = float(np.clip(angular, -max_angular, max_angular))
    if nearest is not None and nearest < stop_range and linear > 0.0:
        linear = 0.0
    return linear, angular
