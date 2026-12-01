"""Shared-memory IMU gyroscope ring buffer and rotational scan deskew for Go2-W XT-16 odometry."""
import argparse
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np

SLOTS = 2048
COLS = 6  # [seq_before, stamp_s, gx, gy, gz, seq_after]


def rodrigues(rotvec):
    """Exact SO(3) exponential map for a 3-vector axis-angle rotation."""
    vx, vy, vz = float(rotvec[0]), float(rotvec[1]), float(rotvec[2])
    theta = math.sqrt(vx * vx + vy * vy + vz * vz)
    if theta < 1e-12:
        return np.array(
            [[1.0, -vz, vy], [vz, 1.0, -vx], [-vy, vx, 1.0]],
            dtype=np.float64,
        )
    kx, ky, kz = vx / theta, vy / theta, vz / theta
    c, s = math.cos(theta), math.sin(theta)
    v = 1.0 - c
    return np.array(
        [
            [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
            [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
            [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
        ],
        dtype=np.float64,
    )


def deskew_points_with_gyro(points, times, samples, bins=20, max_gap_s=0.08):
    """Rotate scan points into the lidar frame at cloud_end using body gyroscope samples.

    samples: (N, 4) float64 array of [stamp_s, gx, gy, gz], sorted ascending by stamp_s.
    Returns (deskewed_points, applied_bool). Falls back to input points if IMU is stale or gapped.
    """
    if len(points) == 0 or samples is None or len(samples) < 2:
        return points, False
    t_start = float(times.min())
    t_end = float(times.max())
    span = t_end - t_start
    if span <= 1e-6:
        return points, False
    imu_t = samples[:, 0]
    if imu_t[0] > t_start + 0.03 or imu_t[-1] < t_end - 0.03:
        return points, False
    if len(imu_t) > 1 and float(np.max(np.diff(imu_t))) > max_gap_s:
        return points, False

    k_bins = max(2, int(bins))
    dt_bin = span / k_bins
    t_mids = t_start + (np.arange(k_bins, dtype=np.float64) + 0.5) * dt_bin
    wx = np.interp(t_mids, imu_t, samples[:, 1])
    wy = np.interp(t_mids, imu_t, samples[:, 2])
    wz = np.interp(t_mids, imu_t, samples[:, 3])
    omegas = np.column_stack((wx, wy, wz))

    # Backward SO(3) integration from t_end to each bin midpoint:
    # R_end_from_b = R_w(t_end)^T @ R_w(t_mid[b]).
    r_bins = np.empty((k_bins, 3, 3), dtype=np.float64)
    r_bins[k_bins - 1] = rodrigues(-omegas[k_bins - 1] * (0.5 * dt_bin))
    for b in range(k_bins - 2, -1, -1):
        w_avg = 0.5 * (omegas[b] + omegas[b + 1])
        r_bins[b] = r_bins[b + 1] @ rodrigues(-w_avg * dt_bin)

    bin_idx = np.clip(((times - t_start) / dt_bin).astype(np.int64), 0, k_bins - 1)
    out = np.empty_like(points, dtype=np.float64)
    pts64 = np.asarray(points, dtype=np.float64)
    for b in range(k_bins):
        mask = bin_idx == b
        if np.any(mask):
            out[mask] = pts64[mask] @ r_bins[b].T
    return out, True


class ImuRingWriter:
    """Lock-free seqlock-per-slot writer backed by a fixed-size numpy memmap."""

    def __init__(self, path, slots=SLOTS):
        self.path = Path(path)
        self.slots = int(slots)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._buf = np.memmap(self.path, dtype=np.float64, mode="w+", shape=(self.slots, COLS))
        self._buf[:] = 0.0
        self._buf.flush()
        self._seq = 0

    def push(self, stamp_s, gx, gy, gz):
        self._seq += 1
        seq = float(self._seq)
        idx = (self._seq - 1) % self.slots
        row = self._buf[idx]
        row[0] = seq
        row[1] = float(stamp_s)
        row[2] = float(gx)
        row[3] = float(gy)
        row[4] = float(gz)
        row[5] = seq

    def close(self):
        if getattr(self, "_buf", None) is not None:
            self._buf.flush()
            self._buf = None


class ImuRingReader:
    """Tear-free reader for ImuRingWriter's shared-memory ring buffer."""

    def __init__(self, path, slots=SLOTS):
        self.path = Path(path)
        self.slots = int(slots)
        self._buf = None

    def _ensure_open(self):
        if self._buf is not None:
            return True
        if not self.path.is_file():
            return False
        expected_bytes = self.slots * COLS * 8
        if self.path.stat().st_size < expected_bytes:
            return False
        self._buf = np.memmap(self.path, dtype=np.float64, mode="r", shape=(self.slots, COLS))
        return True

    def read_window(self, t_start, t_end, pad_s=0.05):
        if not self._ensure_open():
            return None
        snap = np.array(self._buf, copy=True)
        valid = (snap[:, 0] > 0.0) & (snap[:, 0] == snap[:, 5])
        if not np.any(valid):
            return None
        rows = snap[valid]
        in_win = (rows[:, 1] >= t_start - pad_s) & (rows[:, 1] <= t_end + pad_s)
        if not np.any(in_win):
            return None
        selected = rows[in_win, 1:5]
        order = np.argsort(selected[:, 0], kind="mergesort")
        return selected[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, help="Shared-memory ring file path, e.g. /dev/shm/go2w_imu_ring.bin")
    parser.add_argument("--topic", default="/lowstate", help="Unitree LowState ROS 2 topic on Domain 0")
    parser.add_argument("--decimate", type=int, default=2, help="Write every Nth /lowstate sample (~225 Hz when N=2)")
    parser.add_argument("--seconds", type=float, default=0.0, help="Run duration in seconds (0 = until interrupted)")
    args = parser.parse_args()

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from unitree_go.msg import LowState

    writer = ImuRingWriter(args.path)
    decimate = max(1, int(args.decimate))
    counter = 0
    rclpy.init()
    node = rclpy.create_node("go2w_imu_ring_bridge")

    def receive(msg):
        nonlocal counter
        counter += 1
        if counter % decimate != 0:
            return
        stamp_s = node.get_clock().now().nanoseconds * 1e-9
        g = msg.imu_state.gyroscope
        writer.push(stamp_s, g[0], g[1], g[2])

    node.create_subscription(LowState, args.topic, receive, qos_profile_sensor_data)
    try:
        if args.seconds > 0:
            until = monotonic() + args.seconds
            while rclpy.ok() and monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.05)
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
