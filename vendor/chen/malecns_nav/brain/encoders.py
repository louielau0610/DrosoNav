"""Sensory encoders: robot sensors -> external drive onto connectome neurons.

Perception layer of the loop.  Nothing here is learned; the encoders only map
a physical quantity onto the neurons that biologically respond to it:

* ``VisualEncoder`` — a 2-D LiDAR scan is turned into a *looming* signal on the
  retinotopic lobula columnar neurons (LC4/LPLC2/LC6/LPLC1): the closer an
  obstacle in a neuron's receptive field, and the faster it approaches, the
  stronger the drive.  LC16 (``vis_near``) only receives the frontal close-range
  part of the signal.
* ``RingEncoder`` — a scalar angle (robot heading, or allocentric goal bearing)
  becomes a von-Mises bump over a ring of neurons (EPG wedges, FC2 columns).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wrap_deg(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


@dataclass
class ScanFeatures:
    """Per-ray features derived from consecutive LiDAR scans."""
    d_near_m: float = 0.35      # nearness saturates (=1) at this range
    d_far_m: float = 2.0        # nearness is 0 beyond this range
    expansion_gain_s: float = 0.8   # scales d(nearness)/dt (per second)
    near_exponent: float = 1.5

    def __post_init__(self):
        self._prev_near = None

    def reset(self):
        self._prev_near = None

    def __call__(self, ranges: np.ndarray, dt_s: float, yaw_change_rad: float = 0.0):
        """``yaw_change_rad``: robot rotation since the previous scan. The previous
        nearness profile is rotated by it before differencing, so self-rotation
        does not register as expansion (an efference-copy-like correction)."""
        r = np.asarray(ranges, dtype=float).copy()
        r[~np.isfinite(r)] = np.inf
        near = np.clip((self.d_far_m - r) / (self.d_far_m - self.d_near_m), 0.0, 1.0)
        near = near ** self.near_exponent           # >1 emphasises close objects
        if self._prev_near is None or dt_s <= 0 or len(self._prev_near) != len(near):
            exp = np.zeros_like(near)
        else:
            prev = self._prev_near
            if yaw_change_rad:
                # rays are ordered by azimuth; a yaw change of +d moves the world by -d in the robot frame
                shift = int(round(-np.degrees(yaw_change_rad) / (360.0 / len(near))))
                prev = np.roll(prev, shift)
            exp = np.clip((near - prev) / dt_s * self.expansion_gain_s, 0.0, 1.5)
        self._prev_near = near
        return near, exp


class VisualEncoder:
    """Project per-ray nearness/expansion onto neurons with receptive-field azimuths.

    ``rf_az_deg`` : preferred azimuth of each target neuron (0 = ahead, +ve = left)
    ``ray_az_deg``: azimuth of each LiDAR ray in the robot frame
    """

    def __init__(self, rf_az_deg: np.ndarray, ray_az_deg: np.ndarray,
                 rf_sigma_deg: float = 14.0, gain_near: float = 1.0,
                 gain_exp: float = 1.0, fov_deg: float = 170.0):
        rf = wrap_deg(rf_az_deg)[:, None]
        ray = wrap_deg(ray_az_deg)[None, :]
        d = np.abs(wrap_deg(rf - ray))
        K = np.exp(-0.5 * (d / rf_sigma_deg) ** 2)
        K[:, np.abs(ray[0]) > fov_deg] = 0.0             # no eyes in the back
        K /= np.maximum(K.sum(axis=1, keepdims=True), 1e-9)   # normalise per neuron
        self.K = K
        self.gain_near = gain_near
        self.gain_exp = gain_exp

    def __call__(self, near: np.ndarray, exp: np.ndarray) -> np.ndarray:
        return self.K @ (self.gain_near * near + self.gain_exp * exp)


class RingEncoder:
    """Von-Mises bump of drive over ring neurons at preferred angles ``theta_deg``."""

    def __init__(self, theta_deg: np.ndarray, kappa: float = 4.0, gain: float = 1.0):
        self.theta = np.deg2rad(wrap_deg(theta_deg))
        self.kappa = kappa
        self.gain = gain

    def __call__(self, angle_rad: float) -> np.ndarray:
        return self.gain * np.exp(self.kappa * (np.cos(self.theta - angle_rad) - 1.0))

    def decode(self, activity: np.ndarray) -> float:
        """Population-vector decode of a bump (rad)."""
        if activity.sum() <= 0:
            return float("nan")
        return float(np.arctan2((activity * np.sin(self.theta)).sum(),
                                (activity * np.cos(self.theta)).sum()))
