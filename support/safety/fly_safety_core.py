#!/usr/bin/env python3
"""ROS-independent, fail-closed arbitration for the single-car fly experiment."""
import math
import numpy as np
from fly_brain_core import HALF_LENGTH, HALF_WIDTH, apply_body_guard, body_extent, scan_angles


class FlySafety:
    REQUIRED = ('left', 'right', 'scan', 'odom', 'command')

    def __init__(self, sensor_timeout=0.5, command_timeout=0.3,
                 max_linear=0.4, max_angular=0.8, linear_accel=0.4,
                 angular_accel=1.2, future_tolerance=0.05, sweep_margin=0.10):
        values = (sensor_timeout, command_timeout, max_linear, max_angular,
                  linear_accel, angular_accel, future_tolerance, sweep_margin)
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError('Safety limits must be finite and positive')
        self.sensor_timeout, self.command_timeout = sensor_timeout, command_timeout
        self.max_linear, self.max_angular = max_linear, max_angular
        self.accels = (linear_accel, angular_accel)
        self.future_tolerance = future_tolerance
        self.sweep_radius = math.hypot(HALF_LENGTH, HALF_WIDTH) + sweep_margin
        self.samples = {}
        self.command = (0.0, 0.0)
        self.scan = None
        self.estop = False
        self.last_output = (0.0, 0.0)
        self.last_tick = None
        self.last_ros = None
        self.reason = 'waiting for sensors'

    def observe(self, name, stamp, received, valid=True):
        previous = self.samples.get(name)
        # Replayed messages must never refresh a watchdog, including paused /clock.
        if previous and stamp <= previous[0]:
            self.samples[name] = (previous[0], previous[1], False)
        else:
            self.samples[name] = (stamp, received, bool(valid))

    def set_command(self, linear, angular, stamp, received, valid=True):
        self.command = (linear, angular)
        self.observe('command', stamp, received,
                     valid and math.isfinite(linear) and math.isfinite(angular))

    def set_scan(self, ranges, angle_min, increment, range_min, range_max,
                 stamp, received):
        values = np.asarray(ranges, dtype=float)
        valid = (values.ndim == 1 and values.size >= 4
                 and all(math.isfinite(x) for x in (angle_min, increment, range_min, range_max))
                 and increment > 0 and 0 <= range_min < range_max
                 and range_max > self.sweep_radius
                 # A partial scan cannot certify reverse motion or body rotation.
                 and 2 * math.pi - 2 * increment <= values.size * increment <= 2 * math.pi + 2 * increment)
        if valid:
            valid = bool(np.all(np.isposinf(values) | (
                np.isfinite(values) & (values > 0) & (values >= range_min) & (values <= range_max))))
        self.scan = (np.minimum(values, range_max), angle_min, increment, range_min)
        self.observe('scan', stamp, received, valid)

    def set_estop(self, active):
        active = bool(active)
        if active != self.estop:
            # Require a command received after release, never replay a command
            # cached before or during the emergency stop.
            self.samples.pop('command', None)
            self.command = (0.0, 0.0)
        self.estop = active
        if active:
            self.stop('emergency stop')

    def stop(self, reason):
        self.reason = reason
        self.last_output = (0.0, 0.0)
        return self.last_output

    def evaluate(self, ros_now, monotonic_now):
        dt = 0.0 if self.last_tick is None else min(max(monotonic_now - self.last_tick, 0.0), 0.1)
        self.last_tick = monotonic_now
        if not math.isfinite(ros_now) or not math.isfinite(monotonic_now):
            return self.stop('invalid clock')
        if self.last_ros is not None and ros_now < self.last_ros:
            self.samples.clear()
        self.last_ros = ros_now
        if self.estop:
            return self.stop('emergency stop')
        for name in self.REQUIRED:
            sample = self.samples.get(name)
            timeout = self.command_timeout if name == 'command' else self.sensor_timeout
            if sample is None:
                return self.stop('missing ' + name)
            stamp, received, valid = sample
            if (not valid or not all(math.isfinite(x) for x in (stamp, received))
                    or stamp < 0 or not -self.future_tolerance <= ros_now - stamp <= timeout
                    or not 0 <= monotonic_now - received <= timeout):
                return self.stop('invalid or stale ' + name)
        linear = float(np.clip(self.command[0], -0.16, self.max_linear))
        angular = float(np.clip(self.command[1], -self.max_angular, self.max_angular))
        values, angle_min, increment, range_min = self.scan
        angles = scan_angles(values.size, angle_min, increment)
        if np.any(values <= body_extent(angles)):
            return self.stop('obstacle intersects footprint')
        guarded = apply_body_guard(linear, angular, values, angle_min, increment,
                                   self.max_linear, self.max_angular,
                                   range_min=max(0.0, range_min - 1e-9))
        linear = guarded[0]
        # The safety layer may suppress steering; it never creates a new maneuver.
        if guarded[1] * angular <= 0:
            angular = 0.0
        else:
            angular = math.copysign(min(abs(angular), abs(guarded[1])), angular)
        if np.min(values) <= self.sweep_radius:
            angular = 0.0
        target = (linear, angular)
        output = []
        for desired, previous, acceleration in zip(target, self.last_output, self.accels):
            # Emergency braking is immediate. Direction reversals pass through zero.
            if desired * previous < 0:
                actual = 0.0
            elif abs(desired) <= abs(previous):
                actual = desired
            else:
                actual = math.copysign(min(abs(desired), abs(previous) + acceleration * dt), desired)
            output.append(actual)
        self.last_output = tuple(output)
        self.reason = 'ready'
        return self.last_output
