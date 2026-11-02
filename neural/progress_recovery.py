"""Conservative odometry cancellation gate requesting the existing detour.

Goal distance alone cannot distinguish local oscillation from effective detouring.
Coordinates are already available odometry, used only as a relative displacement.
"""
import math


class ProgressRecovery:
    WINDOW = 8.0
    MIN_GAIN = 0.10
    MIN_PATH = 0.50
    MOVING_FRACTION = 0.60
    MAX_DISPLACEMENT_EFFICIENCY = 0.20
    MIN_SWITCHES = 4
    MIN_DIRECTION_PATH = 0.10
    BAD_WINDOWS = 4
    COOLDOWN = 12.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.time = self.cooldown_until = 0.0
        self.bad = 0
        self.last_gain = self.last_efficiency = None
        self.last_switches = 0
        self.last_class = "reset"
        self.clear_window()

    def clear_window(self):
        self.elapsed = self.path = self.moving = 0.0
        self.forward_path = self.reverse_path = 0.0
        self.switches = self.last_sign = 0
        self.start_distance = self.start_position = None

    def update(self, distance, speed, dt, detour_active=False, position=None, required_windows=None):
        self.time += dt
        if detour_active:
            self.cooldown_until = self.time + self.COOLDOWN
        if detour_active or self.time < self.cooldown_until:
            self.clear_window()
            self.bad = 0
            self.last_class = "detour_or_cooldown"
            return False
        if (position is None or len(position) != 2 or
                not all(math.isfinite(float(x)) for x in (*position, distance, speed))):
            self.clear_window()
            self.bad = 0
            self.last_class = "invalid_observation"
            return False
        if self.start_distance is None:
            self.start_distance = float(distance)
            self.start_position = tuple(float(x) for x in position)
        self.elapsed += dt
        self.path += abs(speed) * dt
        sign = 1 if speed > 0.03 else -1 if speed < -0.03 else 0
        if sign:
            self.moving += dt
            self.switches += int(self.last_sign != 0 and self.last_sign != sign)
            self.last_sign = sign
            if sign > 0:
                self.forward_path += abs(speed) * dt
            else:
                self.reverse_path += abs(speed) * dt
        if self.elapsed + 1e-9 < self.WINDOW:
            return False
        self.last_gain = self.start_distance - float(distance)
        displacement = math.hypot(position[0]-self.start_position[0],
                                  position[1]-self.start_position[1])
        self.last_efficiency = displacement / self.path if self.path else 0.0
        self.last_switches = self.switches
        sustained = (self.path >= self.MIN_PATH and
                     self.moving >= self.MOVING_FRACTION * self.elapsed)
        cancellation = (self.last_efficiency <= self.MAX_DISPLACEMENT_EFFICIENCY and
                        self.switches >= self.MIN_SWITCHES and
                        min(self.forward_path, self.reverse_path) >= self.MIN_DIRECTION_PATH)
        stalled = sustained and self.last_gain < self.MIN_GAIN and cancellation
        self.last_class = ("cancellation" if stalled else "net_progress" if self.last_gain >= self.MIN_GAIN
                           else "effective_displacement" if self.last_efficiency > self.MAX_DISPLACEMENT_EFFICIENCY
                           else "insufficient_reciprocation" if sustained else "insufficient_motion")
        self.bad = self.bad + 1 if stalled else 0
        self.clear_window()
        threshold = self.BAD_WINDOWS if required_windows is None else int(required_windows)
        if threshold not in (2, self.BAD_WINDOWS):
            raise ValueError("Unsupported confirmation window count")
        if self.bad < threshold:
            return False
        self.bad = 0
        self.cooldown_until = self.time + self.COOLDOWN
        self.last_class = "triggered_cancellation"
        return True

    def status(self):
        return dict(progress_window_s=self.elapsed, progress_last_gain=self.last_gain,
                    progress_bad_windows=self.bad,
                    progress_cooldown_s=max(0.0, self.cooldown_until-self.time),
                    progress_last_displacement_efficiency=self.last_efficiency,
                    progress_last_switches=self.last_switches,
                    progress_window_class=self.last_class)
