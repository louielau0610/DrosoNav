"""Ordinary course constraint from existing XY observations and past commands.

This is an explicit limited-side-slip assumption, not an extra compass. Only
forward, gently turning, nonoverlapping displacement windows are eligible.
Persistent lateral slip can violate the assumption even after these checks.
"""

from dataclasses import asdict, dataclass
import numpy as np

from drosonav.platform.go2.localization import DT, wrap


@dataclass
class CourseParameters:
    window_s: float = 0.8
    maximum_window_s: float = 1.6
    minimum_distance_m: float = 0.20
    minimum_command_mps: float = 0.15
    maximum_turn_rps: float = 0.22
    maximum_command_turn_rps: float = 0.25
    slip_std_rad: float = 0.04
    position_std_m: float = 0.004
    innovation_gate_rad: float = 0.25
    turn_gate: str = "instantaneous"


class MotionHeading:
    def __init__(self, parameters=None):
        self.p = parameters or CourseParameters()
        self.window = []
        self.accepted = self.rejected = 0
        self.last = {}

    def update(self, estimator, gyro, position, previous_command, step):
        self.last = dict(course_used=False, course_heading=np.nan)
        if position is None:
            self.window.clear()
            return self.last
        self.window.append(
            (step, np.asarray(position).copy(), float(gyro), np.asarray(previous_command).copy())
        )
        if (step - self.window[0][0]) * DT < self.p.window_s - 1e-10:
            return self.last
        samples = self.window
        elapsed = (samples[-1][0] - samples[0][0]) * DT
        displacement = samples[-1][1] - samples[0][1]
        distance = np.linalg.norm(displacement)
        rates = np.array([s[2] for s in samples])
        commands = np.array([s[3] for s in samples[1:]])
        bias = estimator.x[1]
        integral = np.r_[0.0, np.cumsum((rates[:-1] - bias) * DT)]
        # Legged gait can have large instantaneous yaw-rate oscillations with
        # little net rotation. Bound the entire integrated heading excursion,
        # not just the end-to-end turn, so a real turn-and-return still counts.
        gently_turning = (
            np.ptp(integral) <= self.p.maximum_turn_rps * elapsed
            if self.p.turn_gate == "excursion"
            else np.abs(rates).max() <= self.p.maximum_turn_rps
        )
        motion_eligible = (
            commands[:, 0].min() >= self.p.minimum_command_mps
            and np.abs(commands[:, 1]).max() <= self.p.maximum_command_turn_rps
            and gently_turning
        )
        # Slow forward approaches need more than .8 s to travel 20 cm. Keep
        # the same displacement/noise contract and extend only a valid segment.
        if motion_eligible and distance < self.p.minimum_distance_m and elapsed < self.p.maximum_window_s:
            return self.last
        self.window = [self.window[-1]]
        if not motion_eligible or distance < self.p.minimum_distance_m:
            return self.last
        # A constant-speed arc's chord points along its mean heading. The
        # trapezoid weights avoid counting the endpoints as full intervals.
        weights = np.ones(len(integral))
        weights[[0, -1]] = 0.5
        offset = integral[-1] - np.angle(np.sum(weights * np.exp(1j * integral)))
        course = float(wrap(np.arctan2(displacement[1], displacement[0]) + offset))
        error = float(wrap(course - estimator.x[0]))
        self.last["course_heading"] = course
        if abs(error) > self.p.innovation_gate_rad:
            self.rejected += 1
            return self.last
        variance = self.p.slip_std_rad**2 + 2 * self.p.position_std_m**2 / distance**2
        # Transported heading depends on the same unknown gyro bias.
        estimator.correct_heading(course, variance, elapsed / 2)
        self.accepted += 1
        self.last["course_used"] = True
        return self.last

    def budget(self):
        return dict(
            parameters=asdict(self.p),
            accepted=self.accepted,
            rejected=self.rejected,
            maximum_window_samples=round(self.p.maximum_window_s / DT) + 1,
            stored_numeric_values=len(self.window) * 6,
            scope="Timestamp, XY, gyro and two previous command components; Python overhead excluded.",
        )
