"""Identity/bearing observations, without a precomputed heading measurement.

This is an analytic omnidirectional landmark detector, not a camera pipeline.
World coordinates and visibility masks stay on the simulation side. A missing
frame differs from a received frame containing no visible landmarks.
"""

from collections import deque
import numpy as np

from drosonav.platform.go2.localization import DT, wrap


class LandmarkBearings:
    def __init__(self, seed, noise=0.015, period_steps=2, delay_steps=2):
        self.rng = np.random.default_rng(seed + 480031)
        self.noise, self.period, self.delay = noise, period_steps, delay_steps
        self.queue = deque()

    def sample(self, pose, step, landmarks, visible, offsets=None):
        """Environment-only API; returned packets have no world coordinates.

        Draw noise for every landmark at acquisition, including hidden ones,
        so changing visibility does not change paired sensor random streams.
        """
        if step % self.period == 0:
            observations = []
            for identity, xy in landmarks.items():
                delta = np.asarray(xy) - pose[:2]
                bearing = wrap(
                    np.arctan2(delta[1], delta[0])
                    - pose[2]
                    + self.rng.normal(0.0, self.noise)
                    + (offsets or {}).get(identity, 0.0)
                )
                if identity in visible:
                    observations.append(dict(identity=identity, bearing=float(bearing)))
            self.queue.append(dict(step=step, observations=observations))
        packets = []
        while self.queue and self.queue[0]["step"] <= step - self.delay:
            packets.append(self.queue.popleft())
        return packets


class BearingHistory:
    """Shared causal timestamp transport using only measured angular velocity.

    Phase is minus egocentric bearing: for a stationary distant cue, its
    derivative is positive heading velocity. No unknown world offset is added.
    Predictions use the previous gyro sample over the preceding interval.
    """

    def __init__(self):
        self.integral = 0.0
        self.integrals = {}
        self.previous_gyro = 0.0
        self.step = None
        self.frame = None

    def update(self, gyro, packets, step, bias=0.0):
        dt = 0.0 if self.step is None else (step - self.step) * DT
        velocity = self.previous_gyro - bias
        self.integral += self.previous_gyro * dt
        self.integrals[step] = self.integral
        self.integrals.pop(step - 20, None)
        if packets:
            self.frame = packets[-1]
        phases = {}
        age = 0.0
        if self.frame is not None:
            stamp = self.frame["step"]
            age = (step - stamp) * DT
            # Three missed 25 Hz frames expire the held observation.
            if age <= 0.12 + 1e-9:
                delta = self.integral - self.integrals[stamp] - bias * age
                phases = {
                    o["identity"]: float(wrap(-o["bearing"] + delta)) for o in self.frame["observations"]
                }
        self.previous_gyro, self.step = float(gyro), step
        return phases, bool(packets), age, dt, velocity
