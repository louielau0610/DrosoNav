"""No-lidar close-range recovery for the binocular DVS controller.

Visual expansion supplies the obstacle signal. Wheel odometry is used only to
recognize that a forward command has failed to move the robot; an immobile DVS
camera cannot continue generating events from a static obstacle.
"""


class VisionSafety:
    def __init__(self, reverse_seconds=0.9):
        self.reverse_seconds = reverse_seconds
        self.reverse_remaining = 0.0

    def reset(self):
        self.reverse_remaining = 0.0

    def update(self, front, stalled_seconds, previous_command, dt):
        self.reverse_remaining = max(0.0, self.reverse_remaining - dt)
        stalled_forward = stalled_seconds > 1.2 and previous_command > 0.05
        looming_while_stalled = stalled_seconds > 0.8 and front > 0.35
        if self.reverse_remaining == 0.0 and (stalled_forward or looming_while_stalled):
            self.reverse_remaining = self.reverse_seconds
        return self.reverse_remaining > 0.0
