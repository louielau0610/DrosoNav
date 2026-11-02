"""Diagnostic navigation stopwatch; times use the ROS simulation clock."""
class NavigationStatus:
    def __init__(self):
        self.goal = None
        self.state = "IDLE"
        self.started = None
        self.finished = None

    def elapsed(self, now):
        if self.started is None:
            return 0.0
        return max(0.0, (self.finished if self.finished is not None else now) - self.started)

    def cancel(self, now):
        if self.state == "RUNNING":
            self.finished = now
            self.state = "CANCELLED"

    def begin(self, goal, now):
        goal = tuple(goal)
        if self.goal != goal or self.state in ("IDLE", "CANCELLED") or (self.started is not None and now < self.started):
            self.goal = goal
            self.started = now
            self.finished = None
            self.state = "RUNNING"

    def arrive(self, now):
        if self.state == "RUNNING":
            self.finished = now
            self.state = "ARRIVED"
