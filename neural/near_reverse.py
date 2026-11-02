"""Immediate close-obstacle response; release only after two fresh clear scans."""
import math


class NearReverse:
    def __init__(self, margin=.09):
        self.margin = margin
        self.active = False
        self.clear_scans = 0
        self.last_stamp = None

    def update(self, distance, entry, stamp):
        if distance < entry:
            self.active = True
            self.clear_scans = 0
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return self.active
        self.last_stamp = stamp
        if self.active:
            self.clear_scans = self.clear_scans + 1 if math.isfinite(distance) and distance > entry + self.margin else 0
            if self.clear_scans >= 2:
                self.active = False
                self.clear_scans = 0
        return self.active
