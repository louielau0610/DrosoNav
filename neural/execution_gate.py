"""Opt-in, ROS-independent execution admission. No motor publisher here.
Derived from V04 steady-clock watchdog and car10 explicit actuation separation.
Geometry belongs to the selected V04 reference body, not a universal vehicle.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'support/safety'))
from fly_safety_core import FlySafety

class ExecutionGate(FlySafety):
    def __init__(self, sensor_mode='lidar', **kwargs):
        super().__init__(**kwargs)
        if sensor_mode not in ('lidar','dvs'): raise ValueError('Unknown sensor mode')
        self.REQUIRED = ('scan','odom','command') if sensor_mode=='lidar' else self.REQUIRED
        self.armed=False
    def arm(self, enabled):
        if bool(enabled)!=self.armed:
            self.samples.pop('command',None)
            self.command=(0.,0.)
        self.armed=bool(enabled)
    def evaluate(self, ros_now, monotonic_now):
        if not self.armed: return self.stop('disarmed')
        return super().evaluate(ros_now,monotonic_now)
