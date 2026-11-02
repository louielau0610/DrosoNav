"""Full-scan reverse guard; car4wd centered lidar, 0.168 m footprint radius.
No map/contact input and no neural-state changes. Rotation is retained only
when all-direction clearance exceeds the circumscribed footprint + margin.
"""
import math
import numpy as np

def guard_reverse(scan, v, omega, age=0.0):
    info=dict(active=False,rear_min=None,all_min=None,reason='inactive')
    if v >= 0:
        return v,omega,info
    if scan is None or not math.isfinite(age) or age > .4 or age < -.05:
        return 0.,0.,dict(info,active=True,reason='stale_scan')
    angles=scan.angle_min+np.arange(len(scan.ranges))*scan.angle_increment
    angles=(angles+math.pi)%(2*math.pi)-math.pi
    ranges=np.asarray(scan.ranges,dtype=float)
    # +inf is a no-return; NaN / below-min returns cannot certify clearance.
    valid=(np.isfinite(ranges)&(ranges>scan.range_min))|np.isposinf(ranges)
    rear=np.abs(angles)>math.pi/2
    if not rear.any() or np.max(angles)<math.radians(170) or np.min(angles)>-math.radians(170) or not valid.all():
        return 0.,0.,dict(info,active=True,reason='incomplete_scan')
    rear_min=float(np.min(ranges[rear]));all_min=float(np.min(ranges))
    # Stop at 0.24 m; fade reverse speed over the next 0.10 m.
    scale=float(np.clip((rear_min-.24)/.10,0.,1.))
    guarded=v*scale
    turn=omega if all_min>.20 else 0.
    return guarded,turn,dict(active=scale<1 or turn!=omega,rear_min=rear_min,all_min=all_min,reason='rear_clearance' if scale<1 else 'rotation_clearance' if turn!=omega else 'clear')
