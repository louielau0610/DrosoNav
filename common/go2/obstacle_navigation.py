"""Known-map detour and capability-conditioned speed planning for the pilot.

Geometry and limits are task design choices, not a new planning algorithm.
All tracking, terminal maneuvers and low-level execution reuse the common base.
"""
import numpy as np

from common.go2.coordination_task import FOOTPRINT, rectangle, polygon_clearance
from common.go2.navigation import DT, TerminalPathTracker, wrap


class Detour:
    def __init__(self, mirror=1, scale=1.):
        x = np.linspace(0., 8., 801)
        phase = np.clip((x-.6)/6.2, 0., 1.)
        y = mirror*1.65*np.sin(np.pi*phase)**4
        xy = scale*np.column_stack([x, y])
        first = np.gradient(xy, axis=0)
        second = np.gradient(first, axis=0)
        self.curvature = (first[:, 0]*second[:, 1]-first[:, 1]*second[:, 0])/np.linalg.norm(first, axis=1)**3
        self.pose = np.column_stack([xy, np.arctan2(first[:, 1], first[:, 0])])
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        self.goal = self.pose[-1].copy()
        self.obstacles = [dict(name='island', center=[3.7*scale, 0.], half_size=[.50*scale, .60*scale], yaw=0.),
            dict(name='parking_cap', center=[8.*scale+FOOTPRINT[0]+.34, 0.], half_size=[.06, .9], yaw=0.)]
        self.polygons = [rectangle(o['center'], o['half_size'], o['yaw']) for o in self.obstacles]
        self.limits = [-1., 8.*scale+1.3, -3.3*scale, 3.3*scale]

    def clearance(self, pose):
        body = rectangle(pose[:2], FOOTPRINT, pose[2])
        lx, hx, ly, hy = self.limits
        boundary = min(body[:, 0].min()-lx, hx-body[:, 0].max(), body[:, 1].min()-ly, hy-body[:, 1].max())
        return min(boundary, *(polygon_clearance(body, wall) for wall in self.polygons))


def require_legged_calibration(table):
    """Reject the retained wheel calibration before starting new physical runs."""
    if not table or any(row.get('platform') != 'go2' for row in table):
        raise ValueError('Go2 requires new legged calibration; Go2-W tables are frozen. '
                         'Run python -m channel_competition.legged_experiment --root <new-folder>.')


def capability_at(table, efficiency):
    """Diagnostic current physical parameter -> measured response envelope.

    This is a calibrated oracle interface, not access to future trajectories
    and not an assertion that leg motor torque efficiency equals body response.
    """
    points = sorted(table, key=lambda row: row['efficiency'])
    return {key: float(np.interp(efficiency, [p['efficiency'] for p in points], [p[key] for p in points]))
            for key in ('forward_mps', 'left_rps', 'right_rps', 'brake_mps2', 'delay_s')}


class CapabilityNavigator:
    def __init__(self, path, cruise=.6, safety_factor=.85):
        self.path, self.cruise, self.safety_factor = path, cruise, safety_factor
        self.tracker = TerminalPathTracker()
        # The physical pilot requires .6 s of true settling. A shared .8 s
        # observed dwell allows for localization/filter delay before stopping.
        self.tracker.terminal_parameters['settle_duration_s'] = .8
        self.index = 0
        self.terminal = False
        self.last = {}

    def command(self, pose, twist, capability):
        p = self.path
        end = min(len(p.pose), self.index+100)
        self.index += int(np.argmin(np.linalg.norm(p.pose[self.index:end, :2]-pose[:2], axis=1)))
        remaining = p.arc[-1]-p.arc[self.index]
        self.terminal |= remaining < .12
        if self.terminal:
            command = self.tracker.command(pose, p.goal, np.zeros(2), twist)
            speed = 0.
        else:
            stop = int(np.searchsorted(p.arc, p.arc[self.index]+1.4))
            ids = np.arange(self.index, min(len(p.arc), stop+1))
            curvature = p.curvature[ids]
            yaw_limit = np.where(curvature >= 0, capability['left_rps'], capability['right_rps'])
            limits = np.minimum(min(self.cruise, self.safety_factor*capability['forward_mps']),
                                self.safety_factor*yaw_limit/np.maximum(abs(curvature), .01))
            limits[ids == len(p.arc)-1] = 0.
            distance = np.maximum(0., p.arc[ids]-p.arc[self.index]-abs(twist[0])*capability['delay_s'])
            speed = float(np.min(np.sqrt(limits**2+2*self.safety_factor*capability['brake_mps2']*distance)))
            target = p.pose[self.index]
            # Ordinary tracking-error slowdown is shared by every comparator.
            speed *= max(.15, np.cos(wrap(target[2]-pose[2])))
            command = self.tracker.command(pose, target, np.array([speed, speed*p.curvature[self.index]]), twist)
        self.last = dict(index=self.index, remaining_m=remaining, planned_speed_mps=speed,
                         terminal=self.terminal, settled=self.tracker.settled)
        return command
