"""Shared simulated localization, trajectory tracker and bounded local modules.

The sensor boundary alone reads simulation pose. It explicitly represents an
ASSUMED external localization system, not verified Go2-W hardware sensing.
Controllers receive no simulation object, physical condition, phase or clock.
"""
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

DT = .02
ERROR_SCALE = np.array([.20, .40])
RESIDUAL_LIMIT = np.array([.25, .45])
COMMAND_LOW = np.array([-.25, -1.1])
COMMAND_HIGH = np.array([.90, 1.1])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass
class SensorConfig:
    period_steps: int = 2
    delay_steps: int = 2
    position_std_m: float = .002
    yaw_std_rad: float = .003
    gyro_std_rps: float = .008
    velocity_filter_s: float = .12


class Localization:
    """25 Hz pose, 40 ms latency, finite-difference velocity, 50 Hz gyro.

    Pose packets are timestamped and delayed before differentiation; no use of
    true base linear velocity. Constant-velocity prediction compensates packet
    age. Sensor RNG is independent of physics/controller and paired by seed.
    """
    def __init__(self, config, seed):
        self.config = config
        self.rng = np.random.default_rng(seed + 70001)
        self.queue = deque()
        self.last = None
        self.velocity_world = np.zeros(2)

    def update(self, pose, gyro_z, step):
        c = self.config
        if step % c.period_steps == 0:
            noisy = np.asarray(pose).copy()
            noisy[:2] += self.rng.normal(0, c.position_std_m, 2)
            noisy[2] = wrap(noisy[2] + self.rng.normal(0, c.yaw_std_rad))
            self.queue.append((step, noisy))
        while self.queue and self.queue[0][0] <= step - c.delay_steps:
            packet = self.queue.popleft()
            if self.last is not None:
                interval = (packet[0] - self.last[0]) * DT
                measured = (packet[1][:2] - self.last[1][:2]) / interval
                self.velocity_world += (1 - np.exp(-interval / c.velocity_filter_s)) * (
                    measured - self.velocity_world)
            self.last = packet
        gyro = gyro_z + self.rng.normal(0, c.gyro_std_rps)
        if self.last is None:
            return None
        age = (step - self.last[0]) * DT
        observed = self.last[1].copy()
        observed[:2] += age * self.velocity_world
        observed[2] = wrap(observed[2] + age * gyro)
        forward = np.array([np.cos(observed[2]), np.sin(observed[2])])
        return dict(pose=observed, twist=np.array([self.velocity_world @ forward, gyro]),
                    packet_age_s=age)


def sensor_reading(base):
    """Declared synthetic sensor boundary. Evaluation truth stays elsewhere."""
    rot = base.data.xmat[base.base_id].reshape(3, 3)
    pose = np.r_[base.data.qpos[:2], np.arctan2(rot[1, 0], rot[0, 0])]
    return pose, float(base.data.sensor("imu_gyro").data[2])


def reference(kind="develop"):
    """Known timed route with three stops; this is not a global planner."""
    duration = 26.
    n = round(duration / DT)
    poses = np.zeros((n + 1, 3))
    twists = np.zeros((n, 2))
    phases = []
    mirror = -1 if kind == "mirror" else 1
    speed_scale = 1.15 if kind == "fast" else (.85 if kind == "tight" else 1.)
    yaw_scale = 1.4 if kind == "tight" else (.8 if kind == "fast" else 1.)
    for i in range(n):
        t = i * DT
        if t < 1:
            phase, v, w = "stand", 0., 0.
        elif t < 5:
            phase, v, w = "straight", .6, 0.
        elif t < 8:
            phase, v, w = "stop1", 0., 0.
        elif t < 11:
            phase, v, w = "left", .5, .45
        elif t < 14:
            phase, v, w = "right", .5, -.45
        elif t < 17:
            phase, v, w = "stop2", 0., 0.
        elif t < 22:
            phase, v, w = "s_curve", .6, .55 * np.sin(2*np.pi*(t-17)/5)
        else:
            phase, v, w = "stop3", 0., 0.
        v *= speed_scale
        w *= mirror * yaw_scale
        twists[i] = [v, w]
        phases.append(phase)
        yaw = poses[i, 2]
        # Exact constant-twist integration over the reference interval.
        if abs(w) > 1e-10:
            delta = v/w * np.array([np.sin(yaw+w*DT)-np.sin(yaw),
                                    np.cos(yaw)-np.cos(yaw+w*DT)])
        else:
            delta = DT*v*np.array([np.cos(yaw), np.sin(yaw)])
        poses[i+1, :2] = poses[i, :2] + delta
        poses[i+1, 2] = wrap(yaw+w*DT)
    return poses, twists, phases


class PathTracker:
    """Shared body-frame pose feedback, fixed for all local comparators."""
    parameters = dict(longitudinal_gain=1.2, lateral_gain=3.0, heading_gain=2.0)

    def __init__(self, parameters=None):
        self.parameters = dict(type(self).parameters)
        if parameters:
            if set(parameters)-set(self.parameters):
                raise ValueError("unknown shared tracker parameter")
            self.parameters.update(parameters)

    def command(self, observed_pose, target_pose, target_twist):
        yaw = observed_pose[2]
        rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        ex, ey = rot @ (target_pose[:2]-observed_pose[:2])
        heading = wrap(target_pose[2]-yaw)
        v, w = target_twist
        p = self.parameters
        desired = np.array([v*np.cos(heading)+p["longitudinal_gain"]*ex,
                            w+p["lateral_gain"]*v*ey+p["heading_gain"]*np.sin(heading)])
        return np.clip(desired, COMMAND_LOW, COMMAND_HIGH)


class TerminalPathTracker(PathTracker):
    """Shared executable docking using a reverse approach and forward arrival.

    A body-center pivot is not assumed. A local cubic rolling path first puts
    the robot behind its goal; it then approaches along the final heading.
    The caller must check the rolling trajectory against local obstacles.
    Moving reference tracking and all LocalModule equations stay unchanged.
    """
    terminal_parameters = dict(settle_duration_s=.4, approach_distance_m=.70,
                               minimum_approach_distance_m=.18, lateral_approach_ratio=3.5,
                               reverse_speed_mps=.20, forward_speed_mps=.22,
                               path_lateral_gain=8., path_heading_gain=2.,
                               path_along_gain=1.2, turn_rate_rps=.45,
                               waypoint_tolerance_m=.075, hold_position_gain=1.5,
                               hold_integral_gain=.8, integral_limit=.14,
                               hold_filter_s=.12, hold_yaw_integral_gain=.5,
                               yaw_integral_limit=.20, hold_speed_limit_mps=.12)

    def __init__(self, parameters=None, completion_parameters=None):
        super().__init__(parameters)
        from common.go2w.completion import CompletionParameters
        self.completion = completion_parameters or CompletionParameters()
        self.terminal_parameters = dict(type(self).terminal_parameters)
        self.goal = None
        self.mode = "track"
        self.pose_integral = 0.
        self.good_duration = 0.
        self.brake_duration = 0.
        self.settled = False
        self.path = None
        self.progress = 0
        self.hold_error = np.zeros(2)
        self.yaw_integral = 0.
        self.last = {}

    def _plan_reverse(self, pose):
        p = self.terminal_parameters
        goal_forward = np.array([np.cos(self.goal[2]), np.sin(self.goal[2])])
        forward = np.array([np.cos(pose[2]), np.sin(pose[2])])
        goal_delta = pose[:2]-self.goal[:2]
        lateral = float(-np.sin(self.goal[2])*goal_delta[0]+np.cos(self.goal[2])*goal_delta[1])
        along = float(goal_forward @ goal_delta)
        approach = max(p["minimum_approach_distance_m"],
                       min(p["approach_distance_m"], p["lateral_approach_ratio"]*abs(lateral)),
                       np.sqrt(6*abs(lateral)*p["reverse_speed_mps"]/p["turn_rate_rps"]),
                       -along+.15)
        self.approach_point = self.goal[:2]-approach*goal_forward
        tangent = max(.04, np.linalg.norm(self.approach_point-pose[:2])/3)
        controls = np.array([pose[:2], pose[:2]-tangent*forward,
                             self.approach_point+tangent*goal_forward, self.approach_point])
        t = np.linspace(0., 1., 151)[:, None]
        xy = (1-t)**3*controls[0]+3*(1-t)**2*t*controls[1]+3*(1-t)*t*t*controls[2]+t**3*controls[3]
        derivative = 3*(1-t)**2*(controls[1]-controls[0])+6*(1-t)*t*(controls[2]-controls[1])+3*t*t*(controls[3]-controls[2])
        second = 6*(1-t)*(controls[2]-2*controls[1]+controls[0])+6*t*(controls[3]-2*controls[2]+controls[1])
        norm = np.linalg.norm(derivative, axis=1)
        curvature = (derivative[:, 0]*second[:, 1]-derivative[:, 1]*second[:, 0])/np.maximum(norm, 1e-6)**3
        heading = wrap(np.arctan2(derivative[:, 1], derivative[:, 0])+np.pi)
        self.path = np.column_stack([xy, heading, curvature])
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        self.progress = 0
        self.pose_integral = 0.
        self.mode = "reverse_approach"

    def _plan_forward(self, pose):
        # Keep the final approach aligned with the requested heading. A short
        # cubic absorbs residual errors at the reverse waypoint continuously.
        p = self.terminal_parameters
        forward = np.array([np.cos(pose[2]), np.sin(pose[2])])
        goal_forward = np.array([np.cos(self.goal[2]), np.sin(self.goal[2])])
        distance = np.linalg.norm(self.goal[:2]-pose[:2])
        tangent = max(.04, distance/3)
        controls = np.array([pose[:2], pose[:2]+tangent*forward,
                             self.goal[:2]-tangent*goal_forward, self.goal[:2]])
        t = np.linspace(0., 1., 151)[:, None]
        xy = (1-t)**3*controls[0]+3*(1-t)**2*t*controls[1]+3*(1-t)*t*t*controls[2]+t**3*controls[3]
        derivative = 3*(1-t)**2*(controls[1]-controls[0])+6*(1-t)*t*(controls[2]-controls[1])+3*t*t*(controls[3]-controls[2])
        second = 6*(1-t)*(controls[2]-2*controls[1]+controls[0])+6*t*(controls[3]-2*controls[2]+controls[1])
        norm = np.linalg.norm(derivative, axis=1)
        curvature = (derivative[:, 0]*second[:, 1]-derivative[:, 1]*second[:, 0])/np.maximum(norm, 1e-6)**3
        heading = wrap(np.arctan2(derivative[:, 1], derivative[:, 0]))
        self.path = np.column_stack([xy, heading, curvature])
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        self.progress = 0
        self.pose_integral = 0.
        self.mode = "forward_arrival"

    def _choose_approach(self, pose, ex, ey, heading_error):
        # An already aligned final leg can be followed directly. A lateral
        # residual needs rolling room; pure along/heading errors do not.
        lateral_limit = .75*self.completion.position_control_m
        if abs(ey) < lateral_limit:
            self.mode = "hold"
            self.path = None
            self.hold_error = np.array([ex, heading_error])
            self.pose_integral = self.yaw_integral = 0.
        elif ex > max(.15, 3.5*abs(ey)) and abs(heading_error) < .35:
            self._plan_forward(pose)
        else:
            self._plan_reverse(pose)

    def command(self, observed_pose, target_pose, target_twist, observed_twist=None):
        if np.linalg.norm(target_twist) > 1e-8:
            self.goal = None
            self.mode = "track"
            self.pose_integral = self.good_duration = self.brake_duration = 0.
            self.yaw_integral = 0.
            self.settled = False
            self.last = dict(mode=self.mode, settled=False)
            return super().command(observed_pose, target_pose, target_twist)
        p = self.terminal_parameters
        measured = np.zeros(2) if observed_twist is None else np.asarray(observed_twist)
        pose = np.asarray(observed_pose)
        delta = np.asarray(target_pose[:2])-pose[:2]
        distance = float(np.linalg.norm(delta))
        yaw = pose[2]
        ex = float(np.cos(yaw)*delta[0]+np.sin(yaw)*delta[1])
        ey = float(-np.sin(yaw)*delta[0]+np.cos(yaw)*delta[1])
        heading_error = float(wrap(target_pose[2]-yaw))
        new_goal = self.goal is None or np.linalg.norm(self.goal[:2]-target_pose[:2]) > 1e-6 or abs(wrap(self.goal[2]-target_pose[2])) > 1e-6
        if new_goal:
            self.goal = np.asarray(target_pose).copy()
            self.mode = "brake"
            self.pose_integral = self.good_duration = self.brake_duration = 0.
            self.yaw_integral = 0.
            if (ex > max(.15, 3.5*abs(ey)) and abs(heading_error) < .35
                    and 0. <= measured[0] <= p['forward_speed_mps'] and abs(measured[1]) < .25):
                self._plan_forward(pose)
        if self.mode == "brake":
            self.brake_duration = self.brake_duration+DT if abs(measured[0]) < .06 and abs(measured[1]) < .12 else 0.
            self.pose_integral = float(np.clip(self.pose_integral-DT*p["hold_integral_gain"]*measured[0],
                                               -p["integral_limit"], p["integral_limit"]))
            v = np.clip(-measured[0]+self.pose_integral, -.20, .20)
            w = p["path_heading_gain"]*np.sin(heading_error)
            if self.brake_duration >= .20:
                self._choose_approach(pose, ex, ey, heading_error)
        if self.mode in ("reverse_approach", "forward_arrival"):
            # Monotone projection is restricted to a local path neighborhood.
            end = min(len(self.path), self.progress+35)
            nearest = int(np.argmin(np.linalg.norm(self.path[self.progress:end, :2]-pose[:2], axis=1)))+self.progress
            self.progress = nearest
            point = self.path[nearest]
            error = point[:2]-pose[:2]
            along = float(np.cos(yaw)*error[0]+np.sin(yaw)*error[1])
            lateral = float(-np.sin(yaw)*error[0]+np.cos(yaw)*error[1])
            h = float(wrap(point[2]-yaw))
            remaining = self.arc[-1]-self.arc[nearest]
            reverse = self.mode == "reverse_approach"
            speed = min(p["reverse_speed_mps"] if reverse else p["forward_speed_mps"], max(.04, remaining))
            speed = min(speed, p["turn_rate_rps"]/max(abs(point[3]), 1e-6))
            v_ref = -speed if reverse else speed
            base_v = v_ref*np.cos(h)+p["path_along_gain"]*along
            proposal = self.pose_integral+DT*p["hold_integral_gain"]*along
            if not ((base_v+proposal < COMMAND_LOW[0] and along < 0)
                    or (base_v+proposal > COMMAND_HIGH[0] and along > 0)):
                self.pose_integral = float(np.clip(proposal, -p["integral_limit"], p["integral_limit"]))
            v = base_v+self.pose_integral
            w = point[3]*abs(measured[0])+p["path_lateral_gain"]*v_ref*lateral+p["path_heading_gain"]*np.sin(h)
            endpoint_distance = float(np.linalg.norm(self.path[-1, :2]-pose[:2]))
            endpoint_along=float(np.array([np.cos(self.goal[2]),np.sin(self.goal[2])])@(self.path[-1,:2]-pose[:2]))
            # This is an approach waypoint, not the task goal. Once sufficient
            # reverse progress and heading are achieved, the forward cubic
            # absorbs lateral residuals; holding at its end cannot remove them.
            if reverse and (endpoint_distance < p["waypoint_tolerance_m"] or
                    (remaining < p["waypoint_tolerance_m"] and abs(endpoint_along) < p["waypoint_tolerance_m"])) and abs(wrap(self.goal[2]-yaw)) < .25:
                self._plan_forward(pose)
            elif not reverse and distance < self.completion.position_control_m and abs(ey) < .75*self.completion.position_control_m:
                self.mode = "hold"
                self.pose_integral = 0.
                self.hold_error = np.array([ex, heading_error])
                self.yaw_integral = 0.
            elif not reverse and remaining < self.completion.position_control_m and abs(ey) >= self.completion.position_control_m:
                self._choose_approach(pose, ex, ey, heading_error)
        elif self.mode == "hold":
            self.hold_error += (1-np.exp(-DT/p["hold_filter_s"]))*(np.array([ex, heading_error])-self.hold_error)
            self.pose_integral = float(np.clip(self.pose_integral+DT*p["hold_integral_gain"]*self.hold_error[0],
                                               -p["integral_limit"], p["integral_limit"]))
            self.yaw_integral = float(np.clip(self.yaw_integral+DT*p["hold_yaw_integral_gain"]*self.hold_error[1],
                                              -p["yaw_integral_limit"], p["yaw_integral_limit"]))
            v = np.clip(p["hold_position_gain"]*self.hold_error[0]+self.pose_integral,
                        -p["hold_speed_limit_mps"], p["hold_speed_limit_mps"])
            w = p["path_heading_gain"]*np.sin(self.hold_error[1])+self.yaw_integral
            if abs(ey) >= self.completion.position_control_m:
                self._choose_approach(pose, ex, ey, heading_error)
        good = (distance < self.completion.position_acceptance_m and abs(heading_error) < self.completion.heading_limit_rad
                and abs(measured[0]) < self.completion.speed_limit_mps and abs(measured[1]) < self.completion.yaw_rate_limit_rps)
        self.good_duration = self.good_duration+DT if good else 0.
        self.settled = self.good_duration >= p["settle_duration_s"]-1e-12
        self.last = dict(mode=self.mode, distance_m=distance, along_error_m=ex, lateral_error_m=ey,
                         heading_error_rad=heading_error, pose_integral=self.pose_integral,
                         yaw_integral=self.yaw_integral, settled=self.settled)
        return np.clip([v, np.clip(w, -p["turn_rate_rps"], p["turn_rate_rps"])], COMMAND_LOW, COMMAND_HIGH)


@dataclass
class LocalParameters:
    kp_v: float = .35
    kp_w: float = .35
    ki_v: float = .25
    ki_w: float = .25
    tau_output: float = .06
    tau_inhibitory: float = .18
    inhibition: float = 2.


class LocalModule:
    """A reduced sensory/opponent motif, not a full neural reconstruction.

    Per axis: I+ <- negative error, I- <- positive error; O+ <- positive
    error inhibited by I+, O- <- negative error inhibited by I-.
    tau dx = -x + (1-x) E - x I. Weak anatomical branches are omitted and
    both axes are symmetric engineering copies. A common anti-windup integral
    readout gives PI and nonlinear comparators the same bias compensation.
    """
    methods = ("path", "pi", "motif", "self_inhibited", "no_inhibition", "single_tau")

    def __init__(self, method, parameters=None):
        if method not in self.methods:
            raise ValueError(method)
        self.method = method
        self.p = parameters or LocalParameters()
        self.x = np.zeros((2, 4))  # I+, I-, O+, O-
        self.filtered = np.zeros(2)
        self.integral = np.zeros(2)
        self.last = {}

    def update(self, desired, measured):
        p = self.p
        error = np.clip(desired-measured, -2*ERROR_SCALE, 2*ERROR_SCALE)
        if self.method == "path":
            self.last = dict(error=error, signal=np.zeros(2), residual=np.zeros(2), saturated=False)
            return desired.copy()
        if self.method == "pi":
            self.filtered += (1-np.exp(-DT/p.tau_output))*(error-self.filtered)
            signal = self.filtered.copy()
        else:
            a = np.maximum(error/ERROR_SCALE, 0)
            b = np.maximum(-error/ERROR_SCALE, 0)
            tau_i = p.tau_output if self.method == "single_tau" else p.tau_inhibitory
            tau = np.array([tau_i, tau_i, p.tau_output, p.tau_output])
            for _ in range(4):
                E = np.column_stack([b, a, a, b])
                I = np.zeros_like(E)
                if self.method != "no_inhibition":
                    inhibitors = self.x[:, :2]
                    if self.method == "self_inhibited":
                        inhibitors = inhibitors[:, ::-1]
                    I[:, 2:] = p.inhibition*inhibitors
                decay = 1+E+I
                target = E/decay
                self.x = target+(self.x-target)*np.exp(-decay*(DT/4)/tau)
            signal = ERROR_SCALE*(self.x[:, 2]-self.x[:, 3])
        kp = np.array([p.kp_v, p.kp_w])
        ki = np.array([p.ki_v, p.ki_w])
        proposal = self.integral + DT*ki*error
        raw = kp*signal + proposal
        lower = np.maximum(-RESIDUAL_LIMIT, COMMAND_LOW-desired)
        upper = np.minimum(RESIDUAL_LIMIT, COMMAND_HIGH-desired)
        # Conditional integration at BOTH residual and public command limits.
        windup = ((raw > upper) & (error > 0)) | ((raw < lower) & (error < 0))
        self.integral = np.where(windup, self.integral, proposal)
        residual = np.clip(kp*signal+self.integral, lower, upper)
        self.last = dict(error=error, signal=signal, residual=residual,
                         saturated=bool(np.any(windup)))
        return desired+residual

    def metadata(self):
        tunable = {"path": 0, "pi": 5, "no_inhibition": 5, "single_tau": 6}.get(self.method, 7)
        states = {"path": 0, "pi": 4, "no_inhibition": 6}.get(self.method, 10)
        return dict(method=self.method, parameters=asdict(self.p),
                    active_tunable_parameters=tunable, active_dynamic_states=states,
                    nonlinear_state_storage=0 if self.method in ("path", "pi") else 8,
                    new_task_parameter_updates=0)
