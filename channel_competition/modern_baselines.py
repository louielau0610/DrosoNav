"""RSS Stage-2 controllers for the causal 10 Hz navigation interface."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from channel_competition.bio_navigation import BioNavigator, BioParameters
from channel_competition.classical_navigation import BaselineParameters, observed_route
from common.go2.geometry import FOOTPRINT


class CfCCell(nn.Module):
    """Default gated CfC equation, with a single narrow shared backbone."""

    def __init__(self, width):
        super().__init__()
        self.backbone = nn.Linear(2 * width, width)
        self.heads = nn.Linear(width, 4 * width)

    def forward(self, encoded, hidden, dt):
        shared = self.backbone(torch.cat((encoded, hidden), -1)).tanh()
        first, second, slope, offset = self.heads(shared).chunk(4, dim=-1)
        gate = torch.sigmoid(slope * dt + offset)
        return first.tanh() * (1 - gate) + second.tanh() * gate


def project_velocity(preferred, normals, bounds):
    """Minimize squared distance in 2D subject to normals @ point >= bounds.

    Adding a violated half-plane puts the optimum on its boundary line.
    Intersect that line with all preceding constraints before projecting.
    """
    point = preferred.copy()
    for i, (normal, bound) in enumerate(zip(normals, bounds)):
        if normal @ point >= bound - 1e-9:
            continue
        norm_sq = normal @ normal
        if norm_sq < 1e-20:
            return None
        origin = preferred + normal * ((bound - normal @ preferred) / norm_sq)
        tangent = np.array([-normal[1], normal[0]]) / np.sqrt(norm_sq)
        slopes = normals[:i] @ tangent
        offsets = bounds[:i] - normals[:i] @ origin
        if np.any((np.abs(slopes) <= 1e-10) & (offsets > 1e-9)):
            return None
        positive, negative = slopes > 1e-10, slopes < -1e-10
        low = np.max(offsets[positive] / slopes[positive], initial=-np.inf)
        high = np.min(offsets[negative] / slopes[negative], initial=np.inf)
        if low > high + 1e-9:
            return None
        point = origin + tangent * np.clip(0., low, high)
    return point


def box_discs(boxes):
    """Cover each oriented rectangle by enclosing discs on its longer axis."""
    centers, radii, velocities = [], [], []
    for x, y, hx, hy, yaw, vx, vy in boxes:
        major, minor = max(hx, hy), min(hx, hy)
        count = max(1, int(np.ceil(major / np.sqrt(.03 * (2 * minor + .03)))))
        segment = major / count
        along = (2 * np.arange(count) + 1 - count) * segment
        angle = yaw if hx >= hy else yaw + np.pi / 2
        axis = np.array([np.cos(angle), np.sin(angle)])
        centers.extend(np.array([x, y]) + along[:, None] * axis)
        radii.extend([np.hypot(segment, minor)] * count)
        velocities.extend([[vx, vy]] * count)
    return np.asarray(centers).reshape(-1, 2), np.asarray(radii), np.asarray(velocities).reshape(-1, 2)


def orca_planes(position, relative_velocity, radius, dt, horizon):
    """Outward unit normal and minimum velocity correction to the truncated VO."""
    dist_sq = (position * position).sum(1)
    overlapping = dist_sq <= radius**2
    inverse_time = np.where(overlapping, 1 / dt, 1 / horizon)
    w = relative_velocity - inverse_time[:, None] * position
    length = np.linalg.norm(w, axis=1)
    dot = (w * position).sum(1)
    circle = overlapping | ((dot < 0) & (dot**2 > radius**2 * length**2))
    normal = w / np.maximum(length[:, None], 1e-12)
    zero = length <= 1e-12
    normal[zero] = -position[zero] / np.maximum(np.sqrt(dist_sq[zero, None]), 1e-12)
    correction = radius * inverse_time - length
    legs = ~circle
    p, v, r = position[legs], relative_velocity[legs], radius[legs]
    sign = np.where(p[:, 0] * w[legs, 1] - p[:, 1] * w[legs, 0] > 0, 1., -1.)
    perpendicular = np.column_stack((-p[:, 1], p[:, 0]))
    tangent = (sign[:, None] * np.sqrt(dist_sq[legs] - r**2)[:, None] * p +
               r[:, None] * perpendicular) / dist_sq[legs, None]
    normal[legs] = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    correction[legs] = -(normal[legs] * v).sum(1)
    return normal, correction


def cone_planes(position, other_velocity, radius, twist, nominal, arm, dt):
    """Affine h_dot + h >= 0 for velocity-tracking unicycle accelerations.

    Each robot cover disc has body offset (arm, 0). Its inertial acceleration
    in body axes is (v_dot - arm*w*w, v*w + arm*w_dot).
    """
    v, w = twist
    jac = np.array([1., arm])
    rel = other_velocity - jac * twist
    radicand = (position * position).sum(1) - radius**2
    outside = radicand > 1e-8
    speed = np.linalg.norm(rel, axis=1)
    unit = rel / np.maximum(speed[:, None], 1e-12)
    rest = speed <= 1e-10
    departure = other_velocity[rest] - jac * nominal
    unit[rest] = departure / np.maximum(np.linalg.norm(departure, axis=1, keepdims=True), 1e-12)
    tangent_length = np.sqrt(np.maximum(radicand, 1e-8))
    derivative = position + tangent_length[:, None] * unit
    dot = (position * rel).sum(1)
    barrier = dot + speed * tangent_length
    drift = np.array([-arm * w * w, v * w]) - jac * twist / dt
    normals = -derivative * jac / dt
    bounds = derivative @ drift - speed**2 - speed * dot / tangent_length - barrier
    # The cone is undefined inside an inflated disc. Use a squared-distance
    # recovery barrier for those pairs in the shared-slack QP.
    normals[~outside] = -position[~outside] * jac
    bounds[~outside] = -(position[~outside] * other_velocity[~outside]).sum(1) - 0.5 * radicand[~outside]
    return normals, bounds


def regular_cone_planes(position, velocity, radius, twist, nominal, arm, dt, gain):
    """Collision cone with a differentiable lower bound on relative speed near rest.

    Compute h = p.q + (sqrt(q.q + eps^2) - eps) * sqrt(p.p - R^2).
    The control row represents h_dot + gain*h for the measured disc velocity.
    Inside the cover disc, use the distance barrier until the cone is defined again.
    """
    jac = np.array([1., arm])
    q = velocity - jac * twist
    radial = np.sum(position * position, axis=1) - radius**2
    tangent = np.sqrt(np.maximum(radial, 1e-8))
    eps = .01
    q2 = np.sum(q*q, axis=1)
    speed_norm = np.sqrt(q2 + eps**2)
    speed = q2 / (speed_norm + eps)
    dot = np.sum(position*q, axis=1)
    gradient = position + tangent[:, None] * q / speed_norm[:, None]
    barrier = dot + speed * tangent
    v, w = twist
    drift = np.array([-arm*w*w, v*w]) - jac*twist/dt
    normals = -gradient*jac/dt
    bounds = gradient @ drift - q2 - speed*dot/tangent - gain*barrier
    overlap = radial <= 1e-8
    normals[overlap] = -position[overlap]*jac
    bounds[overlap] = -(position[overlap]*velocity[overlap]).sum(1) - .5*gain*radial[overlap]
    return normals,bounds


def normalized_rows(normals, bounds, scale):
    # Distance to a non-degenerate plane in (v, arm*w), in m/s. Constant rows
    # keep their original residual and can express a conflict at zero control authority.
    length = np.linalg.norm(normals/scale,axis=1)
    divisor = np.where(length > 1e-9, length, 1.)
    return normals/divisor[:,None], bounds/divisor


def minimax_velocity(nominal, scale, low, high, normals, bounds):
    """ORCA infeasible-case 3D linear program in two velocities and maximum violation.

    Actuator bounds remain hard. Among all minimum-violation points use the closest
    point to the preferred velocity. The third coordinate is slack in velocity units.
    """
    from scipy.optimize import linprog, OptimizeWarning
    import warnings

    scaled, rhs = normalized_rows(normals,bounds,scale)
    a = scaled / scale
    limits = list(zip(scale*low,scale*high)) + [(0.,None)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        lp = linprog([0.,0.,1.], A_ub=np.column_stack((-a,-np.ones(len(rhs)))), b_ub=-rhs,
                     bounds=limits,method="highs",options={"threads":1})
    if not lp.success:
        raise ArithmeticError(lp.message)
    relaxation = max(lp.x[2], (rhs-a@lp.x[:2]).max(initial=0.))
    hard = np.vstack((np.eye(2),-np.eye(2)))
    target = project_velocity(nominal*scale,np.vstack((hard,a)),
                              np.r_[scale*low,-scale*high,rhs-relaxation-1e-9])
    if target is None:
        target = lp.x[:2]
    return np.clip(target / scale, low, high)


@dataclass(frozen=True)
class PlannerTuning:
    margin: float = .02
    horizon: float = 2.4
    slack_penalty: float = 10.
    barrier_gain: float = 1.


def soft_velocity(nominal, scale, low, high, normals, bounds, penalty):
    """Exact shared-slack QP by incremental Euclidean projection in three dimensions.

    On a violated plane the new optimum lies on that plane. Project prior
    inequalities into its two-dimensional tangent space and solve there.
    """
    weight = np.r_[scale, np.sqrt(penalty)]
    preferred = np.r_[scale * nominal, 0.]
    planes = np.vstack((np.eye(3), -np.eye(3)[:2],
                        np.column_stack((normals, np.ones(len(bounds)))))) / weight
    rhs = np.r_[low, 0., -high, bounds]
    norms = np.linalg.norm(planes, axis=1)
    planes /= norms[:, None]
    rhs /= norms
    point = preferred.copy()
    for i in range(len(rhs)):
        n = planes[i]
        if n @ point >= rhs[i] - 1e-10:
            continue
        origin = preferred + n * (rhs[i] - n @ preferred)
        tangent = np.cross(n, np.eye(3)[abs(n).argmin()])
        tangent /= np.linalg.norm(tangent)
        basis = np.column_stack((tangent, np.cross(n, tangent)))
        coordinates = project_velocity(np.zeros(2), planes[:i] @ basis, rhs[:i] - planes[:i] @ origin)
        if coordinates is None:
            raise ArithmeticError("Numerical failure in shared-slack projection")
        point = origin + basis @ coordinates
    action = point[:2] / scale
    return action, max(0., (bounds - normals @ action).max(initial=0.))


class LocalPlanner:
    def __init__(self, course, method, tuning=None):
        self.course = course
        self.p = BioParameters()
        self.settings = BaselineParameters()
        self.tuning = PlannerTuning(**(tuning or {}))
        self.method = method
        self.route = None
        self.until_replan = 0
        self.infeasible = 0
        self.slack_active = 0
        self.hard_satisfied = 0

    def initial(self, batch):
        return ()

    def preferred(self, pose, rotation, boxes):
        if self.until_replan == 0:
            world = boxes.copy()
            world[:, :2] = boxes[:, :2] @ rotation.T + pose[:2]
            world[:, 4] += pose[2]
            self.route = observed_route(pose[:2], self.course.goal[:2], world, self.course.limits,
                                        self.settings.route_resolution_m, self.tuning.margin)
            self.until_replan = round(self.settings.route_replan_s / self.p.step_s)
        self.until_replan -= 1
        target = self.course.goal[:2]
        if self.route is not None and len(self.route) > 1:
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.route, axis=0), axis=1))]
            nearest = np.linalg.norm(self.route - pose[:2], axis=1).argmin()
            target = np.array([np.interp(arc[nearest] + .75, arc, axis) for axis in self.route.T])
        relative = (target - pose[:2]) @ rotation
        angle = np.arctan2(relative[1], relative[0])
        return np.array([self.settings.cruise_mps * max(0., np.cos(angle)),
                         np.clip(2 * angle, -self.p.turn_limit_rps, self.p.turn_limit_rps)])

    def command(self, pose, ego, objects, dt):
        p = self.p
        c, s = np.cos(pose[2]), np.sin(pose[2])
        rotation = np.array([[c, -s], [s, c]])
        rows = objects[objects[:, 7] > 0]
        velocity = rows[:, 2:4] * 1.2
        centers = rows[:, :2] * 4 + velocity * (2 * rows[:, 5:6])
        yaw = .5 * np.arctan2(rows[:, 10], rows[:, 11])
        boxes = np.column_stack((centers, rows[:, 8:10], yaw, velocity))
        nominal = self.preferred(pose, rotation, boxes)
        twist = ego[4:6] * np.array([.75, 1.1])
        low = np.array([-p.reverse_limit_mps, -p.turn_limit_rps])
        high = np.array([p.forward_limit_mps, p.turn_limit_rps])
        if self.method in ("c3bf_qp", "c3bf_qp_cal"):
            delta = dt * np.array([self.settings.linear_acceleration, self.settings.angular_acceleration])
            low = np.clip(twist - delta, low, high)
            high = np.clip(twist + delta, [-p.reverse_limit_mps, -p.turn_limit_rps], high)
        normals, bounds = [np.eye(2), -np.eye(2)], [low, -high]
        # Inward boundary velocity for every footprint corner (distance CBF).
        lx, hx, ly, hy = self.course.limits
        inward = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        offsets = np.array([lx, -hx, ly, -hy]) + self.tuning.margin
        for x, y in ([x, y] for x in (-FOOTPRINT[0], FOOTPRINT[0]) for y in (-FOOTPRINT[1], FOOTPRINT[1])):
            corner = pose[:2] + rotation @ [x, y]
            normals.append(inward @ rotation @ np.array([[1., -y], [0., x]]))
            bounds.append(offsets - inward @ corner)
        points, radii, velocities = box_discs(boxes)
        half = FOOTPRINT[0] / 3
        radii += np.hypot(half, FOOTPRINT[1]) + self.tuning.margin
        for arm in (-2 * half, 0., 2 * half):
            position = points - [arm, 0.]
            if self.method in ("orca", "orca_3dlp"):
                jac = np.array([1., arm])
                current = jac * twist
                normal, correction = orca_planes(position, current - velocities, radii, dt,
                                                 self.tuning.horizon)
                normals.append(normal * jac)
                bounds.append(normal @ current + correction)
            else:
                if self.method == "c3bf_qp_cal":
                    normal, bound = regular_cone_planes(position, velocities, radii, twist, nominal, arm, dt,
                                                        self.tuning.barrier_gain)
                else:
                    normal, bound = cone_planes(position, velocities, radii, twist, nominal, arm, dt)
                normals.append(normal)
                bounds.append(bound)
        # QP metric is planar velocity at the forward cover-disc center.
        scale = np.array([1., 2 * half])
        if self.method in ("c3bf_qp", "c3bf_qp_cal"):
            rows,rhs = np.vstack(normals[2:]), np.concatenate(bounds[2:])
            if self.method == "c3bf_qp_cal":
                rows,rhs = normalized_rows(rows,rhs,scale)
            command, slack = soft_velocity(nominal, scale, low, high, rows,rhs,self.tuning.slack_penalty)
            self.slack_active += int(slack > 1e-4)
            self.hard_satisfied += int(np.all(command >= low - 1e-8) and np.all(command <= high + 1e-8))
            return command
        solution = project_velocity(nominal * scale, np.vstack(normals) / scale, np.concatenate(bounds))
        if solution is None:
            self.infeasible += 1
            if self.method == "orca_3dlp":
                return minimax_velocity(nominal,scale,low,high,np.vstack(normals[2:]),np.concatenate(bounds[2:]))
            return np.clip(np.zeros(2), low, high)
        return solution / scale


class ModernNavigator(BioNavigator):
    """Use exactly BioNavigator.observation and its decision clock and timer."""

    def __init__(self, course, method, tuning=None):
        self.setup(course, LocalPlanner(course, method, tuning), method, {}, None)

    def policy_step(self, pose, ego, objects, state, dt, generator):
        command = self.model.command(pose, ego[0].numpy(), objects[0].numpy(), dt)
        return torch.from_numpy(command[None]), state, {}

    def budget(self):
        return dict(architecture=self.model.method, trainable_parameters=0, controller_updates=self.updates,
                    infeasible_decisions=self.model.infeasible,
                    **(dict(slack_active=self.model.slack_active, hard_satisfied=self.model.hard_satisfied)
                       if self.model.method in ("c3bf_qp", "c3bf_qp_cal") else {}))
