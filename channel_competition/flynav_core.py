"""Five differentiable navigation modules with six explicitly owned recurrent tensors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.bio_navigation import BioNavigator, BioParameters
from channel_competition.fly_navigation import (
    GoalComparator, MotionAnticipation, MotionEvidence, body_directional_field,
    frontal_motion_context, positive_parameter,
)
from channel_competition.object_motion import same_tracks, smooth_fraction
from channel_competition.spatial_navigation import directional_field
from common.go2.geometry import FOOTPRINT


@dataclass(frozen=True)
class FlyNavCoreConfig:
    units: int = 8
    source_aware_withdrawal: bool = True
    non_veto_yield_write: bool = True
    retain_yield_memory: bool = True
    global_clamp_ablation: bool = False
    unit_population_ablation: bool = False
    fixed_release_gate: float | None = None
    single_timescale_ablation: bool = False
    bilateral_sweep: bool = False
    no_intent_ablation: bool = False
    mask_only_yield_ablation: bool = False
    undirected_yield_trigger: bool = False
    m2_single_scale_ablation: bool = False
    m2_no_aperture_corridor_ablation: bool = False
    no_pfl3_ablation: bool = False
    no_mutual_inhibition_ablation: bool = False
    no_self_excitation_ablation: bool = False
    dynamic_v2: bool = False
    no_yield_retreat_ablation: bool = False
    no_yield_steering_ablation: bool = False


def columns():
    return (torch.arange(64) - 31.5) * (2.0 * math.pi / 64)


class SensoryFrontend(nn.Module):
    """Shared retinal and body fields, anticipated occupancy, brake and signed flow."""

    def __init__(self, angles, swept=False, padding_floor=False):
        super().__init__()
        self.padding_floor = padding_floor
        self.register_buffer("directions", torch.stack((angles.cos(), angles.sin()), -1))
        self.register_buffer("nominal_extent", torch.as_tensor(FOOTPRINT, dtype=torch.float32))
        offsets = [[0.0, 0.0], [0.22, 0.0], [-0.22, 0.0], [0.0, 0.20], [0.0, -0.20]]
        if swept:
            offsets.extend([[0.22, 0.20], [0.22, -0.20], [-0.22, 0.20], [-0.22, -0.20]])
        self.register_buffer("receptive_offsets", torch.tensor(offsets))
        self.evidence = MotionEvidence(angles)
        self.anticipation = MotionAnticipation()
        self.raw_padding_gain = positive_parameter(0.15 if padding_floor else 1.0, 2)
        self.raw_motion_normalization = positive_parameter(1.0)
        self.raw_frontal_width = positive_parameter(0.25)
        self.raw_body_motion_mix = nn.Parameter(torch.tensor(-0.4))

    def forward(self, ego, objects, body_extent=None):
        extent = self.nominal_extent if body_extent is None else body_extent
        gain = (1.0 + F.softplus(self.raw_padding_gain)) if self.padding_floor else F.softplus(self.raw_padding_gain)
        padding = extent * gain
        geometry = track_geometry(objects)
        yaw = geometry[2]
        retinal = directional_field(ego, objects, self.directions, include_motion=True, box_yaw=yaw)
        body = body_directional_field(
            ego, objects, self.directions, padding, boundaries=True,
            preserve_contact_direction=True, use_margin_uncertainty=True, box_yaw=yaw,
        )
        collision, evidence = self.evidence(retinal, ego)
        context = frontal_motion_context(ego, objects, True, padding, F.softplus(self.raw_frontal_width))
        forecast, brake, prediction = self.anticipation(
            ego, objects, self.directions, signed_context=context, body_extent=padding,
            body_mix=self.raw_body_motion_mix.sigmoid(), box_yaw=yaw,
        )
        flow = prediction["anticipated_velocity_columns"] / (
            1.0 + F.softplus(self.raw_motion_normalization) * prediction["anticipated_activity"][:, None]
        )
        return dict(
            retinal=retinal, body=body, extent=extent, collision=collision,
            surface=evidence["surface_columns"], frontal_context=context,
            forecast=F.softplus(self.anticipation.raw_local_gain) * forecast,
            brake=F.softplus(self.anticipation.raw_brake_gain) * brake, flow=flow,
            moving=prediction["motion_reliability"], approach=prediction["anticipated_body_risk"],
            horizon=F.softplus(self.anticipation.raw_horizon),
            width=F.softplus(self.anticipation.raw_width)[0],
            posture=postural_reception(ego, objects, extent, self.receptive_offsets, geometry), geometry=geometry,
        )


def rotate_components(x, y, angle):
    c, s = angle.cos(), angle.sin()
    return x * c + y * s, -x * s + y * c


def postural_reception(ego, objects, extent, receptive, geometry):
    """Clearance of small fore, aft and yaw receptive neighborhoods of the body."""
    shift, rotation = receptive.unbind(-1)
    center, _, yaw = geometry
    x = center[..., :1] - shift
    y = center[..., 1:2]
    hx, hy = (v[..., None] for v in objects[..., 8:10].unbind(-1))
    ex, ey = (v[..., None, None] for v in extent.unbind(-1))
    ax, ay = rotate_components(x, y, rotation)
    bx, by = rotate_components(x, y, yaw[..., None])
    angle = yaw[..., None] - rotation
    c, s = angle.cos().abs(), angle.sin().abs()
    gap = torch.stack((
        ax.abs() - ex - c * hx - s * hy,
        ay.abs() - ey - s * hx - c * hy,
        bx.abs() - hx - c * ex - s * ey,
        by.abs() - hy - s * ex - c * ey,
    ), -1).amax(-1)
    gap = torch.where(objects[..., 7:8] > 0, gap, 5.0).amin(1)
    cs, sn = ego[:, 3:4], ego[:, 2:3]
    c = (cs * rotation.cos() - sn * rotation.sin()).abs()
    s = (sn * rotation.cos() + cs * rotation.sin()).abs()
    body_x = c * ex.squeeze(-1) + s * ey.squeeze(-1)
    body_y = s * ex.squeeze(-1) + c * ey.squeeze(-1)
    boundary = torch.stack((
        10.0 * ego[:, 11:12] + shift * cs - body_x,
        10.0 * ego[:, 12:13] - shift * cs - body_x,
        3.0 * ego[:, 10:11] + shift * sn - body_y,
        3.0 * ego[:, 9:10] - shift * sn - body_y,
    ), -1).amin(-1)
    return torch.minimum(gap, boundary)


def oriented_span(half, yaw, direction):
    """Rectangle support about its center along a body-frame axis."""
    c, s = yaw.cos(), yaw.sin()
    x, y = direction.unbind(-1)
    return half[..., 0] * (c * x + s * y).abs() + half[..., 1] * (c * y - s * x).abs()


def track_geometry(objects):
    velocity = objects[..., 2:4] * 1.2
    age = objects[..., 5:6] * 2.0
    center = objects[..., :2] * 4.0 + age * velocity
    yaw = 0.5 * torch.atan2(objects[..., 10], objects[..., 11] + (objects[..., 7] == 0))
    return center, velocity, yaw


def critic_features(ego, senses, objects, recurrent_summary):
    """Causal value inputs. The actor never consumes a value estimate or reward map."""
    distance = torch.stack((senses["body"][:, 0], senses["retinal"][:, 0]), 1).reshape(-1, 2, 8, 8)
    forecast = senses["forecast"].reshape(-1, 8, 8).amax(-1)
    center, velocity, _ = senses["geometry"]
    speed = velocity.norm(dim=-1)
    axis = velocity / speed.clamp_min(1e-5)[..., None]
    normal = torch.stack((axis[..., 1].abs(), -axis[..., 0] * axis[..., 1].sign()), -1)
    attrs = torch.stack(((center * normal).sum(-1), -(center * axis).sum(-1), normal[..., 0],
                         speed, senses["moving"], senses["approach"], center[..., 0], center[..., 1]), -1)
    valid = objects[..., 7:8] > 0
    peak = torch.where(valid, attrs, -1e4).amax(1)
    peak = torch.where(valid.any(1), peak, 0.0)
    avg = (attrs * valid).sum(1) / valid.sum(1).clamp_min(1)
    return torch.cat((ego, distance.mean(-1).flatten(1), distance.amin(-1).flatten(1),
                      senses["posture"][:, :5], senses["brake"], forecast, peak, avg, recurrent_summary), -1).detach()


def value_network(recurrent_width):
    return nn.Sequential(nn.Linear(76 + recurrent_width, 128), nn.Tanh(), nn.Linear(128, 64),
                         nn.Tanh(), nn.Linear(64, 1))


class DirectionalCompetition(nn.Module):
    """Retain the population through competition, including its first two moments."""

    def __init__(self, angles, unit_population=False, legacy=False, corridor=True, smooth_sections=True, local_sections=True,
                 no_intent=False, single_scale=False, no_aperture_corridor=False, *, spatial_only=False, motion_corridor=False):
        super().__init__()
        directions = torch.stack((angles.cos(), angles.sin()), -1)
        self.register_buffer("directions", directions)
        self.register_buffer("similarity", directions @ directions.T)
        self.register_buffer("second_moments", (directions[:, :, None] * directions[:, None, :]).flatten(1))
        self.unit_population = unit_population
        self.no_intent = no_intent
        self.spatial_only = spatial_only
        self.single_scale = single_scale
        self.no_aperture_corridor = no_aperture_corridor
        self.raw_goal = positive_parameter(3.0)
        self.raw_hazard = positive_parameter(12.0)
        if not spatial_only:
            self.raw_intent = positive_parameter(7.0)
        self.raw_motion = positive_parameter(3.0)
        self.raw_spread = positive_parameter(0.22)
        self.legacy = legacy
        self.corridor = corridor and not legacy
        if self.corridor:
            self.raw_corridor_gain = positive_parameter(9.0)
        self.motion_corridor = motion_corridor and self.corridor
        if self.motion_corridor:
            self.raw_corridor_motion_veto = positive_parameter(2.0)
            with torch.no_grad():
                self.raw_motion.copy_(positive_parameter(5.0))
        self.smooth_sections = self.corridor and smooth_sections
        self.local_sections = self.smooth_sections and local_sections
        if self.local_sections:
            neighbors = (torch.arange(len(angles))[:, None] + torch.arange(-4, 5)) % len(angles)
            self.register_buffer("section_neighbors", neighbors)
        if self.smooth_sections:
            self.raw_section_width = positive_parameter(0.14)
        if not legacy:
            self.raw_sharp_spread = positive_parameter(0.065)
            self.raw_hazard_mix = nn.Parameter(torch.tensor(1.0))
            self.raw_aperture_gain = positive_parameter(9.0)
        self.raw_range = positive_parameter(0.85 if self.motion_corridor else 0.65)
        if not spatial_only:
            self.raw_floor = positive_parameter(0.20)
            self.raw_intent_target = positive_parameter(4.0, 2)
            self.intent_tau = nn.Parameter(torch.tensor(0.2))
            self.raw_end_hold = positive_parameter(12.0)

    def local_section_distance(self, intercept, cross, section):
        # Nine circular retinal columns centered on each candidate heading.
        delta = (intercept[..., None] - cross[:, self.section_neighbors]).abs()
        return (delta + 5.0*(1.0-section[:, self.section_neighbors])).amin(-1)

    def wall_progress(self, objects, senses, goal, lateral, geometry):
        center, _, yaw = geometry
        goal_axis, side_axis = goal[:, None], lateral[:, None]
        along = (center * goal_axis).sum(-1)
        across = (center * side_axis).sum(-1).abs()
        half = objects[..., 8:10]
        extent = senses["extent"]
        longitudinal = oriented_span(half, yaw, goal_axis) + (extent * goal.abs()).sum(-1)[:, None]
        transverse = oriented_span(half, yaw, side_axis) + (extent * lateral.abs()).sum(-1)[:, None]
        # Hold the bypass side while the tail has yet to pass a nearby wall end.
        uncleared = smooth_fraction(along + longitudinal, 0.0, 0.5)
        near = torch.exp(-(along - longitudinal - 1.0).relu() - (across - transverse).relu() / 0.75)
        connected = objects[..., 7] * (1.0 - senses["moving"])
        return (uncleared * near * connected).amax(-1, keepdim=True)

    def forward(self, ego, objects, senses, prior=None, sustained=None, geometry=None, dt=None, noise=None):
        target = 0.1 * torch.sinh(3.0 * ego[:, :2])
        goal = F.normalize(target, dim=-1, eps=1e-5)
        lateral = torch.stack((-goal[:, 1], goal[:, 0]), -1)
        alignment = goal @ self.directions.T
        side = lateral @ self.directions.T
        spread = F.softplus(self.raw_spread)
        kernel = torch.softmax((self.similarity - 1.0) / spread.square(), -1)
        body = senses["body"]
        surface = body[:, 4] * torch.exp(-5.0 * body[:, 0] / F.softplus(self.raw_range))
        hazard = (surface + 0.5 * senses["forecast"]) @ kernel.T
        if not self.legacy:
            sharp = ((self.similarity - 1.0) / F.softplus(self.raw_sharp_spread).square()).softmax(-1)
            # A boundary beyond the reference does not occlude it. Immediate contact
            # remains represented by posture and both body fields.
            beyond = smooth_fraction(5.0 * body[:, 0] - target.norm(dim=-1, keepdim=True), 0.0, 0.45)
            surface = surface * (1.0 - (1.0 - body[:, 5]) * beyond)
            if self.smooth_sections:
                near_limit = 1.0 - smooth_fraction(5.0 * body[:, 0], 0.22, 0.70)
                surface = surface * (body[:, 5] + (1.0 - body[:, 5]) * near_limit)
            combined = surface + 0.5 * senses["forecast"]
            sharp_hazard = combined @ sharp.T
            hazard = combined @ kernel.T
            if not self.single_scale:
                hazard = torch.lerp(hazard, sharp_hazard, self.raw_hazard_mix.sigmoid())
            raw_range = senses["retinal"][:, 0]
            depth = raw_range @ sharp.T
            # A deep ray flanked on BOTH sides by shorter rays describes an
            # aperture. A single visible end still supports the bypass memory.
            shoulders = torch.maximum(depth.roll(4, -1), depth.roll(-4, -1))
            prominence = (depth - shoulders).relu()
            aperture = alignment.clamp_min(0) * (0.10 * depth + prominence)
            if self.motion_corridor:
                # Suppress static doorway/corridor attraction along columns predicted to be occupied by movers.
                motion_clear = torch.exp(-F.softplus(self.raw_corridor_motion_veto) * (senses["forecast"] @ sharp.T))
                aperture = aperture * motion_clear
        attraction = F.softplus(self.raw_goal) * alignment
        goal_activity = attraction.softmax(-1)
        obstruction = (goal_activity * hazard).sum(-1, keepdim=True)
        lateral_flow = ((senses["flow"] * goal_activity[:, None]).sum(-1) * lateral).sum(-1, keepdim=True)
        logits = attraction - F.softplus(self.raw_hazard) * hazard - F.softplus(self.raw_motion) * lateral_flow * side
        if not self.legacy and not self.no_aperture_corridor:
            logits = logits + F.softplus(self.raw_aperture_gain) * aperture
        if self.corridor:
            # Radial range grows along a planar wall at oblique incidence.
            # Project onto the goal axis so a tangent ray cannot look deeper
            # than a genuine opening in that wall. Depth stops at the reference.
            progress = torch.minimum(5.0 * raw_range * alignment, target.norm(dim=-1, keepdim=True))
            if self.smooth_sections:
                near_ray = smooth_fraction(alignment, 0.48, 0.66) * senses["retinal"][:, 5]
                nearest = torch.lerp(torch.full_like(progress, 5.0), progress, near_ray).amin(-1, keepdim=True)
            else:
                near_ray = (alignment > 0.55) & (senses["retinal"][:, 4] > 0)
                nearest = torch.where(near_ray, progress, 5.0).amin(-1, keepdim=True)
            cross = 5.0 * raw_range * side
            station = nearest.clamp_min(0.20)
            intercept = station * side / alignment.clamp_min(0.12)
            # Retinal returns on the nearest transverse section delimit its
            # free intervals. Suppress columns within one body radius of them.
            if self.smooth_sections:
                transition = F.softplus(self.raw_section_width)
                section = smooth_fraction(progress, -0.15, 0.0) * (1.0 - smooth_fraction(
                    progress-nearest, 0.45-transition, 0.45+transition)) * senses["retinal"][:, 5]
                if self.local_sections:
                    distance = self.local_section_distance(intercept, cross, section)
                else:
                    separation = (intercept[:, :, None] - cross[:, None]).abs()
                    distance = (separation + 5.0*(1.0-section[:, None])).amin(-1)
            else:
                lateral_distance = (intercept[:, :, None] - cross[:, None]).abs()
                section = (progress > -0.15) & (progress < nearest + 0.45) & (senses["retinal"][:, 4] > 0)
                distance = torch.where(section[:, None], lateral_distance, 5.0).amin(-1)
            radius = senses["extent"][..., 1:2]
            fit = torch.sigmoid((distance - radius - 0.09) / 0.10)
            through = smooth_fraction(progress - nearest, 0.08, 0.55) @ sharp.T
            open_bearing = through * fit * alignment.clamp_min(0.0)
            if self.motion_corridor:
                open_bearing = open_bearing * motion_clear
            if not self.no_aperture_corridor:
                logits = logits + F.softplus(self.raw_corridor_gain) * open_bearing
        prechoice = logits.softmax(-1)
        unbiased = prechoice @ self.directions
        if self.spatial_only:
            fields = torch.stack((hazard, sharp_hazard, aperture, open_bearing), dim=1)
            return fields, F.normalize(unbiased, dim=-1, eps=1e-6)
        if self.unit_population:
            unbiased = F.normalize(unbiased, dim=-1, eps=1e-6)
            if not self.local_sections:
                logits = F.softplus(self.raw_goal) * (unbiased @ self.directions.T)
        gains = F.softplus(self.raw_intent_target)
        asymmetry = (unbiased * lateral).sum(-1, keepdim=True)
        dispersion = 0.0 if self.unit_population else (prechoice * side.square()).sum(-1, keepdim=True) - asymmetry.square()
        motor_choice = (sustained[:, 0] - sustained[:, 1]).mean(-1, keepdim=True)
        proposal = (gains[0] * asymmetry + 0.25 * gains[1] * motor_choice).tanh()
        hold = self.wall_progress(objects, senses, goal, lateral, geometry)
        tau = (0.15 + 1.85 * self.intent_tau.sigmoid()) * (1.0 + F.softplus(self.raw_end_hold) * hold * prior.abs().tanh())
        if not self.legacy:
            gap = (smooth_fraction(prominence, 0.10, 0.35) * smooth_fraction(alignment, 0.65, 0.95)
                   * (1.0 - smooth_fraction(sharp_hazard, 0.10, 0.45))).amax(-1, keepdim=True)
            blocked = smooth_fraction(obstruction, 0.045, 0.26) * (1.0 - gap)
            if self.corridor:
                near_wall = (senses["retinal"][:, 5] * alignment.clamp_min(0).pow(7)
                             * torch.exp(-5.0 * raw_range / 1.25)).amax(-1, keepdim=True)
                blocked = smooth_fraction(near_wall, 0.055, 0.30) * (1.0 - gap)
                centered = (open_bearing * smooth_fraction(alignment, 0.65, 0.92)).amax(-1, keepdim=True)
                blocked = blocked * (1.0 - centered)
            hold = hold * blocked
            tau = 0.09 + blocked * (0.15 + 1.85 * self.intent_tau.sigmoid()) * (
                1.0 + F.softplus(self.raw_end_hold) * hold * prior.abs().tanh())
            proposal = proposal * blocked
            noise = noise * blocked
        retention = torch.exp(-dt / tau)
        # Reparameterized Gaussian update for training and fixed-seed deployment.
        intent = retention * prior + (1.0 - retention) * proposal
        intent = intent + noise * 0.33 * (1.0 - retention.square()).clamp_min(1e-8).sqrt()
        bias = F.softplus(self.raw_intent) * obstruction * intent.tanh() * (1.0 + 0.3 * dispersion)
        if self.no_intent:
            intent = torch.zeros_like(prior)
            bias = torch.zeros_like(prior)
        if self.unit_population and self.local_sections:
            # A single bearing carries no directional dispersion. The histogram
            # below only visualizes its bearing and is never read by the motor.
            direction = F.normalize(unbiased + bias * lateral, dim=-1, eps=1e-6)
            vector = direction
            column = (direction @ self.directions.T).argmax(-1)
            population = F.one_hot(column, self.directions.shape[0]).to(direction.dtype)
            covariance = direction.new_zeros((direction.shape[0], 2, 2))
            covariance_lateral = torch.zeros_like(direction)
        else:
            population = (logits + bias * side).softmax(-1)
            vector = population @ self.directions
            covariance = (population @ self.second_moments).reshape(-1, 2, 2) - vector[:, :, None] * vector[:, None, :]
            covariance_lateral = (covariance @ lateral[:, :, None]).squeeze(-1)
            if self.unit_population:
                direction = F.normalize(vector, dim=-1, eps=1e-6)
            else:
                floor = F.softplus(self.raw_floor)
                direction = vector * ((1.0 + floor.square()) / (vector.square().sum(-1, keepdim=True) + floor.square())).sqrt()
        return direction, intent, dict(
            local_goal_population=population, local_goal_direction=direction, local_goal_resultant=vector,
            population_covariance=covariance, covariance_lateral=covariance_lateral,
            wall_progress_hold=hold, intent=intent, local_goal_hazard=obstruction,
            **({} if self.legacy else dict(aperture=aperture, sharp_hazard=sharp_hazard, clear_gap=gap)),
        )


class BilateralMotor(nn.Module):
    """DNa02 transient and DNa01 sustained steering with shared bilateral weights."""

    def __init__(self, angles, config, retreat=False, swept=False):
        super().__init__()
        n = config.units
        self.config = config
        self.swept = swept
        if swept:
            self.raw_sweep_reverse = positive_parameter(2.0)
        self.register_buffer("fore", angles.cos())
        self.register_buffer("tau_min", torch.tensor([[0.08], [0.25], [0.45]]))
        self.register_buffer("tau_span", torch.tensor([[0.12], [0.40], [1.05]]))
        self.raw_spatial = nn.Parameter(1.5 * angles[32:].cos() + 0.15 * torch.randn(n, 32))
        self.raw_goal_drive = positive_parameter(2.1, 2, n)
        self.raw_avoid_drive = positive_parameter(0.48, 2, n)
        self.raw_self = positive_parameter(0.4, n)
        self.raw_opponent = positive_parameter(0.4, n)
        self.raw_tau = nn.Parameter(torch.zeros(3, n))
        self.raw_turn = positive_parameter(1.25, 2, n)
        self.release = nn.Linear(6 * n + 4, n)
        self.travel_readout = nn.Linear(4 * n, 1, bias=False)
        self.raw_advance = positive_parameter(2.25)
        self.raw_brake = positive_parameter(2.0, 2)
        if config.dynamic_v2:
            self.raw_dynamic_brake = nn.Parameter(
                torch.tensor([math.log(math.expm1(2.0)), math.log(math.expm1(0.4))])
            )
        self.raw_pfl2_brake = positive_parameter(0.65)
        self.raw_turn_brake = positive_parameter(0.45)
        self.raw_velocity_feedback = positive_parameter(0.12)
        self.raw_yaw_feedback = positive_parameter(0.20)
        self.raw_postural_turn = positive_parameter(0.65, 2, n)
        self.retreat = retreat
        if retreat:
            self.raw_postural_retreat = positive_parameter(2.2)
            self.sensory_drive = nn.Linear(10, 2, bias=False)
            nn.init.zeros_(self.sensory_drive.weight)
        self.raw_postural_brake = positive_parameter(2.8)
        self.raw_contact_range = positive_parameter(0.14)
        with torch.no_grad():
            self.raw_goal_drive.add_(0.12 * torch.randn_like(self.raw_goal_drive))
            self.raw_tau.add_(0.25 * torch.randn_like(self.raw_tau))
            self.raw_self.add_(0.14 * torch.randn_like(self.raw_self))
            self.release.weight.mul_(0.25)
            self.release.bias.copy_(-1.2 + 0.2 * torch.randn(n))
            indices = torch.arange(n)
            self.release.weight[indices, indices] -= 1.0
            self.release.weight[indices, n + indices] += 1.0
            self.travel_readout.weight.mul_(0.12)

    def damp_turn(self, turn, senses):
        here, _, _, left, right = senses["posture"][:, :5].unbind(-1)
        contact_range = F.softplus(self.raw_contact_range)
        pressure = torch.exp(-here.relu() / contact_range)
        yaw_room = torch.where(turn >= 0.0, left, right)
        turn = turn * torch.exp(-F.softplus(self.raw_postural_brake) * pressure * (here - yaw_room).relu() / 0.20)
        if self.retreat:
            # A small change in angular clearance matters when the initial
            # body margin is only centimetres. Compare loss with remaining room.
            closing_sweep = (here - yaw_room).relu() / yaw_room.clamp_min(0.008)
            turn = turn / (1.0 + F.softplus(self.raw_postural_brake) * pressure * closing_sweep)
        return turn

    def forward(self, ego, senses, pfl3, advance, pfl2, direction, state, dt, *, apply_yaw_damp=True):
        fast, adaptation, sustained = state
        columns = senses["collision"]
        spatial = self.raw_spatial.softmax(-1).T
        same = torch.stack((columns[:, 32:] @ spatial, columns[:, :32].flip(-1) @ spatial), 1)
        opponent = same.flip(1)
        here, forward, reverse, left, right = senses["posture"][:, :5].unbind(-1)
        contact_range = F.softplus(self.raw_contact_range)
        pressure = torch.exp(-here.relu() / contact_range)
        torque = ((left - right) / contact_range).tanh() * pressure
        bilateral_torque = torch.stack((torque, -torque), -1)
        drive = F.softplus(self.raw_goal_drive)[None, :, None] * pfl3[:, None, :, None]
        drive = drive + F.softplus(self.raw_avoid_drive)[None, :, None] * (opponent - same)[:, None]
        drive = drive + F.softplus(self.raw_postural_turn)[None, :, None] * bilateral_torque[:, None, :, None]
        if self.retreat:
            left_field = senses["body"][:, 0, 32:].reshape(-1, 4, 8).mean(-1)
            right_field = senses["body"][:, 0, :32].flip(-1).reshape(-1, 4, 8).mean(-1)
            own = torch.stack((left_field, right_field), 1)
            bearing = torch.stack((direction[:, 1], -direction[:, 1]), -1)
            receptive = torch.cat((own, own.flip(1), bearing[..., None], bilateral_torque[..., None]), -1)
            drive = drive + self.sensory_drive(receptive).transpose(1, 2)[..., None]
        fast_drive, slow_drive = drive.unbind(1)
        fast_tau, adaptation_tau, slow_tau = (self.raw_tau.sigmoid() * self.tau_span + self.tau_min).unbind(0)
        fast = fast + (-dt / fast_tau).expm1().neg() * (fast_drive.tanh() - fast)
        adaptation = adaptation + (-dt / adaptation_tau).expm1().neg() * (fast - adaptation)
        transient = fast - adaptation
        body_range = 5.0 * senses["body"][:, 0]
        surface = torch.exp(-body_range / 0.32)
        fore = (surface * self.fore.clamp_min(0.0).pow(8)).amax(-1)
        aft = (surface * (-self.fore).clamp_min(0.0).pow(8)).amax(-1)
        static_fb = torch.stack((fore, aft), -1)
        front_back = static_fb + 0.60 * senses["brake"]
        common = torch.cat((front_back, ego[:, 4:5], ego[:, 6:7]), -1)
        release = self.release(torch.cat((
            fast_drive, fast_drive.flip(1), sustained, sustained.flip(1), same, opponent,
            common[:, None].expand(-1, 2, -1),
        ), -1)).sigmoid()
        if self.config.fixed_release_gate is not None:
            release = torch.full_like(release, self.config.fixed_release_gate)
        target = slow_drive
        if not self.config.no_self_excitation_ablation:
            target = target + F.softplus(self.raw_self) * sustained
        if not self.config.no_mutual_inhibition_ablation:
            target = target - F.softplus(self.raw_opponent) * sustained.flip(1)
        target = target.tanh()
        tau = slow_tau.lerp(fast_tau, release)
        sustained = sustained + (-dt / tau).expm1().neg() * (target - sustained)
        gains = F.softplus(self.raw_turn)
        turning = gains[1] * sustained
        if not self.config.single_timescale_ablation:
            turning = turning + gains[0] * transient
        turn = (0.25 + 0.75 * advance) * (turning[:, 0] - turning[:, 1]).mean(-1)
        turn = turn - F.softplus(self.raw_yaw_feedback) * ego[:, 5] * advance
        travel_features = torch.cat((
            fast.mean(1), adaptation.mean(1), sustained.mean(1), (sustained[:, 0] - sustained[:, 1]).abs(),
        ), -1)
        velocity_feedback = F.softplus(self.raw_velocity_feedback) * ego[:, 4]
        travel = F.softplus(self.raw_advance) * direction[:, 0] + self.travel_readout(travel_features).squeeze(-1)
        native = advance * travel - velocity_feedback
        if self.config.dynamic_v2:
            # Decouple dynamic anticipation braking from static narrow-door proximity braking,
            # and apply turning/PFL2 braking only to forward travel so active reverse step-back is not suppressed.
            turn_pfl2 = F.softplus(self.raw_pfl2_brake) * pfl2 + F.softplus(self.raw_turn_brake) * turn.abs()
            inhibition = (
                F.softplus(self.raw_brake) * static_fb
                + F.softplus(self.raw_dynamic_brake) * senses["brake"]
                + torch.stack((turn_pfl2, torch.zeros_like(turn_pfl2)), -1)
            )
        else:
            inhibition = F.softplus(self.raw_brake) * front_back + (
                F.softplus(self.raw_pfl2_brake) * pfl2 + F.softplus(self.raw_turn_brake) * turn.abs()
            )[:, None]
        approaching = (here[:, None] - torch.stack((forward, reverse), -1)).relu() / 0.22
        if self.retreat:
            # Opposed fore/aft receptors recruit the reverse motor population
            # when advancing closes clearance and backing up opens turning room.
            release_room = ((reverse - forward) / 0.22).clamp(-1.0, 1.0)
            native = native - F.softplus(self.raw_postural_retreat) * pressure * release_room
        if self.swept:
            fore_left, fore_right, aft_left, aft_right = senses["posture"][:, 5:].unbind(-1)
            side = (1.0 + (turn / 0.25).tanh()) * 0.5
            gain = F.softplus(self.raw_sweep_reverse) * pressure
            if self.config.bilateral_sweep:
                # A fore-left sweep can open room while a fore-right sweep
                # penetrates the corner. Rectify each receptor before pooling.
                scale = here.relu() + 0.2 * contact_range
                costs = ((here[:, None]-senses["posture"][:, 5:]).relu()/scale[:, None]).tanh()
                fl, fr, al, ar = costs.unbind(-1)
                forward_choice = 0.5 * (1.0 + native.tanh())
                turn = turn + gain * torch.lerp(ar-al, fr-fl, forward_choice)
                native = native + gain * torch.lerp(ar-fr, al-fl, side)
            else:
                fore_gap = torch.lerp(fore_right, fore_left, side)
                aft_gap = torch.lerp(aft_right, aft_left, side)
                closing = ((here-fore_gap).relu() / contact_range).tanh()
                native = native - gain * closing * ((aft_gap-fore_gap).relu()/contact_range).tanh()
        inhibition = inhibition + F.softplus(self.raw_postural_brake) * pressure[:, None] * approaching
        if apply_yaw_damp:
            yaw_room = torch.where(turn >= 0.0, left, right)
            turn = turn * torch.exp(-F.softplus(self.raw_postural_brake) * pressure * (here - yaw_room).relu() / 0.20)
            if self.retreat:
                # A small change in angular clearance matters when the initial
                # body margin is only centimetres. Compare loss with remaining room.
                closing_sweep = (here - yaw_room).relu() / yaw_room.clamp_min(0.008)
                turn = turn / (1.0 + F.softplus(self.raw_postural_brake) * pressure * closing_sweep)
        return native, turn, inhibition, (fast, adaptation, sustained), dict(
            fast=fast, adaptation=adaptation, sustained=sustained, release_gate=release,
            transient=transient, native_forward=native, motor_inhibition=inhibition,
        )


class TrackYieldModule(nn.Module):
    """Geometry, approach, motion background and opponent yield per observed track."""

    def __init__(self, config, parameters):
        super().__init__()
        self.config = config
        self.p = parameters
        self.raw_late_yield_gain = positive_parameter(2.3)
        self.raw_stop_gain = positive_parameter(0.55)
        self.raw_upstream_withdrawal = nn.Parameter(torch.tensor(2.0))
        self.raw_yield_tau = positive_parameter(0.40 if config.dynamic_v2 else 0.85)
        self.raw_approach_tau = positive_parameter(0.25)
        self.raw_background_tau = positive_parameter(1.9)
        self.raw_pass_gain = positive_parameter(0.28)
        self.raw_yield_brake = positive_parameter(1.0)
        self.raw_response_lag = positive_parameter(0.10 if config.dynamic_v2 else 0.19)
        if config.dynamic_v2:
            self.raw_gate_width = nn.Parameter(torch.tensor(0.0))
            self.raw_yield_retreat = positive_parameter(2.0)
            self.raw_pass_speed_ratio = nn.Parameter(torch.tensor(0.0))
            self.raw_yield_turn_gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, ego, objects, senses, geometry, old_keys, old_memory, native, dt, *, diagnostics=False):
        keys = objects[..., 12]
        matches = same_tracks(keys, old_keys)
        previous = matches.to(native.dtype) @ old_memory
        approach, background, past_yield = previous.unbind(-1)
        valid = objects[..., 7]
        moving = senses["moving"]
        approach = torch.lerp(approach, senses["approach"], (-dt / F.softplus(self.raw_approach_tau)).expm1().neg())
        background = torch.lerp(background, moving, (-dt / F.softplus(self.raw_background_tau)).expm1().neg())
        center, velocity, yaw = geometry
        speed = velocity.norm(dim=-1)
        axis = velocity / speed.clamp_min(1e-5)[..., None]
        normal = torch.stack((axis[..., 1].abs(), -axis[..., 0] * axis[..., 1].sign()), -1)
        normal_x = normal[..., 0]
        along = -(center * axis).sum(-1)
        across = (center * normal).sum(-1)
        half = objects[..., 8:10]
        extent = senses["extent"]
        extent = extent[:, None] if extent.ndim == 2 else extent
        span_n = oriented_span(half, yaw, normal) + (extent * normal.abs()).sum(-1)
        span_u = oriented_span(half, yaw, axis) + (extent * axis.abs()).sum(-1)
        width, horizon = senses["width"], senses["horizon"]
        vmax = self.p.forward_limit_mps
        forward = (0.75 * ego[:, 4:5]).clamp_min(0.0)
        lag = (0.14 + F.softplus(self.raw_response_lag)) if self.config.dynamic_v2 else F.softplus(self.raw_response_lag)
        if self.config.dynamic_v2:
            # Cover genuine shallow-oblique / head-on oncoming tracks ahead (x > 0, axis_x < 0, low normal_x)
            # without overriding oblique crossing obstacles already passed on their crossing normal (across < 0).
            oncoming = (
                (-axis[..., 0]).relu()
                * smooth_fraction(center[..., 0], 0.05, 0.45)
                * smooth_fraction(across + 0.20, 0.0, 0.20)
                * smooth_fraction(0.45 - normal_x, 0.0, 0.20)
            )
            forward_nx = torch.maximum(normal_x, oncoming)
            oncoming_blend = smooth_fraction(oncoming - normal_x, 0.0, 0.25)
            headon_span_n = half[..., 0] * yaw.cos().abs() + half[..., 1] * yaw.sin().abs() + extent[..., 0]
            eff_across = torch.lerp(across, center[..., 0], oncoming_blend)
            eff_span_n = torch.lerp(span_n, headon_span_n, oncoming_blend)
            eff_along = torch.lerp(along, center[..., 0].relu(), oncoming_blend)
            near, far, entry = eff_across - eff_span_n, eff_across + eff_span_n, eff_along - span_u
            holding = smooth_fraction(eff_along + span_u, 0.0, width) * smooth_fraction(far, 0.0, width)
            arrival = smooth_fraction(speed * horizon - entry, 0.0, width)
            eligible = smooth_fraction(vmax * forward_nx * horizon - near, 0.0, width) * arrival
            write_across = eff_across
            write_nx = forward_nx
            write_ax = torch.lerp(axis[..., 0], -torch.ones_like(axis[..., 0]), oncoming_blend)
            write_holding, write_eligible = holding, eligible
        else:
            near, far, entry = across - span_n, across + span_n, along - span_u
            holding = smooth_fraction(along + span_u, 0.0, width) * smooth_fraction(far, 0.0, width)
            arrival = smooth_fraction(speed * horizon - entry, 0.0, width)
            eligible = smooth_fraction(vmax * normal_x * horizon - near, 0.0, width) * arrival
            write_across, write_nx, write_ax = across, normal_x, axis[..., 0]
            write_holding, write_eligible = holding, eligible
        if self.config.undirected_yield_trigger:
            # Evaluate the same stop/late writer along the unsigned trajectory
            # normal. In this frame the tangent has zero forward projection.
            perpendicular = torch.stack((-axis[..., 1], axis[..., 0]), -1)
            write_across = (center * perpendicular).sum(-1).abs()
            span = oriented_span(half, yaw, perpendicular) + (extent * perpendicular.abs()).sum(-1)
            near, far = write_across - span, write_across + span
            write_nx, write_ax = torch.ones_like(normal_x), torch.zeros_like(normal_x)
            write_holding = smooth_fraction(along + span_u, 0.0, width) * smooth_fraction(far, 0.0, width)
            write_eligible = smooth_fraction(vmax * write_nx * horizon - near, 0.0, width) * arrival
        stop = near - lag * forward * write_nx
        distance = far.relu() / write_nx.clamp_min(0.05)
        v_clear = vmax * (0.45 + 0.35 * self.raw_pass_speed_ratio.sigmoid()) if self.config.dynamic_v2 else vmax
        pass_time = (distance / v_clear + lag * (1.0 - forward / vmax)).relu()
        late = speed * pass_time - write_ax * distance - entry
        stop_norm = (stop / width).clamp(0.0 if self.config.non_veto_yield_write else -4.0, 4.0)
        logits = F.softplus(self.raw_stop_gain) * stop_norm + F.softplus(self.raw_late_yield_gain) * (
            late / width
        ).clamp(-4.0, 4.0)
        onset = (moving - background).relu()
        contrast = (0.83 + 0.17 * (approach + onset)).clamp(max=1.0)
        trigger = smooth_fraction(logits, 0.0, 2.0) * write_eligible * moving * write_nx * contrast * write_holding
        yield_tau = (0.65 + F.softplus(self.raw_yield_tau)) if self.config.dynamic_v2 else F.softplus(self.raw_yield_tau)
        decay = torch.exp(-dt / yield_tau)
        memory_hold = (
            smooth_fraction(eff_along + span_u + 0.30, 0.0, width) * smooth_fraction(far, 0.0, width)
            if (self.config.dynamic_v2 and not self.config.undirected_yield_trigger)
            else write_holding
        )
        retained = torch.maximum(trigger, past_yield * decay * memory_hold) if self.config.retain_yield_memory else trigger
        retreat_drive = torch.zeros_like(native)
        yield_turn = torch.zeros_like(native)
        wait_hold = torch.zeros_like(native)
        if self.config.dynamic_v2:
            # Bound gate_w tightly in [0.14, 0.24] m so front_gate stays firm upstream (across >= 0.35 m)
            # while releasing cleanly once committed near/past the centerline at speed (across <= 0.16 m).
            gate_w = 0.14 + 0.10 * self.raw_gate_width.sigmoid()
            commit_offset = torch.lerp(0.08 + 0.08 * (forward / vmax), torch.zeros_like(eff_across), oncoming_blend)
            front_gate = smooth_fraction(eff_across - commit_offset, 0.0, gate_w)
            dir_gate = smooth_fraction(forward_nx, 0.25, 0.55)
            if self.config.global_clamp_ablation:
                relative = center - torch.stack((forward[:, 0], torch.zeros_like(forward[:, 0])), -1)[:, None] * 0.5
                closing = -(relative * velocity).sum(-1) / relative.norm(dim=-1).clamp_min(0.1)
                near_any = smooth_fraction(2.0 - relative.norm(dim=-1), 0.0, 1.1)
                withdrawal = moving * near_any * smooth_fraction(closing, 0.0, 0.55)
            elif self.config.mask_only_yield_ablation:
                withdrawal = retained * valid
            elif self.config.source_aware_withdrawal:
                # Retain withdrawal smoothly across brief arc-reversal slowdowns; trigger already gates on moving.
                withdrawal = retained * front_gate * dir_gate * valid
            else:
                withdrawal = torch.zeros_like(retained)
            brake_dir = valid if self.config.mask_only_yield_ablation else dir_gate * valid
            activity = F.softplus(self.raw_yield_brake) * retained * front_gate * brake_dir
            if (not self.config.no_yield_retreat_ablation and not self.config.mask_only_yield_ablation
                    and not self.config.global_clamp_ablation and self.config.source_aware_withdrawal):
                # Step back only when the front nose intrudes while the body center is still upstream
                # and the obstacle is actively moving (never freeze on the tracks or back up at arc pauses).
                encroach = smooth_fraction(0.14 - near, 0.0, gate_w) * smooth_fraction(eff_across - 0.16, 0.0, gate_w)
                retreat_drive = F.softplus(self.raw_yield_retreat) * (withdrawal * moving * encroach).amax(-1)
            if (not self.config.no_yield_steering_ablation and not self.config.mask_only_yield_ablation
                    and not self.config.global_clamp_ablation and self.config.source_aware_withdrawal):
                # Assist trailing-side bypass only while the obstacle crosses near our front line (vacating tail),
                # never spinning in place while waiting far upstream or turning into an upstream approach.
                pass_band = (
                    smooth_fraction(along + span_u, 0.0, width)
                    * smooth_fraction(span_u + 0.35 - along, 0.0, 0.50)
                    * smooth_fraction(0.65 - near, 0.0, 0.45)
                )
                trail_mask = retained * moving * front_gate * smooth_fraction(normal_x, 0.25, 0.55) * pass_band * valid
                yield_turn = (0.65 * self.raw_yield_turn_gain.sigmoid()) * (trail_mask * (-axis[..., 1])).sum(-1).tanh()
            if (not self.config.mask_only_yield_ablation and not self.config.global_clamp_ablation
                    and self.config.source_aware_withdrawal):
                wait_hold = (withdrawal * smooth_fraction(near, 0.15, 0.45)).amax(-1)
            pace = F.softplus(self.raw_pass_gain) * (eligible * holding * moving * normal_x * approach * (1.0 - retained))
            drive = native + pace.amax(-1) - self.raw_upstream_withdrawal.sigmoid() * withdrawal.amax(-1) * native.relu() - retreat_drive
        else:
            if self.config.global_clamp_ablation:
                # Proximity attends to any approaching source, including rear followers.
                relative = center - torch.stack((forward[:, 0], torch.zeros_like(forward[:, 0])), -1)[:, None] * 0.5
                closing = -(relative * velocity).sum(-1) / relative.norm(dim=-1).clamp_min(0.1)
                near_any = smooth_fraction(2.0 - relative.norm(dim=-1), 0.0, 1.1)
                withdrawal = moving * near_any * smooth_fraction(closing, 0.0, 0.55)
            elif self.config.mask_only_yield_ablation:
                withdrawal = retained * moving
            elif self.config.source_aware_withdrawal:
                withdrawal = retained * moving * smooth_fraction(across, 0.0, width) * smooth_fraction(normal_x, 0.25, 0.55)
            else:
                withdrawal = torch.zeros_like(retained)
            activity = F.softplus(self.raw_yield_brake) * retained * smooth_fraction(across, 0.0, width)
            pace = F.softplus(self.raw_pass_gain) * (eligible * holding * moving * normal_x * approach * (1.0 - retained))
            drive = native + pace.amax(-1) - self.raw_upstream_withdrawal.sigmoid() * withdrawal.amax(-1) * native.relu()
        memory = torch.stack((approach, background, retained if self.config.retain_yield_memory else torch.zeros_like(retained)), -1)
        trace = dict(
            stopping_room_m=stop, fast_pass_lateness_m=late, yield_trigger=trigger,
            yield_memory=retained, upstream_withdrawal_by_track=withdrawal,
            upstream_withdrawal=withdrawal.amax(-1), track_across_m=across, track_normal_x=normal_x,
        )
        if self.config.dynamic_v2:
            trace.update(yield_retreat=retreat_drive, yield_turn=yield_turn, wait_hold=wait_hold)
        if diagnostics:
            across_gate_val = front_gate if self.config.dynamic_v2 else smooth_fraction(across, 0.0, width)
            normal_gate_val = dir_gate if self.config.dynamic_v2 else smooth_fraction(normal_x, 0.25, 0.55)
            trace.update(moving=moving, native_eligible=eligible, native_holding=holding,
                         writer_across_m=write_across, writer_normal_x=write_nx,
                         writer_eligible=write_eligible, writer_holding=write_holding,
                         stop_norm=stop_norm, evidence_gate=smooth_fraction(logits, 0.0, 2.0),
                         contrast=contrast, past_yield=past_yield, decay=decay,
                         across_gate=across_gate_val,
                         normal_gate=normal_gate_val, brake=activity)
        return drive, activity.amax(-1), (keys, memory * valid[..., None]), trace


def decode_motor(latent, parameters):
    motor = latent.tanh()
    speed = torch.where(motor[:, 0] >= 0, motor[:, 0] * parameters.forward_limit_mps,
                        motor[:, 0] * parameters.reverse_limit_mps)
    return torch.stack((speed, motor[:, 1] * parameters.turn_limit_rps), -1)


class FlyNavCore(nn.Module):
    architecture = "flynav_core_v1"
    recurrent_state_names = ("fast", "adaptation", "sustained", "intent", "track_keys", "track_mem")

    def __init__(self, config=None, parameters=None, *, legacy=False, corridor=True, smooth_sections=True, local_sections=True):
        super().__init__()
        self.config = config or FlyNavCoreConfig(units=parameters.units if parameters is not None else 8)
        self.p = parameters or BioParameters(units=self.config.units)
        if self.p.units != self.config.units:
            raise ValueError("BioParameters and FlyNavCoreConfig must specify the same unit count")
        angles = columns()
        swept = local_sections and smooth_sections and corridor and not legacy
        self.sensory = SensoryFrontend(angles, swept=swept, padding_floor=self.config.dynamic_v2)
        self.directional = DirectionalCompetition(angles, self.config.unit_population_ablation, legacy, corridor,
                                                 smooth_sections, local_sections, self.config.no_intent_ablation,
                                                 self.config.m2_single_scale_ablation,
                                                 self.config.m2_no_aperture_corridor_ablation,
                                                 motion_corridor=self.config.dynamic_v2)
        self.goal = GoalComparator(angles, stable_reduction=self.directional.smooth_sections)
        self.motor = BilateralMotor(angles, self.config, retreat=corridor and not legacy, swept=swept)
        self.track_yield = TrackYieldModule(self.config, self.p)
        self.critic = (nn.Sequential(nn.Linear(13 + 2 * self.p.units, 64), nn.Tanh(), nn.Linear(64, 1))
                       if legacy else value_network(2 * self.p.units + 1))
        self.log_std = nn.Parameter(torch.tensor([-0.85, -0.85]))

    def initial(self, batch, device=None):
        origin = self.sensory.directions
        zero = origin.new_zeros((batch, 2, self.p.units), device=device)
        intent = origin.new_zeros((batch, 1), device=device)
        keys = origin.new_zeros((batch, self.p.object_slots), device=device)
        memory = origin.new_zeros((batch, self.p.object_slots, 3), device=device)
        return zero, zero.clone(), zero.clone(), intent, keys, memory

    def linear_goal_steering(self, ego, direction, advance):
        """PFL3 tangent at zero bearing with the instantaneous goal amplitude."""
        goal = self.goal
        gain = (advance * goal.confidence(ego))[:, None, None] * F.softplus(goal.raw_goal)
        aligned = F.softplus(goal.raw_heading) * goal.shifted_heading + gain * goal.directions[:, 0]
        population = (F.elu(aligned) + 1).mean(-1, dtype=torch.float64).to(ego.dtype)
        derivative = (aligned.clamp_max(0).exp() * gain * goal.directions[:, 1]).mean(
            -1, dtype=torch.float64).to(ego.dtype)
        pfl3, pfl2 = F.softplus(goal.raw_pfl3), F.softplus(goal.raw_pfl2)
        logits = pfl3 * population[:, :2] + pfl2 * population[:, 2:] + goal.readout_bias
        slope = logits.sigmoid() * (pfl3 * derivative[:, :2] + pfl2 * derivative[:, 2:])
        lateral = (slope[:, 0] - slope[:, 1]) * direction[:, 1]
        return torch.stack((lateral, -lateral), dim=1)

    def policy(self, ego, objects, state, dt=None, with_value=True, *, body_extent=None, intent_noise=None):
        dt = self.p.step_s if dt is None else dt
        fast, adaptation, sustained, prior, keys, memory = state
        senses = self.sensory(ego, objects, body_extent)
        geometry = senses["geometry"]
        noise = torch.zeros_like(prior) if intent_noise is None else intent_noise
        direction, intent, population = self.directional(ego, objects, senses, prior, sustained, geometry, dt, noise)
        pfl3, advance, pfl2, _ = self.goal(ego, direction)
        if self.config.no_pfl3_ablation:
            pfl3 = self.linear_goal_steering(ego, direction, advance)
        native, turn, brake, motor, activity = self.motor(
            ego, senses, pfl3, advance, pfl2, direction, (fast, adaptation, sustained), dt,
            apply_yaw_damp=not self.config.dynamic_v2,
        )
        travel, yield_brake, tracks, track_activity = self.track_yield(
            ego, objects, senses, geometry, keys, memory, native, dt
        )
        if self.config.dynamic_v2:
            turn = self.motor.damp_turn(
                turn * (1.0 - 0.70 * track_activity["wait_hold"]) + track_activity["yield_turn"], senses
            )
        inhibition = brake + torch.stack((yield_brake, torch.zeros_like(yield_brake)), -1)
        locomotor = 0.5 * torch.stack((travel.abs() + travel, travel.abs() - travel), -1) * torch.exp(-inhibition)
        mean = torch.stack((locomotor[:, 0] - locomotor[:, 1], turn), -1)
        value = None
        if with_value:
            features = (torch.cat((ego, sustained.flatten(1)), -1).detach() if self.directional.legacy else
                        critic_features(ego, senses, objects, torch.cat((sustained.flatten(1), prior), -1)))
            value = self.critic(features).squeeze(-1)
        return mean, value, (*motor, intent, *tracks), dict(
            **population, **activity, **track_activity, motor_logits=mean, pfl2_brake=pfl2,
            locomotor_populations=locomotor,
        )

    def decode(self, latent):
        return decode_motor(latent, self.p)

    def step(self, ego, objects, state, dt=None, generator=None):
        noise = None if generator is None else torch.randn(state[3].shape, device=ego.device, generator=generator)
        mean, _, state, neural = self.policy(ego, objects, state, dt, with_value=False, intent_noise=noise)
        return self.decode(mean), state, neural

    def budget(self):
        return dict(
            architecture=self.architecture, parameters=asdict(self.p), config=asdict(self.config),
            deployment_parameters=sum(p.numel() for n, p in self.named_parameters() if n != "log_std" and not n.startswith("critic.")),
            recurrent_tensors=len(self.recurrent_state_names),
            dynamic_scalars=6 * self.p.units + 1 + 4 * self.p.object_slots, directional_columns=64,
        )


class FlyNavCoreNavigator(BioNavigator):
    """Causal track adapter shared by MuJoCo and offline Go2-W replay."""

    def __init__(self, course, checkpoint, intent_seed=0, config=None, *, model=None, runtime=None, backend="onnxruntime"):
        torch.set_num_threads(1)
        if model is None:
            model, training = load_core(checkpoint, config)
        else:
            training = {}
        self.setup(course, model.eval(), checkpoint, training, intent_seed)
        self.runtime = None
        if runtime is not None:
            from channel_competition.policy_runtime import PolicyRuntime

            self.runtime = PolicyRuntime(runtime, model.recurrent_state_names, backend)

    def policy_step(self, pose, ego, objects, state, dt, generator):
        if self.runtime is None:
            return super().policy_step(pose, ego, objects, state, dt, generator)
        noise = torch.zeros_like(state[3]) if generator is None else torch.randn(state[3].shape, generator=generator)
        return self.runtime.step(ego, objects, state, dt, noise, self.trace_activity)


def load_core(checkpoint, config=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["architecture"] != FlyNavCore.architecture:
        raise ValueError("Expected a FlyNavCore checkpoint")
    overrides = asdict(config) if isinstance(config, FlyNavCoreConfig) else config or {}
    cfg = FlyNavCoreConfig(**(payload["config"] | overrides))
    model = FlyNavCore(cfg, BioParameters(**payload["parameters"]),
                       legacy="directional.raw_sharp_spread" not in payload["model"],
                       corridor="directional.raw_corridor_gain" in payload["model"],
                       smooth_sections="directional.raw_section_width" in payload["model"],
                       local_sections="directional.section_neighbors" in payload["model"])
    model.load_state_dict(payload["model"])
    return model.eval(), payload.get("training", {})
