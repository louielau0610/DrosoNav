"""Five differentiable navigation modules with six explicitly owned recurrent tensors."""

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


def columns():
    return (torch.arange(64) - 31.5) * (2.0 * math.pi / 64)


class SensoryFrontend(nn.Module):
    """Shared retinal and body fields, anticipated occupancy, brake and signed flow."""

    def __init__(self, angles):
        super().__init__()
        self.register_buffer("directions", torch.stack((angles.cos(), angles.sin()), -1))
        self.register_buffer("nominal_extent", torch.as_tensor(FOOTPRINT, dtype=torch.float32))
        self.register_buffer("receptive_offsets", torch.tensor([
            [0.0, 0.0], [0.22, 0.0], [-0.22, 0.0], [0.0, 0.20], [0.0, -0.20],
        ]))
        self.evidence = MotionEvidence(angles)
        self.anticipation = MotionAnticipation()
        self.raw_padding_gain = positive_parameter(1.0, 2)
        self.raw_motion_normalization = positive_parameter(1.0)
        self.raw_frontal_width = positive_parameter(0.25)
        self.raw_body_motion_mix = nn.Parameter(torch.tensor(-0.4))

    def forward(self, ego, objects, body_extent=None):
        extent = self.nominal_extent if body_extent is None else body_extent
        padding = extent * F.softplus(self.raw_padding_gain)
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


class DirectionalCompetition(nn.Module):
    """Retain the population through competition, including its first two moments."""

    def __init__(self, angles, unit_population=False):
        super().__init__()
        directions = torch.stack((angles.cos(), angles.sin()), -1)
        self.register_buffer("directions", directions)
        self.register_buffer("similarity", directions @ directions.T)
        self.register_buffer("second_moments", (directions[:, :, None] * directions[:, None, :]).flatten(1))
        self.unit_population = unit_population
        self.raw_goal = positive_parameter(3.0)
        self.raw_hazard = positive_parameter(12.0)
        self.raw_intent = positive_parameter(7.0)
        self.raw_motion = positive_parameter(3.0)
        self.raw_spread = positive_parameter(0.22)
        self.raw_range = positive_parameter(0.65)
        self.raw_floor = positive_parameter(0.20)
        self.raw_intent_target = positive_parameter(4.0, 2)
        self.intent_tau = nn.Parameter(torch.tensor(0.2))
        self.raw_end_hold = positive_parameter(12.0)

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

    def forward(self, ego, objects, senses, prior, sustained, geometry, dt, noise):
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
        attraction = F.softplus(self.raw_goal) * alignment
        goal_activity = attraction.softmax(-1)
        obstruction = (goal_activity * hazard).sum(-1, keepdim=True)
        lateral_flow = ((senses["flow"] * goal_activity[:, None]).sum(-1) * lateral).sum(-1, keepdim=True)
        logits = attraction - F.softplus(self.raw_hazard) * hazard - F.softplus(self.raw_motion) * lateral_flow * side
        prechoice = logits.softmax(-1)
        unbiased = prechoice @ self.directions
        if self.unit_population:
            unbiased = F.normalize(unbiased, dim=-1, eps=1e-6)
            logits = F.softplus(self.raw_goal) * (unbiased @ self.directions.T)
        gains = F.softplus(self.raw_intent_target)
        asymmetry = (unbiased * lateral).sum(-1, keepdim=True)
        dispersion = 0.0 if self.unit_population else (prechoice * side.square()).sum(-1, keepdim=True) - asymmetry.square()
        motor_choice = (sustained[:, 0] - sustained[:, 1]).mean(-1, keepdim=True)
        proposal = (gains[0] * asymmetry + 0.25 * gains[1] * motor_choice).tanh()
        hold = self.wall_progress(objects, senses, goal, lateral, geometry)
        tau = (0.15 + 1.85 * self.intent_tau.sigmoid()) * (1.0 + F.softplus(self.raw_end_hold) * hold * prior.abs().tanh())
        retention = torch.exp(-dt / tau)
        # Reparameterized Gaussian update for training and fixed-seed deployment.
        intent = retention * prior + (1.0 - retention) * proposal
        intent = intent + noise * 0.33 * (1.0 - retention.square()).clamp_min(1e-8).sqrt()
        bias = F.softplus(self.raw_intent) * obstruction * intent.tanh() * (1.0 + 0.3 * dispersion)
        population = (logits + bias * side).softmax(-1)
        vector = population @ self.directions
        covariance = (population @ self.second_moments).reshape(-1, 2, 2) - vector[:, :, None] * vector[:, None, :]
        covariance_lateral = (covariance @ lateral[:, :, None]).squeeze(-1)
        floor = F.softplus(self.raw_floor)
        if self.unit_population:
            direction = F.normalize(vector, dim=-1, eps=1e-6)
        else:
            direction = vector * ((1.0 + floor.square()) / (vector.square().sum(-1, keepdim=True) + floor.square())).sqrt()
        return direction, intent, dict(
            local_goal_population=population, local_goal_direction=direction, local_goal_resultant=vector,
            population_covariance=covariance, covariance_lateral=covariance_lateral,
            wall_progress_hold=hold, intent=intent, local_goal_hazard=obstruction,
        )


class BilateralMotor(nn.Module):
    """DNa02 transient and DNa01 sustained steering with shared bilateral weights."""

    def __init__(self, angles, config):
        super().__init__()
        n = config.units
        self.config = config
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
        self.raw_pfl2_brake = positive_parameter(0.65)
        self.raw_turn_brake = positive_parameter(0.45)
        self.raw_velocity_feedback = positive_parameter(0.12)
        self.raw_yaw_feedback = positive_parameter(0.20)
        self.raw_postural_turn = positive_parameter(0.65, 2, n)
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

    def forward(self, ego, senses, pfl3, advance, pfl2, direction, state, dt):
        fast, adaptation, sustained = state
        columns = senses["collision"]
        spatial = self.raw_spatial.softmax(-1).T
        same = torch.stack((columns[:, 32:] @ spatial, columns[:, :32].flip(-1) @ spatial), 1)
        opponent = same.flip(1)
        here, forward, reverse, left, right = senses["posture"].unbind(-1)
        contact_range = F.softplus(self.raw_contact_range)
        pressure = torch.exp(-here.relu() / contact_range)
        torque = ((left - right) / contact_range).tanh() * pressure
        bilateral_torque = torch.stack((torque, -torque), -1)
        drive = F.softplus(self.raw_goal_drive)[None, :, None] * pfl3[:, None, :, None]
        drive = drive + F.softplus(self.raw_avoid_drive)[None, :, None] * (opponent - same)[:, None]
        drive = drive + F.softplus(self.raw_postural_turn)[None, :, None] * bilateral_torque[:, None, :, None]
        fast_drive, slow_drive = drive.unbind(1)
        fast_tau, adaptation_tau, slow_tau = (self.raw_tau.sigmoid() * self.tau_span + self.tau_min).unbind(0)
        fast = fast + (-dt / fast_tau).expm1().neg() * (fast_drive.tanh() - fast)
        adaptation = adaptation + (-dt / adaptation_tau).expm1().neg() * (fast - adaptation)
        transient = fast - adaptation
        body_range = 5.0 * senses["body"][:, 0]
        surface = torch.exp(-body_range / 0.32)
        fore = (surface * self.fore.clamp_min(0.0).pow(8)).amax(-1)
        aft = (surface * (-self.fore).clamp_min(0.0).pow(8)).amax(-1)
        front_back = torch.stack((fore, aft), -1) + 0.60 * senses["brake"]
        common = torch.cat((front_back, ego[:, 4:5], ego[:, 6:7]), -1)
        release = self.release(torch.cat((
            fast_drive, fast_drive.flip(1), sustained, sustained.flip(1), same, opponent,
            common[:, None].expand(-1, 2, -1),
        ), -1)).sigmoid()
        if self.config.fixed_release_gate is not None:
            release = torch.full_like(release, self.config.fixed_release_gate)
        target = (slow_drive + F.softplus(self.raw_self) * sustained -
                  F.softplus(self.raw_opponent) * sustained.flip(1)).tanh()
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
        inhibition = F.softplus(self.raw_brake) * front_back + (
            F.softplus(self.raw_pfl2_brake) * pfl2 + F.softplus(self.raw_turn_brake) * turn.abs()
        )[:, None]
        approaching = (here[:, None] - torch.stack((forward, reverse), -1)).relu() / 0.22
        inhibition = inhibition + F.softplus(self.raw_postural_brake) * pressure[:, None] * approaching
        yaw_room = torch.where(turn >= 0.0, left, right)
        turn = turn * torch.exp(-F.softplus(self.raw_postural_brake) * pressure * (here - yaw_room).relu() / 0.20)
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
        self.raw_yield_tau = positive_parameter(0.85)
        self.raw_approach_tau = positive_parameter(0.25)
        self.raw_background_tau = positive_parameter(1.9)
        self.raw_pass_gain = positive_parameter(0.28)
        self.raw_yield_brake = positive_parameter(1.0)
        self.raw_response_lag = positive_parameter(0.19)

    def forward(self, ego, objects, senses, geometry, old_keys, old_memory, native, dt):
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
        near, far, entry = across - span_n, across + span_n, along - span_u
        width, horizon = senses["width"], senses["horizon"]
        vmax = self.p.forward_limit_mps
        forward = (0.75 * ego[:, 4:5]).clamp_min(0.0)
        lag = F.softplus(self.raw_response_lag)
        stop = near - lag * forward * normal_x
        distance = far.relu() / normal_x.clamp_min(0.05)
        pass_time = (distance / vmax + lag * (1.0 - forward / vmax)).relu()
        late = speed * pass_time - axis[..., 0] * distance - entry
        stop_norm = (stop / width).clamp(0.0 if self.config.non_veto_yield_write else -4.0, 4.0)
        logits = F.softplus(self.raw_stop_gain) * stop_norm + F.softplus(self.raw_late_yield_gain) * (
            late / width
        ).clamp(-4.0, 4.0)
        holding = smooth_fraction(along + span_u, 0.0, width) * smooth_fraction(far, 0.0, width)
        eligible = smooth_fraction(vmax * normal_x * horizon - near, 0.0, width) * smooth_fraction(
            speed * horizon - entry, 0.0, width
        )
        onset = (moving - background).relu()
        contrast = (0.83 + 0.17 * (approach + onset)).clamp(max=1.0)
        trigger = smooth_fraction(logits, 0.0, 2.0) * eligible * moving * normal_x * contrast * holding
        decay = torch.exp(-dt / F.softplus(self.raw_yield_tau))
        retained = torch.maximum(trigger, past_yield * decay * holding) if self.config.retain_yield_memory else trigger
        if self.config.global_clamp_ablation:
            # Proximity attends to any approaching source, including rear followers.
            relative = center - torch.stack((forward[:, 0], torch.zeros_like(forward[:, 0])), -1)[:, None] * 0.5
            closing = -(relative * velocity).sum(-1) / relative.norm(dim=-1).clamp_min(0.1)
            near_any = smooth_fraction(2.0 - relative.norm(dim=-1), 0.0, 1.1)
            withdrawal = moving * near_any * smooth_fraction(closing, 0.0, 0.55)
        elif self.config.source_aware_withdrawal:
            withdrawal = retained * moving * smooth_fraction(across, 0.0, width) * smooth_fraction(normal_x, 0.25, 0.55)
        else:
            withdrawal = torch.zeros_like(retained)
        activity = F.softplus(self.raw_yield_brake) * retained * smooth_fraction(across, 0.0, width)
        pace = F.softplus(self.raw_pass_gain) * (eligible * holding * moving * normal_x * approach * (1.0 - retained))
        drive = native + pace.amax(-1) - self.raw_upstream_withdrawal.sigmoid() * withdrawal.amax(-1) * native.relu()
        memory = torch.stack((approach, background, retained if self.config.retain_yield_memory else torch.zeros_like(retained)), -1)
        return drive, activity.amax(-1), (keys, memory * valid[..., None]), dict(
            stopping_room_m=stop, fast_pass_lateness_m=late, yield_trigger=trigger,
            yield_memory=retained, upstream_withdrawal_by_track=withdrawal,
            upstream_withdrawal=withdrawal.amax(-1), track_across_m=across, track_normal_x=normal_x,
        )


def decode_motor(latent, parameters):
    motor = latent.tanh()
    speed = torch.where(motor[:, 0] >= 0, motor[:, 0] * parameters.forward_limit_mps,
                        motor[:, 0] * parameters.reverse_limit_mps)
    return torch.stack((speed, motor[:, 1] * parameters.turn_limit_rps), -1)


class FlyNavCore(nn.Module):
    architecture = "flynav_core_v1"
    recurrent_state_names = ("fast", "adaptation", "sustained", "intent", "track_keys", "track_mem")

    def __init__(self, config=None, parameters=None):
        super().__init__()
        self.config = config or FlyNavCoreConfig(units=parameters.units if parameters is not None else 8)
        self.p = parameters or BioParameters(units=self.config.units)
        if self.p.units != self.config.units:
            raise ValueError("BioParameters and FlyNavCoreConfig must specify the same unit count")
        angles = columns()
        self.sensory = SensoryFrontend(angles)
        self.directional = DirectionalCompetition(angles, self.config.unit_population_ablation)
        self.goal = GoalComparator(angles)
        self.motor = BilateralMotor(angles, self.config)
        self.track_yield = TrackYieldModule(self.config, self.p)
        self.critic = nn.Sequential(nn.Linear(13 + 2 * self.p.units, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.tensor([-1.8, -2.3]))

    def initial(self, batch, device=None):
        origin = self.sensory.directions
        zero = origin.new_zeros((batch, 2, self.p.units), device=device)
        intent = origin.new_zeros((batch, 1), device=device)
        keys = origin.new_zeros((batch, self.p.object_slots), device=device)
        memory = origin.new_zeros((batch, self.p.object_slots, 3), device=device)
        return zero, zero.clone(), zero.clone(), intent, keys, memory

    def policy(self, ego, objects, state, dt=None, with_value=True, *, body_extent=None, intent_noise=None):
        dt = self.p.step_s if dt is None else dt
        fast, adaptation, sustained, prior, keys, memory = state
        senses = self.sensory(ego, objects, body_extent)
        geometry = senses["geometry"]
        noise = torch.zeros_like(prior) if intent_noise is None else intent_noise
        direction, intent, population = self.directional(ego, objects, senses, prior, sustained, geometry, dt, noise)
        pfl3, advance, pfl2, _ = self.goal(ego, direction)
        native, turn, brake, motor, activity = self.motor(
            ego, senses, pfl3, advance, pfl2, direction, (fast, adaptation, sustained), dt
        )
        travel, yield_brake, tracks, track_activity = self.track_yield(
            ego, objects, senses, geometry, keys, memory, native, dt
        )
        inhibition = brake + torch.stack((yield_brake, torch.zeros_like(yield_brake)), -1)
        locomotor = 0.5 * torch.stack((travel.abs() + travel, travel.abs() - travel), -1) * torch.exp(-inhibition)
        mean = torch.stack((locomotor[:, 0] - locomotor[:, 1], turn), -1)
        value = self.critic(torch.cat((ego, sustained.flatten(1)), -1).detach()).squeeze(-1) if with_value else None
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

    def __init__(self, course, checkpoint, intent_seed=0, config=None, *, model=None, runtime=None):
        torch.set_num_threads(1)
        if model is None:
            model, training = load_core(checkpoint, config)
        else:
            training = {}
        self.setup(course, model.eval(), checkpoint, training, intent_seed)
        self.runtime = None
        if runtime is not None:
            from channel_competition.policy_runtime import PolicyRuntime

            self.runtime = PolicyRuntime(runtime, model.recurrent_state_names)

    def policy_step(self, pose, ego, objects, state, dt, generator):
        if self.runtime is None:
            return super().policy_step(pose, ego, objects, state, dt, generator)
        noise = torch.zeros_like(state[3]) if generator is None else torch.randn(state[3].shape, generator=generator)
        return self.runtime.step(ego, objects, state, dt, noise)


def load_core(checkpoint, config=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["architecture"] != FlyNavCore.architecture:
        raise ValueError("Expected a FlyNavCore checkpoint")
    overrides = asdict(config) if isinstance(config, FlyNavCoreConfig) else config or {}
    cfg = FlyNavCoreConfig(**(payload["config"] | overrides))
    model = FlyNavCore(cfg, BioParameters(**payload["parameters"]))
    model.load_state_dict(payload["model"])
    return model.eval(), payload.get("training", {})
