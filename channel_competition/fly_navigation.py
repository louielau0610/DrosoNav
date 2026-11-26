"""Sensory and steering components used by DorsoNav."""


import math
import torch
from torch import nn
from torch.nn import functional as F
from channel_competition.spatial_navigation import directional_field


def positive_parameter(value, *shape):
    """Trainable synaptic magnitude; signs are specified by the circuit motif."""
    return nn.Parameter(torch.full(shape or (), math.log(math.expm1(value))))


class GoalComparator(nn.Module):
    """PFL-like shifted heading / goal summation, nonlinearity, population sums."""

    def __init__(self, angles, stable_reduction=False):
        super().__init__()
        self.stable_reduction = stable_reduction
        shifts = angles.new_tensor([3.0 * math.pi / 8.0, -3.0 * math.pi / 8.0, math.pi])
        # Express both representations in the robot frame; a common rotation
        # leaves the comparison unchanged. Positive yaw is leftward on Go2.
        self.register_buffer("shifted_heading", (angles[None] - shifts[:, None]).cos())
        self.register_buffer("directions", torch.stack((angles.cos(), angles.sin()), -1))
        self.raw_heading = positive_parameter(1.0)
        self.raw_goal = positive_parameter(1.0)
        self.raw_goal_uncertainty = positive_parameter(0.5)
        self.raw_distance = positive_parameter(0.4)
        self.raw_pfl3 = positive_parameter(3.0)
        self.raw_pfl2 = positive_parameter(2.0)
        self.readout_bias = nn.Parameter(torch.tensor(-4.0))

    def confidence(self, ego):
        """Learnable attenuation of uncertain goal bearings, a robot prior."""
        return torch.exp(-F.softplus(self.raw_goal_uncertainty) * ego[:, 8].square())

    def forward(self, ego, direction=None):
        goal = 0.1 * torch.sinh(3.0 * ego[:, :2])
        distance = goal.norm(dim=-1, keepdim=True)
        amplitude = distance / (distance + F.softplus(self.raw_distance))
        directional_amplitude = amplitude * self.confidence(ego)[:, None]
        if direction is None:
            direction = goal / (distance + 1e-6)
        goal_columns = direction @ self.directions.T * directional_amplitude
        heading = F.softplus(self.raw_heading) * self.shifted_heading
        columns = F.elu(heading[None] + F.softplus(self.raw_goal) * goal_columns[:, None]) + 1.0
        population = (columns.mean(-1, dtype=torch.float64).to(columns.dtype)
                      if self.stable_reduction else columns.mean(-1))
        # PFL2 input increases the slope of the bilateral nonlinear readout.
        bilateral = F.softplus(
            F.softplus(self.raw_pfl3) * population[:, :2]
            + F.softplus(self.raw_pfl2) * population[:, 2, None]
            + self.readout_bias
        )
        steering = bilateral - bilateral.flip(1)
        # Subtract the same model's aligned-goal response, not an angle threshold.
        aligned = (
            -F.softplus(self.raw_heading) + F.softplus(self.raw_goal) * directional_amplitude
        ) * self.directions[:, 0]
        pfl2 = (population[:, 2] - (F.elu(aligned) + 1.0).mean(-1)).clamp_min(0.0)
        return steering, amplitude[:, 0], pfl2, columns


class MotionEvidence(nn.Module):
    """Retinotopic motion-sensitive slowing plus a separate surface pathway.

    LPLC1 motivates frontolateral, size-tuned back-to-front motion sensitivity.
    Static surfaces and radial closing use a robot-specific parallel population;
    they are not relabelled LPLC1 or a validated LPLC2 implementation.
    """

    def __init__(self, angles):
        super().__init__()
        self.register_buffer("angles", angles)
        self.register_buffer("inward_side", -angles.sin().sign(), persistent=False)
        self.register_buffer("lateral_sensitivity", angles.sin().abs(), persistent=False)
        self.register_buffer("forward_cosine", angles.cos(), persistent=False)
        self.register_load_state_dict_post_hook(self._refresh_directions)
        self.raw_range = positive_parameter(1.2)
        self.raw_size = positive_parameter(0.3)
        self.raw_size_width = positive_parameter(0.35)
        self.raw_motion = positive_parameter(1.5)
        self.raw_closing = positive_parameter(2.0)
        self.raw_receding = positive_parameter(1.0)
        self.surface_bias = nn.Parameter(torch.tensor(1.0))
        self.raw_confidence = positive_parameter(0.3, 2)
        self.raw_surface_uncertainty = positive_parameter(0.3, 2)
        self.raw_front = positive_parameter(2.0)
        self.raw_mix = positive_parameter(1.0, 2)

    @staticmethod
    def _refresh_directions(module, incompatible_keys):
        sine = module.angles.sin()
        module.inward_side.copy_(-sine.sign())
        module.lateral_sensitivity.copy_(sine.abs())
        module.forward_cosine.copy_(module.angles.cos())

    def forward(self, field, ego):
        distance = field[:, 0] * 5.0
        confidence = torch.exp(
            -F.softplus(self.raw_confidence[0]) * field[:, 2]
            - F.softplus(self.raw_confidence[1]) * field[:, 3]
        )
        # Compensate estimated body rotation; all quantities are causal inputs.
        translation_flow = field[:, 6] + ego[:, 5, None] * 1.1
        inward = self.inward_side * translation_flow
        size = torch.exp(
            -0.5 * ((field[:, 7] - F.softplus(self.raw_size)) / F.softplus(self.raw_size_width)).square()
        )
        position = self.lateral_sensitivity * torch.sigmoid(F.softplus(self.raw_front) * self.forward_cosine)
        motion = (
            field[:, 5]
            * confidence
            * size
            * position
            * torch.tanh(F.softplus(self.raw_motion) * inward).relu()
        )
        radial = field[:, 1] * 1.2
        closing = (-radial).relu() / (distance + 0.4)
        receding = radial.relu() / (distance + 0.4)
        # Age weakens measured motion evidence, but must not erase a tracked
        # stationary surface. Positive uncertainty gains are a robot prior.
        uncertainty = (
            F.softplus(self.raw_surface_uncertainty[0]) * field[:, 2]
            + F.softplus(self.raw_surface_uncertainty[1]) * field[:, 3]
        )
        surface = (
            field[:, 4]
            * torch.exp(-distance / F.softplus(self.raw_range))
            * torch.sigmoid(
                self.surface_bias
                + F.softplus(self.raw_closing) * closing
                - F.softplus(self.raw_receding) * receding
                + uncertainty
            )
        )
        evidence = 1.0 - torch.exp(
            -F.softplus(self.raw_mix[0]) * surface - F.softplus(self.raw_mix[1]) * motion
        )
        return evidence, dict(
            motion_columns=motion,
            surface_columns=surface,
            collision_evidence=evidence,
            translation_flow=translation_flow * field[:, 4],
        )


def turning_relative_projection(projected, speed, yaw_rate, lag):
    """Constant-twist sensory transport, not candidate-action optimization."""
    theta = yaw_rate[:, None] * lag
    x = speed[:, None] * lag * torch.sinc(theta / torch.pi)
    y = speed[:, None] * lag * (theta / 2.0) * torch.sinc(theta / (2.0 * torch.pi)).square()
    delta = projected - torch.stack((x, y), -1)[:, None]
    c, s = theta.cos()[:, None], theta.sin()[:, None]
    relative = torch.stack(
        (delta[..., 0] * c + delta[..., 1] * s, -delta[..., 0] * s + delta[..., 1] * c), -1
    )
    return relative, theta


def body_directional_field(
    ego,
    objects,
    directions,
    extent,
    boundaries=False,
    preserve_contact_direction=False,
    use_margin_uncertainty=False,
    box_yaw=None,
):
    """Body-sized sensory geometry for the navigation policy."""
    angle = box_yaw
    if angle is None:
        angle = 0.5 * torch.atan2(objects[..., 10], objects[..., 11] + (objects[..., 7] == 0))
    c, s = angle.cos().abs(), angle.sin().abs()
    ex, ey = extent.unbind(-1)
    if extent.ndim == 2:
        ex, ey = ex[:, None], ey[:, None]
    padding = torch.stack((c * ex + s * ey, s * ex + c * ey), -1)
    limits = None
    if boundaries:
        c, s = ego[:, 3].abs(), ego[:, 2].abs()
        ex, ey = extent.unbind(-1)
        x = c * ex + s * ey
        y = s * ex + c * ey
        limits = ego[:, 9:] - torch.stack((y / 3.0, y / 3.0, x / 10.0, x / 10.0), -1)
    return directional_field(
        ego,
        objects,
        directions,
        measured_half_size=objects[..., 8:10] if preserve_contact_direction else None,
        use_margin_uncertainty=use_margin_uncertainty,
        box_yaw=angle,
        receptive_half_size=objects[..., 8:10] + padding, boundary_limits=limits,
    )


def frontal_motion_context(ego, objects, raw_tracks, extent, width):
    age = objects[..., 5] * 2.0 if raw_tracks else torch.zeros_like(objects[..., 5])
    forward = objects[..., 0] * 4.0 + objects[..., 2] * 1.2 * age
    return torch.sigmoid((forward - extent[..., 0, None]) / width)


class MotionAnticipation(nn.Module):
    """Causal velocity projections into learned spatial and approach populations.

    This robot neural hypothesis covers constant-bearing approaches that do not
    activate inward angular-flow cells. It predicts sensory locations, not a
    route or candidate action. Time, receptive widths and output gains learn
    with the policy. No motion schedule or privileged dynamic label is read.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("_lag_fractions", torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]), persistent=False)
        self.raw_horizon = positive_parameter(2.0)
        self.raw_width = positive_parameter(0.4, 2)
        self.raw_range = positive_parameter(2.0)
        self.raw_speed_scale = positive_parameter(0.3)
        self.raw_local_gain = positive_parameter(1.0)
        self.raw_brake_gain = positive_parameter(1.0)

    def forward(
        self,
        ego,
        objects,
        directions,
        raw_tracks=True,
        expected_speed=None,
        signed_context=None,
        body_extent=None,
        body_mix=None,
        box_yaw=None,
    ):
        velocity = objects[..., 2:4] * 1.2
        speed2 = velocity.square().sum(-1)
        reliability = objects[..., 7] * torch.exp(-0.3 * objects[..., 5] * 2.0 - 0.3 * objects[..., 6])
        # Suppress the measured static-track velocity noise floor smoothly.
        # This speed scale learns; no privileged dynamic/static label is read.
        speed6 = speed2.pow(3)
        moving = reliability * speed6 / (speed6 + F.softplus(self.raw_speed_scale).pow(6))
        lag = F.softplus(self.raw_horizon) * self._lag_fractions
        age = objects[..., 5] * 2.0 if raw_tracks else torch.zeros_like(objects[..., 5])
        center = objects[..., :2] * 4.0 + velocity * age[..., None]
        projected = center[:, :, None, :] + velocity[:, :, None, :] * lag[None, None, :, None]
        angle = box_yaw
        if angle is None:
            angle = 0.5 * torch.atan2(objects[..., 10], objects[..., 11] + (objects[..., 7] == 0))
        c, s = angle.cos(), angle.sin()
        half = objects[..., 8:10]
        dx, dy = directions.unbind(-1)
        along = projected @ directions.T
        across = projected[..., 0, None] * dy - projected[..., 1, None] * dx
        length = (
            half[..., 0, None] * (c[..., None] * dx + s[..., None] * dy).abs()
            + half[..., 1, None] * (-s[..., None] * dx + c[..., None] * dy).abs()
        )
        breadth = (
            half[..., 0, None] * (-c[..., None] * dy + s[..., None] * dx).abs()
            + half[..., 1, None] * (s[..., None] * dy + c[..., None] * dx).abs()
        )
        width = F.softplus(self.raw_width)
        radial = torch.exp(-(along - length[:, :, None]).clamp_min(0.0) / F.softplus(self.raw_range))
        angular = torch.exp(-0.5 * (across / (breadth[:, :, None] + width[1])).square())
        columns = radial * angular * torch.sigmoid(along / width[0])
        temporal_columns = torch.stack((columns[:, :, :2].amax(2), columns[:, :, 2:].amax(2)), 2)
        temporal_local = 1.0 - torch.exp(-(temporal_columns * moving[..., None, None]).sum(1))
        columns = columns.amax(2) * moving[..., None]
        local = 1.0 - torch.exp(-columns.sum(1))
        signed_velocity = (
            velocity / (speed2[..., None] + F.softplus(self.raw_speed_scale).square()).sqrt()
        )
        signed_columns = columns if signed_context is None else columns * signed_context[..., None]
        velocity_columns = torch.einsum("bod,boc->bcd", signed_columns, signed_velocity)
        # Relative sensory prediction supplies a compact approach population.
        # Its learned inhibition acts upstream of the existing motor decoder.
        speed = ego[:, 4] * 0.75 if expected_speed is None else expected_speed
        own = torch.stack((speed, torch.zeros_like(speed)), -1)
        relative = projected - own[:, None, None, :] * lag[None, None, :, None]
        extent = torch.stack(
            (
                half[..., 0] * c.abs() + half[..., 1] * s.abs(),
                half[..., 0] * s.abs() + half[..., 1] * c.abs(),
            ),
            -1,
        )
        overlap = torch.exp(-0.5 * (relative / (extent[:, :, None] + width)).square().sum(-1))
        extra = {}
        if body_extent is not None:
            relative, theta = turning_relative_projection(projected, speed, ego[:, 5] * 1.1, lag)
            orientation = angle[:, :, None] - theta[:, None]
            c_future, s_future = orientation.cos().abs(), orientation.sin().abs()
            extent = torch.stack(
                (
                    half[..., 0, None] * c_future + half[..., 1, None] * s_future,
                    half[..., 0, None] * s_future + half[..., 1, None] * c_future,
                ),
                -1,
            )
            body = body_extent[:, None, None] if body_extent.ndim == 2 else body_extent
            body_overlap = torch.exp(-0.5 * (relative / (extent + body + width)).square().sum(-1))
            mix = 1.0 if body_mix is None else body_mix
            overlap = body_overlap if body_mix is None else overlap + mix * (body_overlap - overlap)
        proximity = (overlap * torch.exp(-lag / 3.0)).amax(-1) * moving
        if body_extent is not None:
            # Near-body approach also reaches direction competition: stopping
            # is not the only possible response to traffic approaching a flank.
            local = 1.0 - torch.exp(-(columns * (1.0 + mix * proximity[..., None])).sum(1))
            extra = dict(anticipated_body_risk=proximity)
        front = torch.sigmoid(center[..., 0] / width[0])
        directional = torch.stack((front, 1.0 - front), -1)
        brake_sources = proximity[..., None] * directional
        brake = 1.0 - torch.exp(-brake_sources.sum(1))
        if getattr(self, "record_brake_sources", False):
            extra["object_brake_sources"] = brake_sources
        return (
            local,
            brake,
            dict(
                anticipated_columns=local,
                anticipated_brake=brake,
                anticipated_temporal_columns=temporal_local,
                anticipated_activity=columns.sum(1),
                anticipated_velocity_columns=velocity_columns,
                motion_reliability=moving,
                prediction_horizon_s=lag[-1].expand(ego.shape[0]),
                **extra,
            ),
        )
