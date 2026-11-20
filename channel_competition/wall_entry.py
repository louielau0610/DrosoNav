"""Qualify strong intent contraction using progress relative to anonymous observed wall tips."""

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.object_motion import same_tracks, smooth_fraction
from channel_competition.passage_intent import FlySurfacePassageIntentNetwork
from channel_competition.wall_retention import FlyWallRetentionNetwork


class FlyWallEntryNetwork(FlyWallRetentionNetwork):
    local_fields = 9
    entry_states = 1

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.entry_weights = nn.Parameter(torch.tensor([-0.5, -0.5, -1.0, -0.5, 0.0, 0.0]))
        self.entry_bias = nn.Parameter(torch.zeros(()))
        self.entry_threshold = nn.Parameter(torch.tensor(0.25))
        self.entry_log_gain = nn.Parameter(torch.tensor(2.0))
        self.entry_log_tau = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("use_history", torch.ones(()))
        self.register_buffer("weak_range", torch.tensor([0.2, 0.95]))

    def initial(self, batch, device=None):
        state = super().initial(batch, device)
        return (*state, torch.zeros_like(state[4]))

    def wall_tip(self, objects):
        center = 4.0 * objects[..., :2]
        velocity = 1.2 * objects[..., 2:4]
        if self.p.raw_tracks:
            center = center + velocity * (2.0 * objects[..., 5:6])
        # A rectangle's long axis has no sign. Orient it toward the nearer end.
        hx, hy = objects[..., 8], objects[..., 9]
        angle = 0.5 * torch.atan2(objects[..., 10], objects[..., 11] + (objects[..., 7] == 0))
        angle = angle + (hy > hx).to(angle.dtype) * (torch.pi / 2.0)
        axis = torch.stack((angle.cos(), angle.sin()), -1)
        outward = -torch.sign((axis * center).sum(-1, keepdim=True)) * axis
        tip = center + torch.maximum(hx, hy)[..., None] * outward
        return tip, outward, velocity

    def local_geometry(self, ego, objects):
        tip, outward, velocity = self.wall_tip(objects)
        v, w = 0.75 * ego[:, 4:5], 1.1 * ego[:, 5:6]
        relative_v = v - velocity[..., 0]
        toward_end = relative_v * outward[..., 0] - velocity[..., 1] * outward[..., 1]
        yaw_to_end = w * tip[..., 1].sign()
        reach = self.p.forward_limit_mps * F.softplus(self.anticipation.raw_horizon)
        nearby = 1.0 / (1.0 + (tip.norm(dim=-1) / reach).square())
        field = torch.stack(
            (tip[..., 0].abs(), tip[..., 1].abs(), relative_v, toward_end, outward[..., 0], yaw_to_end),
            -1,
        )
        return torch.cat((objects[..., 12:13], objects[..., 7:8], nearby[..., None], field), -1)

    def features(self, ego, objects):
        encoded, neural = super().features(ego, objects)
        local = self.local_geometry(ego, objects).flatten(1)
        return torch.cat((encoded, local[:, None].expand(-1, 2, -1)), -1), neural

    def exposure(self, local):
        return (
            (local[..., 3:9] @ self.entry_weights + self.entry_bias).sigmoid()
            * local[..., 2]
            * local[..., 1]
        )

    def integrate(self, present, exposure, previous, dt):
        decay = torch.exp(-dt / F.softplus(self.entry_log_tau))
        average = decay * previous + (1.0 - decay) * exposure
        memory = torch.lerp(exposure, average, self.use_history) * present
        logits = self.entry_log_gain.exp() * (memory.amax(-1) - self.entry_threshold)
        return memory, logits

    def strong_context(self, strength, local, matched, state, dt):
        return smooth_fraction(strength, self.weak_range[0], self.weak_range[1]), ()

    def permission(self, logits, memory, matched, state, local):
        return (logits + 0.5).clamp(0.0, 1.0), ()

    def dynamics(self, features, state, dt=None, with_value=True, **options):
        n = self.local_fields * self.p.object_slots
        local = features[:, 0, -n:].reshape(len(features), self.p.object_slots, self.local_fields)
        old = features[..., :-n]
        keys = local[..., 0]
        matched = same_tracks(keys, state[4]).to(features.dtype)
        previous = (matched * state[-self.entry_states][:, None, :]).sum(-1)
        elapsed = self.p.step_s if dt is None else dt
        memory, logits = self.integrate(local[..., 1], self.exposure(local), previous, elapsed)
        permit, ongoing = self.permission(logits, memory, matched, state, local)
        _, strength = super().combined_sides(old)
        strong, extra = self.strong_context(strength, local, matched, state, elapsed)
        gate = strength * (1.0 - strong * (1.0 - permit))
        sides = old[:, 0, -4:-2]
        sides = sides + gate[:, None] * (1.0 - sides)
        revised = torch.cat((old[..., :-4], sides[:, None].expand(-1, 2, -1)), -1)
        mean, value, next_state, neural = FlySurfacePassageIntentNetwork.dynamics(
            self, revised, state[: -self.entry_states], dt, with_value, **options
        )
        neural.update(
            wall_retention_activity=gate, wall_entry_permission=permit, wall_entry_memory=memory
        )
        return mean, value, (*next_state, memory, *extra, *ongoing), neural

    def budget(self):
        budget = super().budget()
        budget["dynamic_scalars"] += self.entry_states * self.p.object_slots
        budget["learning"] = "Wall-end approach and progress qualify strong retention changes."
        return budget


class FlyStableWallEntryNetwork(FlyWallEntryNetwork):
    local_fields = 11
    entry_states = 2

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.motion_log_tau = nn.Parameter(torch.zeros(()))
        self.motion_midpoint = nn.Parameter(torch.tensor(0.3))
        self.motion_log_gain = nn.Parameter(torch.tensor(2.0))

    def initial(self, batch, device=None):
        state = super().initial(batch, device)
        return (*state, torch.zeros_like(state[4]))

    def features(self, ego, objects):
        encoded, neural = FlyWallRetentionNetwork.features(self, ego, objects)
        span = (objects[..., 8] - objects[..., 9]).abs()
        extra = torch.stack((span, neural["motion_reliability"]), -1)
        local = torch.cat((self.local_geometry(ego, objects), extra), -1).flatten(1)
        return torch.cat((encoded, local[:, None].expand(-1, 2, -1)), -1), neural

    def filtered_motion_context(self, present, span, reliability, matched, previous, dt):
        carried = (matched * previous[:, None, :]).sum(-1)
        carried = torch.where(matched.any(-1), carried, reliability)
        decay = torch.exp(-dt / F.softplus(self.motion_log_tau))
        average = (reliability + decay * (carried - reliability)) * present
        cue = (span * (1.0 - average)).masked_fill(~present.bool(), float("inf")).amin(-1)
        cue = torch.where(present.any(-1), cue, torch.zeros_like(cue))
        return self.motion_log_gain.exp() * (cue - self.motion_midpoint), average

    def strong_context(self, strength, local, matched, state, dt):
        logits, average = self.filtered_motion_context(
            local[..., 1], local[..., -2], local[..., -1], matched, state[1 - self.entry_states], dt
        )
        return (logits + 0.5).clamp(0.0, 1.0), (average,)


class FlyProgressWallEntryNetwork(FlyStableWallEntryNetwork):
    local_fields = 12
    entry_states = 3

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.onset_speed = nn.Parameter(torch.tensor(0.2))
        self.onset_log_gain = nn.Parameter(torch.tensor(2.0))

    def initial(self, batch, device=None):
        state = super().initial(batch, device)
        return (*state, torch.zeros_like(state[4]))

    def local_geometry(self, ego, objects):
        local = super().local_geometry(ego, objects)
        progress = 0.75 * torch.minimum(ego[:, 4], ego[:, 6])
        return torch.cat((local, progress[:, None, None].expand(-1, objects.shape[1], 1)), -1)

    def permission(self, logits, memory, matched, state, local):
        prior = (matched * state[-1][:, None, :]).sum(-1)
        quiet = (0.5 + self.onset_log_gain.exp() * (self.onset_speed - local[..., 9])).clamp(0.0, 1.0)
        active = (0.5 + self.entry_log_gain.exp() * (memory - self.entry_threshold)).clamp(0.0, 1.0)
        allowed = active * torch.maximum(quiet, (prior > 0).to(quiet.dtype)) * local[..., 1]
        return allowed.amax(-1), (allowed,)
