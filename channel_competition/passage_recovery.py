"""Condition an early intention update and the forward component of a learned yielding response."""

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.object_motion import smooth_fraction
from channel_competition.wall_entry import FlyProgressWallEntryNetwork


class FlyPassageRecoveryNetwork(FlyProgressWallEntryNetwork):
    architecture = "fly_circuit_v37"
    local_fields = 14
    entry_states = 4

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.early_midpoint = nn.Parameter(torch.tensor(1.0))
        self.early_log_gain = nn.Parameter(torch.tensor(1.0))
        self.forward_context = nn.Parameter(torch.zeros(5))
        self.forward_bias = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("early_mix", torch.zeros(()))
        self.register_buffer("cross_mix", torch.zeros(()))
        self.register_buffer("carry_early", torch.ones(()))

    def initial(self, batch, device=None):
        state = super().initial(batch, device)
        return (*state, torch.zeros_like(state[4]))

    def local_geometry(self, ego, objects):
        local = super().local_geometry(ego, objects)
        tip, _, _ = self.wall_tip(objects)
        return torch.cat((local, tip), -1)

    @staticmethod
    def early_cue(local, held):
        x, y = local[..., 10], local[..., 11]
        # The sampled side preference points away from the nearer free end.
        return (-held * y.sign()).relu() * x.relu()

    def permission(self, logits, memory, matched, state, local):
        permit, other = super().permission(logits, memory, matched, state[:-1], local)
        cue = self.early_cue(local, state[3])
        present = local[..., 1]
        proximity = local[..., 2] * present
        nearest = (proximity == proximity.amax(-1, keepdim=True)).to(cue.dtype) * present
        opening = (0.5 + self.early_log_gain.exp() * (cue - self.early_midpoint)).clamp(
            0.0, 1.0
        ) * nearest
        prior = (matched * state[-1][:, None, :]).sum(-1)
        length = F.softplus(self.raw_body_extent)[0]
        alongside = smooth_fraction(local[..., 10] + length, 0.0, length)
        response = torch.maximum(opening, self.carry_early * prior * alongside) * present
        return torch.maximum(permit, self.early_mix * response.amax(-1)), (*other, response)

    def forward_withdrawal(self, fields, native, suppress_travel, suppress_turn):
        across, along, span_n, span_u, speed, axis_x, normal_x = fields[..., :7].unbind(-1)
        distance = (across + span_n).clamp_min(0.0) / normal_x.clamp_min(0.1)
        late = (speed / self.p.forward_limit_mps - axis_x) * distance - (along - span_u)
        signal = torch.stack(
            (
                late.clamp(-2.0, 2.0),
                (across - span_n).clamp(-2.0, 2.0),
                speed,
                native.expand_as(speed),
                suppress_turn,
            ),
            -1,
        )
        learned = (signal @ self.forward_context + self.forward_bias).clamp_min(0.0) * suppress_turn
        return torch.maximum(suppress_travel, self.cross_mix * learned.clamp(max=1.0))
