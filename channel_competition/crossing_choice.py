"""Opponent crossing responses from the observed room to wait and the time to pass."""

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.object_motion import FlyConfidentContactNetwork, same_tracks, smooth_fraction


class FlyCrossingChoiceNetwork(FlyConfidentContactNetwork):
    """Let the inherited response give way when a track can reach the crossing before the body clears it."""

    recurrent_state_names = (*FlyConfidentContactNetwork.recurrent_state_names, "yield_memory")

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.choice_weight = nn.Parameter(torch.ones(2))
        self.choice_bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("response_lag_s", torch.tensor(self.p.step_s))
        self.register_buffer("withdrawal", torch.ones(2))
        self.register_buffer("retain_yield", torch.ones(()))

    def initial(self, batch, device=None):
        parent = super().initial(batch, device)
        return (*parent, torch.zeros_like(parent[4]))

    def timing(self, geometry, forward):
        across, along, span_n, span_u, speed, axis_x, normal_x, _ = geometry.unbind(-1)
        vmax = self.p.forward_limit_mps
        width = F.softplus(self.anticipation.raw_width)[0]
        horizon = F.softplus(self.anticipation.raw_horizon)
        near = across - span_n
        far = across + span_n
        distance = far.clamp_min(0.0) / normal_x.clamp_min(1e-5)
        # Sum the calibrated forward-speed transient, using the current measured speed.
        stop_room = near - self.response_lag_s * forward[:, None].clamp_min(0.0) * normal_x
        pass_time = (distance / vmax + self.response_lag_s * (1.0 - forward[:, None] / vmax)).clamp_min(
            0.0
        )
        # Positive lateness means the leading edge can arrive before even the fast passage.
        late = speed * pass_time - axis_x * distance - (along - span_u)
        eligibility = smooth_fraction(vmax * normal_x * horizon - near, 0.0, width) * smooth_fraction(
            speed * horizon - (along - span_u), 0.0, width
        )
        holding = smooth_fraction(along + span_u, 0.0, width) * smooth_fraction(far, 0.0, width)
        return torch.stack((stop_room, late), -1), eligibility, holding

    def choice_logits(self, margins):
        width = F.softplus(self.anticipation.raw_width)[0]
        return (self.choice_weight.clamp_min(0.0) * (margins / width).clamp(-4.0, 4.0)).sum(
            -1
        ) + self.choice_bias

    def features(self, ego, objects):
        features, neural = super().features(ego, objects)
        geometry = features[:, 0, -self.p.object_slots * 10 :].reshape(len(ego), self.p.object_slots, 10)
        margins, eligible, holding = self.timing(geometry[..., :8], 0.75 * ego[:, 4])
        moving = geometry[..., 9]
        confidence = smooth_fraction(self.choice_logits(margins), 0.0, 2.0)
        trigger = confidence * eligible * moving * geometry[..., 6]
        fields = torch.stack((objects[..., 12], trigger, holding), -1).flatten(1)
        neural.update(
            stopping_room_m=margins[..., 0], fast_pass_lateness_m=margins[..., 1], yield_trigger=trigger
        )
        return torch.cat((features, fields[:, None].expand(-1, 2, -1)), -1), neural

    def dynamics(self, features, state, dt=None, with_value=True, **options):
        width = self.p.object_slots * 3
        keys, new, holding = (
            features[:, 0, -width:].reshape(len(features), self.p.object_slots, 3).unbind(-1)
        )
        previous = (same_tracks(keys, state[4]).to(new.dtype) * state[-1][:, None, :]).sum(-1)
        elapsed = self.p.step_s if dt is None else dt
        decay = torch.exp(-elapsed / F.softplus(self.anticipation.raw_horizon))
        retained = torch.maximum(new, self.retain_yield * decay * previous) * holding
        suppress = tuple(retained * w for w in self.withdrawal)
        mean, value, updated, neural = super().dynamics(
            features[..., :-width].contiguous(),
            state[:-1],
            dt,
            with_value,
            passage_suppression=suppress,
            **options,
        )
        neural["yield_memory"] = retained
        return mean, value, (*updated, retained), neural

    def budget(self):
        result = super().budget()
        result["dynamic_scalars"] += self.p.object_slots
        result["learning"] = (
            "Per-track choice uses stopping room and clearance timing to withdraw the extra passage response."
        )
        return result
