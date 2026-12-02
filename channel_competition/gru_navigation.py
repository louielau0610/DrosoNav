"""Parameter-matched and high-capacity recurrent controls on the shared sensors."""

from dataclasses import asdict

import torch
from torch import nn

from channel_competition.bio_navigation import BioNavigator, BioParameters
from channel_competition.flynav_core import DirectionalCompetition, SensoryFrontend, columns, critic_features, decode_motor, value_network


GRU_UNITS = {
    "gru_matched": 8,
    "gru_large": 64,
    "gru_m2_matched": 8,
    "gru_m2_large": 64,
    "gru_m2_maxpool_large": 64,
    "cfc_m2_matched": 8,
    "track_attn_gru_m2": 48,
}
M2_GRU = "body_aware_gru_m2"
M2_GRU_V2 = "body_aware_gru_m2_v2"
TRACK_ATTN = "body_aware_track_attention_m2"
M2_CFC = "body_aware_cfc_m2"


class BodyAwareGRUNetwork(nn.Module):
    architecture = "body_aware_gru_v3"
    recurrent_state_names = ("gru_hidden",)

    def __init__(self, parameters=None, *, legacy=False, swept=True, architecture=None):
        super().__init__()
        self.p = parameters or BioParameters(units=GRU_UNITS["gru_matched"])
        self.architecture = architecture or type(self).architecture
        v2_frontend = self.architecture in (M2_GRU_V2, TRACK_ATTN)
        self.sensory = SensoryFrontend(columns(), swept=swept, padding_floor=v2_frontend)
        self.directional = (
            DirectionalCompetition(columns(), spatial_only=True, motion_corridor=v2_frontend)
            if self.architecture in (M2_GRU, M2_GRU_V2, M2_CFC, TRACK_ATTN) else None
        )
        # Every column contributes to a learned shared projection before sector pooling.
        self.column_encoder = nn.Linear(22 if self.directional is not None else 18, 3)
        if self.architecture == TRACK_ATTN:
            self.track_encoder = nn.Sequential(nn.Linear(15, 24), nn.Tanh(), nn.Linear(24, 16))
            self.track_score = nn.Linear(16, 1, bias=False)
            track_width = 3 * 16
        else:
            self.track_encoder = nn.Linear(15, 3)
            track_width = self.p.object_slots * 3
        sector_width = 8 * 6 if v2_frontend else 8 * 3
        inputs = 13 + 2 + 2 + len(self.sensory.receptive_offsets) + sector_width + track_width
        n = self.p.units
        self.encode = nn.Linear(inputs + (2 if self.directional is not None else 0), n)
        if self.architecture == M2_CFC:
            from channel_competition.modern_baselines import CfCCell
            self.memory = CfCCell(n)
            self.recurrent_state_names = ("cfc_hidden",)
        else:
            self.memory = nn.GRUCell(n, n)
        self.motor = nn.Linear(n, 2)
        self.legacy = legacy
        self.critic = nn.Sequential(nn.Linear(13 + n, 64), nn.Tanh(), nn.Linear(64, 1)) if legacy else value_network(n)
        self.log_std = nn.Parameter(torch.tensor([-0.85, -0.85]))
        with torch.no_grad():
            self.motor.weight.mul_(0.25)
            self.motor.bias.copy_(torch.tensor([0.35, 0.0]))

    def initial(self, batch, device=None):
        return (self.motor.weight.new_zeros((batch, self.p.units), device=device),)

    def policy(self, ego, objects, state, dt=None, with_value=True, *, body_extent=None, intent_noise=None):
        if self.architecture == TRACK_ATTN:
            # Shared ray casting chooses the first surface at a tied distance.
            # Canonicalize by measured features so ties and sum order are slot-independent.
            objects = torch.where(objects[..., 7:8] > 0, objects, torch.zeros_like(objects))
            fields = objects[..., :12]
            left, right = fields.unsqueeze(2), fields.unsqueeze(1)
            first = (left != right).float().argmax(-1, keepdim=True)
            greater = (left > right).gather(-1, first).squeeze(-1)
            order = greater.long().sum(-1).argsort(-1)
            objects = objects.gather(1, order.unsqueeze(-1).expand_as(objects))
        senses = self.sensory(ego, objects, body_extent)
        columns = torch.cat((
            senses["retinal"], senses["body"], senses["flow"], senses["forecast"][:, None],
            senses["collision"][:, None],
        ), 1)
        bearing = ()
        if self.directional is not None:
            spatial, resultant = self.directional(ego, objects, senses)
            columns = torch.cat((columns, spatial), 1)
            bearing = (resultant,)
        projected = self.column_encoder(columns.transpose(1, 2)).tanh().reshape(-1, 8, 8, 3)
        if self.architecture in (M2_GRU_V2, TRACK_ATTN):
            # Concatenate mean and max across each 45-degree sector so narrow doorway peaks are preserved.
            sectors = torch.cat((projected.mean(2), projected.amax(2)), -1)
        else:
            sectors = projected.mean(2)
        per_track = torch.cat((
            objects[..., :12], senses["frontal_context"][..., None], senses["moving"][..., None],
            senses["approach"][..., None],
        ), -1)
        tracks = self.track_encoder(per_track).tanh()
        valid = objects[..., 7:8] > 0
        if self.architecture == TRACK_ATTN:
            # Tanh-bounded features keep exp(score) finite. All three readouts are zero on the empty set.
            score = self.track_score(tracks).clamp(-20., 20.).exp() * valid
            attention = (score * tracks).sum(1) / score.sum(1).clamp_min(1e-12)
            average = (tracks * valid).sum(1) / valid.sum(1).clamp_min(1)
            peak = torch.where(valid, tracks, -2.).amax(1)
            tracks = torch.cat((average, torch.where(valid.any(1), peak, 0.), attention), -1)
        else:
            tracks = tracks * objects[..., 7:8]
        extent = senses["extent"].expand(ego.shape[0], -1)
        encoded = self.encode(torch.cat((
            ego, extent, senses["brake"], senses["posture"].clamp(-1.0, 2.0), sectors.flatten(1), tracks.flatten(1), *bearing,
        ), -1)).tanh()
        hidden = (self.memory(encoded, state[0], self.p.step_s if dt is None else dt)
                  if self.architecture == M2_CFC else self.memory(encoded, state[0]))
        mean = self.motor(hidden)
        value = None
        if with_value:
            features = (torch.cat((ego, state[0]), -1).detach() if self.legacy else
                        critic_features(ego, senses, objects, state[0]))
            value = self.critic(features).squeeze(-1)
        return mean, value, (hidden,), {"motor_logits": mean, self.recurrent_state_names[0]: hidden}

    def decode(self, latent):
        return decode_motor(latent, self.p)

    def step(self, ego, objects, state, dt=None, generator=None):
        mean, _, state, activity = self.policy(ego, objects, state, dt, with_value=False)
        return self.decode(mean), state, activity

    def budget(self):
        return dict(
            architecture=self.architecture, parameters=asdict(self.p),
            deployment_parameters=sum(p.numel() for n, p in self.named_parameters()
                                      if n != "log_std" and not n.startswith("critic.")),
            recurrent_tensors=1, dynamic_scalars=self.p.units, directional_columns=64,
        )


def load_gru(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["architecture"] not in (BodyAwareGRUNetwork.architecture, M2_GRU, M2_GRU_V2, M2_CFC, TRACK_ATTN):
        raise ValueError("Expected a body-aware GRU checkpoint")
    model = BodyAwareGRUNetwork(BioParameters(**payload["parameters"]), legacy="critic.4.weight" not in payload["model"],
                                swept=len(payload["model"]["sensory.receptive_offsets"]) == 9,
                                architecture=payload["architecture"])
    model.load_state_dict(payload["model"])
    return model.eval(), payload.get("training", {})


class GRUNavigator(BioNavigator):
    def __init__(self, course, checkpoint, runtime=None, backend="onnxruntime"):
        torch.set_num_threads(1)
        model, training = load_gru(checkpoint)
        self.setup(course, model, checkpoint, training, intent_seed=None)
        self.runtime = None
        if runtime is not None:
            from channel_competition.policy_runtime import PolicyRuntime

            self.runtime = PolicyRuntime(runtime, model.recurrent_state_names, backend)

    def policy_step(self, pose, ego, objects, state, dt, generator):
        if self.runtime is None:
            return super().policy_step(pose, ego, objects, state, dt, generator)
        return self.runtime.step(ego, objects, state, dt, ego.new_zeros((1, 1)), self.trace_activity)
