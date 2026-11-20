"""Learn when visible extended surfaces support releasing an extreme held preference."""

import torch
from torch import nn

from channel_competition.passage_intent import FlySurfacePassageIntentNetwork


class FlyWallRetentionNetwork(FlySurfacePassageIntentNetwork):
    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.retention_slope = nn.Parameter(torch.tensor(1.0))
        self.retention_bias = nn.Parameter(torch.tensor(0.10))

    @staticmethod
    def surface_evidence(objects, reliability):
        # One compact or confidently moving detection weakens the extra release.
        present = objects[..., 7] > 0
        span = (objects[..., 8] - objects[..., 9]).abs() * (1.0 - reliability)
        minimum = span.masked_fill(~present, float("inf")).amin(-1)
        return torch.where(present.any(-1), minimum, torch.zeros_like(minimum))

    def features(self, ego, objects):
        encoded, neural = super().features(ego, objects)
        cue = self.surface_evidence(objects, neural["motion_reliability"])
        visible = objects[..., 7].amax(-1)
        fields = torch.stack((cue, visible), -1)
        return torch.cat((encoded, fields[:, None].expand(-1, 2, -1)), -1), neural

    def combined_sides(self, features):
        cue, visible = features[:, 0, -2:].unbind(-1)
        gate = (cue * self.retention_slope + self.retention_bias).clamp(0.0, 1.0) * visible
        sides = features[:, 0, -4:-2]
        return sides + gate[:, None] * (1.0 - sides), gate

    def dynamics(self, features, state, dt=None, with_value=True, **options):
        sides, gate = self.combined_sides(features)
        revised = torch.cat((features[..., :-4], sides[:, None].expand(-1, 2, -1)), -1)
        output = super().dynamics(revised, state, dt, with_value, **options)
        output[-1]["wall_retention_activity"] = gate
        return output

    def budget(self):
        return dict(
            super().budget(),
            learning="Learned sensory modulation of held intention from visible shapes and motion.",
        )
