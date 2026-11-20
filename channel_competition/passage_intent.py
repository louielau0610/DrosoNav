"""Condition the persistence of a sampled side preference on opposing observed surfaces."""

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.crossing_choice import FlyCrossingChoiceNetwork
from channel_competition.object_motion import smooth_fraction


class FlyPassageIntentNetwork(FlyCrossingChoiceNetwork):
    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.raw_held_limit = nn.Parameter(torch.zeros(()))
        self.register_buffer("global_contraction", torch.zeros(()))

    def flank_pairs(self, objects, reliability):
        """Each side receives paired support when its facing edge lies closer to the forward axis."""
        center = 4.0 * objects[..., :2]
        if self.p.raw_tracks:
            center = center + (1.2 * objects[..., 2:4]) * (2.0 * objects[..., 5:6])
        x, y = center.unbind(-1)
        angle = 0.5 * torch.atan2(objects[..., 10], objects[..., 11] + (objects[..., 7] == 0))
        c, s = angle.cos().abs(), angle.sin().abs()
        length, width = F.softplus(self.raw_body_extent).unbind()
        hx, hy = objects[..., 8], objects[..., 9]
        dx, dy = hx * c + hy * s, hx * s + hy * c
        side_gap = y.abs() - dy
        reach = F.softplus(self.anticipation.raw_horizon) * self.p.forward_limit_mps
        near = (
            smooth_fraction(x, 0.0, length)
            * smooth_fraction(reach + length - (x - dx), 0.0, length)
            * smooth_fraction(reach + 2 * width - side_gap, 0.0, width)
            * objects[..., 7]
            * (1.0 - reliability)
        )
        # Only combine surfaces that flank the body and whose longitudinal intervals
        # can simultaneously be reached by the robot's front and rear.
        separation = (x[:, :, None] - x[:, None, :]).abs() - dx[:, :, None] - dx[:, None, :]
        pair = near[:, :, None] * near[:, None, :] * (y[:, :, None] * y[:, None, :] < 0)
        pair = pair * smooth_fraction(2.0 * length - separation, 0.0, length)
        closer = smooth_fraction(side_gap[:, None, :] - side_gap[:, :, None], 0.0, 2.0 * width)
        return y, pair * closer, center, angle

    def flank_activity(self, objects, reliability):
        y, pairs, _, _ = self.flank_pairs(objects, reliability)
        return self.side_support(y, pairs)

    @staticmethod
    def side_support(y, pairs):
        support = pairs.amax(-1)
        return torch.stack(((support * (y > 0)).amax(-1), (support * (y < 0)).amax(-1)), -1)

    def features(self, ego, objects):
        features, neural = super().features(ego, objects)
        sides = self.flank_activity(objects, neural["motion_reliability"])
        neural["flank_activity"] = sides
        return torch.cat((features, sides[:, None].expand(-1, 2, -1)), -1), neural

    def retained_intent(self, held, sides):
        activity = torch.where(held >= 0.0, sides[:, :1], sides[:, 1:])
        activity = torch.lerp(activity, torch.ones_like(activity), self.global_contraction)
        excess = (held.abs() - F.softplus(self.raw_held_limit)).relu()
        return held - activity * held.sign() * excess

    def dynamics(self, features, state, dt=None, with_value=True, **options):
        revised = self.retained_intent(state[3], features[:, 0, -2:])
        previous = (*state[:3], revised, *state[4:])
        mean, value, updated, neural = super().dynamics(
            features[..., :-2].contiguous(), previous, dt, with_value, **options
        )
        neural["held_intent_change"] = revised - state[3]
        return mean, value, updated, neural

    def budget(self):
        return dict(
            super().budget(), learning="Learned retention of sampled intention near opposing surfaces."
        )


class FlySurfacePassageIntentNetwork(FlyPassageIntentNetwork):
    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.section_limit_m = nn.Parameter(torch.tensor(1.0))

    def section_gaps(self, objects, center, angle):
        # Gap between the two measured rectangles along the nearer surface's short axis.
        hx, hy = objects[..., 8], objects[..., 9]
        normal = angle + (hx > hy).to(angle.dtype) * (torch.pi / 2.0)
        nx, ny = normal.cos(), normal.sin()
        delta = center[:, None, :, :] - center[:, :, None, :]
        projected = (delta[..., 0] * nx[:, :, None] + delta[..., 1] * ny[:, :, None]).abs()
        relative = angle[:, None, :] - normal[:, :, None]
        far_span = hx[:, None, :] * relative.cos().abs() + hy[:, None, :] * relative.sin().abs()
        return projected - torch.minimum(hx, hy)[:, :, None] - far_span

    def flank_activity(self, objects, reliability):
        y, pairs, center, angle = self.flank_pairs(objects, reliability)
        gaps = self.section_gaps(objects, center, angle)
        width = F.softplus(self.raw_body_extent)[1]
        joint = smooth_fraction(self.section_limit_m - gaps, -width / 2.0, width / 2.0)
        return self.side_support(y, pairs * joint)
