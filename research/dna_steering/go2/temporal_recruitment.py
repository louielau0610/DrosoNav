"""Experimental effect-conditioned recruitment components, not a deployed policy.

K has axes [batch, horizon, outcome, channel]. Its action is a 20 ms pulse
about a declared continuation. Fast calibration requires a matured prediction
residual; a tracking error is not a substitute for that residual.
"""
import numpy as np
import torch
from torch import nn

HORIZONS = (.02, .04, .12, .24)
RADIUS = float(np.hypot(.1934, .0465 + .0955))


class EffectPredictor(nn.Module):
    """Shared leg predictor with pooled context; no friction/tau input."""
    def __init__(self, global_dim=12, local_dim=18, hidden=32, horizons=4, outcomes=4):
        super().__init__()
        self.horizons, self.outcomes = horizons, outcomes
        self.net = nn.Sequential(nn.Linear(global_dim + 2 * local_dim, hidden),
                                 nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, horizons * outcomes * 2))

    def forward(self, global_state, local_state):
        legs = local_state.shape[1]
        common = global_state[:, None].expand(-1, legs, -1)
        context = local_state.mean(1, keepdim=True).expand(-1, legs, -1)
        k = self.net(torch.cat([common, local_state, context], -1))
        return k.reshape(-1, legs, self.horizons, self.outcomes, 2).permute(
            0, 2, 3, 1, 4).flatten(-2)


class RecruitmentCell(nn.Module):
    """Bounded population dynamics with effect-tied lateral interactions.

The initialized cell is projected gradient descent. Learned channel-shared
corrections are inside the recruitment dynamics, not a post-policy allocator.
They are deliberately untrained in the mechanism pilot.
"""
    def __init__(self, steps=8, hidden=8):
        super().__init__()
        self.steps = steps
        self.correction = nn.Sequential(nn.Linear(5, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, kernel, desired_change, anchor, radius=.02, regularization=1e-4,
                allowed=None):
        # Outcomes must already be normalized and weighted by the caller.
        matrix = kernel.flatten(1, 2)
        target = desired_change.flatten(1)
        gram = matrix.transpose(1, 2) @ matrix
        drive = (matrix.transpose(1, 2) @ target[..., None]).squeeze(-1)
        lipschitz = torch.linalg.matrix_norm(gram, ord=2) + regularization
        lower = torch.maximum(-anchor, torch.full_like(anchor, -radius))
        upper = torch.minimum(1 - anchor, torch.full_like(anchor, radius))
        if allowed is not None:
            lower, upper = lower * allowed, upper * allowed
        delta = torch.zeros_like(anchor)
        for _ in range(self.steps):
            feedback = (gram @ delta[..., None]).squeeze(-1)
            gradient = drive - feedback - regularization * delta
            features = torch.stack([gradient / lipschitz[:, None], delta, anchor,
                                    lower, upper], -1)
            proposal = delta + gradient / lipschitz[:, None]
            proposal = proposal + .1 * radius * torch.tanh(self.correction(features).squeeze(-1))
            delta = torch.maximum(lower, torch.minimum(upper, proposal))
        return anchor + delta, delta


class MatureEffectMemory:
    """Local RLS correction, explicitly supplied with time-aligned observations.

Separate covariance per horizon prevents early observations from updating
late effects. Unexcited directions retain their prior. The pilot resets this
local memory at each anchor; it is not a learned cross-state adaptor.
"""
    def __init__(self, prior, prior_precision=1e-8):
        self.kernel = np.asarray(prior, dtype=float).copy()
        horizons, _, channels = self.kernel.shape
        self.covariance = np.tile(np.eye(channels)[None] / prior_precision, (horizons, 1, 1))

    def update(self, horizon_index, action_delta, observed_change, elapsed):
        h = horizon_index
        if elapsed + 1e-9 < HORIZONS[h]:
            raise ValueError("The outcome has not arrived at this horizon.")
        u = np.asarray(action_delta, dtype=float)
        p = self.covariance[h]
        gain = p @ u / (1 + u @ p @ u)
        innovation = np.asarray(observed_change) - self.kernel[h] @ u
        self.kernel[h] += np.outer(innovation, gain)
        self.covariance[h] = p - np.outer(gain, u @ p)
        return innovation
