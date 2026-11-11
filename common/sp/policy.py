"""Current S/P policies, independent of retired planar experiments.

Policy definitions only; historical trained checkpoints are not bundled.
Functional/generic/CA are comparisons within the same S/P action domain.
"""
import torch
from torch import nn


class InterfacePolicy(nn.Module):
    """Shared leg S/P recruitment with an explicit four-leg interface."""
    def __init__(self, kind, seeds, legs=4):
        super().__init__()
        specifications = {
            "functional_memory": (16, 10, 1, False),
            "generic_memory": (16, 10, 1, False),
            "ca": (15, 10, 2, False),
            "functional_state": (14, 10, 1, True),
            "generic_state": (14, 10, 1, True),
        }
        inputs, hidden, outputs, self.feedforward = specifications[kind]
        self.kind, self.seeds, self.nseeds = kind, list(seeds), len(seeds)
        self.legs = legs
        weights = [[], [], [], []]
        for seed in seeds:
            torch.manual_seed(seed)
            first, last = nn.Linear(inputs, hidden), nn.Linear(hidden, outputs)
            for group, value in zip(weights, (first.weight, first.bias, last.weight, last.bias)):
                group.append(value.detach().clone())
        self.w1, self.b1, self.w2, self.b2 = [nn.Parameter(torch.stack(v)) for v in weights]
        self.side = torch.tensor([1.]*(legs//2)+[-1.]*(legs//2))[None, None, :, None]
        self.role = torch.tensor([-1., 1.])[None, None, None, :]
        self.state = None
        self.intervention = None


    def reset(self, n):
        self.batch = n // self.nseeds
        self.state = torch.zeros(self.nseeds, self.batch, self.legs, 2)


    def detach(self):
        self.state = self.state.detach()


    def net(self, x):
        shape = x.shape
        x = x.reshape(self.nseeds, -1, shape[-1])
        hidden = torch.tanh(torch.bmm(x, self.w1.transpose(1, 2)) + self.b1[:, None])
        values = torch.sigmoid(torch.bmm(hidden, self.w2.transpose(1, 2)) + self.b2[:, None])
        return values.reshape(*shape[:-1], self.w2.shape[1])


    def forward(self, obs):
        g = obs[0].reshape(self.nseeds, self.batch, 7)
        local = obs[1].reshape(self.nseeds, self.batch, self.legs, 5)
        if self.kind == 'ca':
            side = self.side.expand(self.nseeds, self.batch, -1, -1)
            x = torch.cat([g[:, :, None].expand(-1, -1, self.legs, -1), local, self.state, side], -1)
            values = self.net(x)
        else:
            shape = (self.nseeds, self.batch, self.legs, 2)
            side, role = (self.side.expand(shape), self.role.expand(shape))
            expand = lambda a: a[:, :, None, None].expand(shape)
            loc = local[:, :, :, None].expand(-1, -1, -1, 2, -1)
            slip, contact = (loc[..., 1], loc[..., 2])
            if self.kind == 'no_local' or self.intervention == 'no_local':
                slip, contact = (torch.zeros_like(slip), torch.zeros_like(contact))
            aligned = self.kind not in ('generic', 'generic_state', 'generic_memory')
            direction = -side * role if aligned else 1.0
            features = [expand(g[..., 0]) * direction, expand(g[..., 4]) * direction, expand(g[..., 6]) * (role if aligned else 1.0), expand(g[..., 1]), slip, contact, loc[..., 3], loc[..., 4], side, role]
            if self.kind in ('functional_state', 'generic_state', 'functional_memory', 'generic_memory'):
                features += [loc[..., 0], expand(g[..., 2]), expand(g[..., 5]), expand(g[..., 3])]
            if not self.feedforward:
                previous = torch.zeros_like(self.state) if self.intervention == 'no_history' else self.state
                features += [previous, previous.flip(-1)]
            values = self.net(torch.stack(features, -1)).squeeze(-1)
        if self.intervention == 'fixed_activity':
            values = self.fixed_activity.expand_as(values)
        self.state = values
        self.activity = values.reshape(-1, self.legs, 2)
        short, extend = values.unbind(-1)
        return (-0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * local[..., 4]).reshape(-1, self.legs)


    def clip_gradients(self, maximum=2.0):
        norm = torch.sqrt(sum((p.grad.flatten(1).square().sum(1) for p in self.parameters())))
        scale = (maximum / (norm + 1e-06)).clamp(max=1.0)
        for parameter in self.parameters():
            parameter.grad.mul_(scale.reshape(-1, *[1] * (parameter.ndim - 1)))


    def single_weights(self, index):
        return {name: parameter.detach()[index:index + 1].clone() for name, parameter in self.named_parameters()}
