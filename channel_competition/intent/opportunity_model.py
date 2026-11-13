"""Historical passage memory with a separately supervised opportunity readout.

The readout forecasts checked immediate availability over the next trusted
half-interval. It is an engineering head, not claimed biological connectivity
or a learned navigation value function. Future targets are offline only.
"""
import torch
from torch import nn
from .models import RateMemory, GRUMemory, UNITS
from .decision import OPPORTUNITY_FEATURES


class OpportunityPolicy(nn.Module):
    def __init__(self, kind='split'):
        super().__init__()
        self.core = GRUMemory(geometry_context=True) if kind == 'gru' else RateMemory(kind)
        self.readout = nn.Linear(len(OPPORTUNITY_FEATURES)+2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def initial(self, batch, device=None):
        return self.core.initial(batch, device)

    def step(self, features, state, distance, dt=.1, valid=None, *, opportunity):
        logits, state, info = self.core.step(features, state, distance, dt, valid)
        inputs = torch.cat([opportunity, info['H'][..., None], info['P'][..., None]], -1)
        forecast = self.readout(inputs).squeeze(-1)
        info['opportunity_logit'] = forecast
        info['opportunity_probability'] = torch.sigmoid(forecast)
        return logits, state, info

    def budget(self):
        result = self.core.budget()
        result.update(trainable_parameters=sum(p.numel() for p in self.parameters()),
                      shared_opportunity_trace_scalars=UNITS,
                      readout_parameters=sum(p.numel() for p in self.readout.parameters()))
        return result
