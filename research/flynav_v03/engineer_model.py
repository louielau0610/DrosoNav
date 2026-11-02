"""Matched lightweight recurrent policies with the same legal observations."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.flynav_v03.features import assets


class EngineeringPolicy(nn.Module):
    def __init__(self,name,visual_size=288,control_size=18,hidden=48):
        super().__init__();self.name=name;self.hidden=hidden
        self.visual=nn.Sequential(nn.Linear(visual_size,64),nn.LayerNorm(64),nn.SiLU())
        data,_,_=assets()
        self.register_buffer('readout',torch.tensor(np.block([[data['L'].bio,np.zeros((71,2))],[np.zeros((55,2)),data['R'].bio]]),dtype=torch.float32))
        self.gain=nn.Parameter(torch.zeros(126),requires_grad=name=='Bio')
        self.threshold=nn.Parameter(torch.zeros(126),requires_grad=name=='Bio')
        if name=='Small':self.branch=nn.Sequential(nn.Linear(126,16),nn.SiLU(),nn.Linear(16,4))
        self.encoder=nn.Sequential(nn.Linear(64+4+control_size,64),nn.SiLU())
        self.memory=nn.GRU(64,hidden,batch_first=True)
        self.action=nn.Linear(hidden,9)
        self.cost=nn.Linear(hidden,9)

    def forward(self,visual,cells,control,state=None):
        if self.name=='Bio':
            activity=F.relu(cells*F.softplus(self.gain)-self.threshold)
            branch=torch.log1p(activity@self.readout)
        else:branch=self.branch(cells)
        x=self.encoder(torch.cat([self.visual(visual),branch,control],-1))
        h,state=self.memory(x,state)
        return self.action(h),self.cost(h),state

    def act(self,obs,state=None):
        with torch.no_grad():
            v,c,p=[torch.from_numpy(obs[k])[None,None] for k in ['visual','cells','control']]
            logits,cost,state=self(v,c,p,state)
            return int(logits[0,0].argmax()),state


class PredictivePolicy(EngineeringPolicy):
    """Learn candidate ranking over image-estimated motion, with recurrent context.

    Kinematics supplies features, not a fixed action selector or safety override.
    """
    def __init__(self,name):
        super().__init__(name)
        self.action.requires_grad_(False);self.cost.requires_grad_(False)
        self.rank=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,1))
        self.context=nn.Linear(self.hidden,8)
        self.adjust=nn.Sequential(nn.Linear(22,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,visual,cells,control,state=None,candidates=None):
        if self.name=='Bio':branch=torch.log1p(F.relu(cells*F.softplus(self.gain)-self.threshold)@self.readout)
        else:branch=self.branch(cells)
        x=self.encoder(torch.cat([self.visual(visual),branch,control],-1));h,state=self.memory(x,state)
        h=h[:,-candidates.shape[1]:]
        context=self.context(h).unsqueeze(-2).expand(*h.shape[:-1],27,8)
        costs=self.rank(candidates).squeeze(-1)+.2*self.adjust(torch.cat([candidates,context],-1)).squeeze(-1)
        costs=costs.reshape(*h.shape[:-1],3,9).min(-2).values
        return -costs*3,costs,state

    def act(self,obs,state=None):
        with torch.no_grad():
            values=[torch.from_numpy(obs[k])[None,None] for k in ['visual','cells','control']]
            candidates=torch.from_numpy(obs['candidates'])[None,None]
            logits,_,state=self(*values,state=state,candidates=candidates)
            return int(logits[0,0].argmax()),state


class SafetyPolicy(PredictivePolicy):
    """Explicit learned candidate hazard and progress, both used in control."""
    def __init__(self,name):
        super().__init__(name)
        self.hazard=nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,visual,cells,control,state=None,candidates=None):
        if self.name=='Bio':branch=torch.log1p(F.relu(cells*F.softplus(self.gain)-self.threshold)@self.readout)
        else:branch=self.branch(cells)
        x=self.encoder(torch.cat([self.visual(visual),branch,control],-1));h,state=self.memory(x,state)
        h=h[:,-candidates.shape[1]:];context=self.context(h).unsqueeze(-2).expand(*h.shape[:-1],27,8)
        progress=self.rank(candidates).squeeze(-1)+.1*self.adjust(torch.cat([candidates,context],-1)).squeeze(-1)
        risk=self.hazard(candidates).squeeze(-1)
        self.training_risk=risk;self.training_progress=progress
        # Neural classifier output supplies the penalty; no geometric teacher at runtime.
        costs=progress+100*(risk>0).float()+.02*risk
        costs=costs.reshape(*h.shape[:-1],3,9).min(-2).values
        return -costs*3,costs,state
