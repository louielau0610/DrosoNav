"""E0 training-only models and causal sequence supervision.

The four original coordinate policies are imported unchanged. The ordinary GRU
is a separately labelled 170-parameter, shared-leg history comparator.
"""
import numpy as np
import torch
from torch import nn
from ..policy import InterfacePolicy

from .e0_config import METHODS, CORE_METHODS


class OrdinaryGRU(nn.Module):
    def __init__(self, seeds):
        super().__init__()
        self.seeds=list(seeds);self.nseeds=len(seeds);self.kind='gru';self.legs=4
        groups=[[] for _ in range(6)]
        for seed in seeds:
            torch.manual_seed(seed)
            cell=nn.GRUCell(13,3);head=nn.Linear(3,2)
            for group,value in zip(groups,(cell.weight_ih,cell.weight_hh,cell.bias_ih,cell.bias_hh,head.weight,head.bias)):
                group.append(value.detach().clone())
        for name,values in zip(('wi','wh','bi','bh','wo','bo'),groups):setattr(self,name,nn.Parameter(torch.stack(values)))
        self.side=torch.tensor([1.,1.,-1.,-1.])[None,None,:,None]
        self.state=None;self.hidden=None

    def forward(self, obs):
        g=obs[0].reshape(self.nseeds,self.batch,7)
        local=obs[1].reshape(self.nseeds,self.batch,4,5)
        x=torch.cat([g[:,:,None].expand(-1,-1,4,-1),local,
                     self.side.expand(self.nseeds,self.batch,-1,-1)],-1)
        shape=x.shape[:-1]
        x=x.reshape(self.nseeds,-1,13);h=self.hidden.reshape(self.nseeds,-1,3)
        gi=torch.bmm(x,self.wi.transpose(1,2))+self.bi[:,None]
        gh=torch.bmm(h,self.wh.transpose(1,2))+self.bh[:,None]
        ir,iz,inn=gi.chunk(3,-1);hr,hz,hn=gh.chunk(3,-1)
        reset=torch.sigmoid(ir+hr);update=torch.sigmoid(iz+hz)
        h=(1-update)*torch.tanh(inn+reset*hn)+update*h
        self.hidden=h.reshape(*shape,3)
        self.state=torch.sigmoid(torch.bmm(h,self.wo.transpose(1,2))+self.bo[:,None]).reshape(*shape,2)
        self.activity=self.state.reshape(-1,4,2)
        short,extend=self.state.unbind(-1)
        return (-.03*short+(.03-.03*short+.04*extend)*local[...,4]).reshape(-1,4)

    clip_gradients=InterfacePolicy.clip_gradients
    single_weights=InterfacePolicy.single_weights


def model_for(method, seeds, device='cpu'):
    kind=METHODS[method][0]
    model=OrdinaryGRU(seeds) if kind=='gru' else InterfacePolicy(kind,seeds,4)
    model.to(device)
    model.side=model.side.to(device)
    if hasattr(model,'role'):model.role=model.role.to(device)
    return model


def reset_model(model, batch, device):
    model.batch=batch
    neutral=torch.tensor([1.,0.],device=device)
    model.state=neutral.expand(model.nseeds,batch,4,2).clone()
    if model.kind=='gru':model.hidden=torch.zeros(model.nseeds,batch,4,3,device=device)


def tensor_data(raw, device):
    return {k:torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in raw.items()}


def sample_windows(lengths, seeds, step, batch=32, time_steps=50, eligible=None):
    episodes=[];starts=[]
    for seed in seeds:
        rng=np.random.default_rng(seed*100000+step)
        pool=np.arange(len(lengths)) if eligible is None else eligible[seed]
        e=rng.choice(pool,size=batch)
        start=np.array([rng.integers(max(1,int(lengths[j])-time_steps+1)) for j in e])
        episodes.append(e);starts.append(start)
    return np.asarray(episodes),np.asarray(starts)


def training_loss(model, data, lengths, method, step, batch=32, burn=20, learn=30, eligible=None):
    device=data['global_obs'].device
    mode,labels=METHODS[method][1:]
    if mode=='single':
        # Match the sequence arm's 32*30 supervised state samples per seed.
        es=[];ts=[]
        for seed in model.seeds:
            rng=np.random.default_rng(seed*100000+step)
            pool=np.arange(len(lengths)) if eligible is None else eligible[seed]
            e=rng.choice(pool,size=batch*learn)
            t=np.array([rng.integers(int(lengths[j])) for j in e])
            es.append(e);ts.append(t)
        e=torch.as_tensor(np.asarray(es),device=device);t=torch.as_tensor(np.asarray(ts),device=device)
        g=data['global_obs'][e,t];local=data['local_obs'][e,t];target=data['teacher'][e,t]
        model.batch=batch*learn;model.state=data['teacher_history'][e,t]
        command=model((g.reshape(-1,7),local.reshape(-1,4,5))).reshape(model.nseeds,-1,4)
        short,extend=target.unbind(-1)
        target_command=-.03*short+(.03-.03*short+.04*extend)*local[...,4]
        loss=((command-target_command)/.06).square().mean((1,2))
        return loss+.05*(model.state-target).square().mean((1,2,3))
    episodes,starts=sample_windows(lengths,model.seeds,step,batch,burn+learn,eligible)
    e=torch.as_tensor(episodes,device=device)
    times=torch.as_tensor(starts,device=device)
    reset_model(model,batch,device)
    # Physical filter at the segment origin is a measured past execution state.
    # Neural history is never initialized from teacher activities.
    filtered=data['filtered_before'][e,times].clone();teacher_filter=filtered.clone()
    neutral=torch.tensor([1.,0.],device=device)
    rate=1-np.exp(-.01/.08)
    total=torch.zeros(model.nseeds,device=device);denom=torch.zeros_like(total)
    previous=model.state
    for i in range(burn+learn):
        ti=(times+i).clamp(max=data['global_obs'].shape[1]-1)
        g=data['global_obs'][e,ti];local=data['local_obs'][e,ti]
        target=data['teacher'][e,ti];ramp=data['ramp'][e,ti][...,None,None]
        if mode=='forced':model.state=data['teacher_history'][e,ti]
        model((g.reshape(-1,7),local.reshape(-1,4,5)))
        raw=model.state;applied=(1-ramp)*neutral+ramp*raw
        target_applied=(1-ramp)*neutral+ramp*target
        pair=data['cosine_pair'][e,ti]
        step_loss=torch.zeros(model.nseeds,batch,device=device)
        for half in range(2):
            filtered=filtered+rate*(applied-filtered)
            teacher_filter=teacher_filter+rate*(target_applied-teacher_filter)
            short,extend=filtered.unbind(-1);sref,pref=teacher_filter.unbind(-1)
            cosine=pair[...,half,:]
            command=-.03*short+(.03-.03*short+.04*extend)*cosine
            desired=-.03*sref+(.03-.03*sref+.04*pref)*cosine
            step_loss+=.5*((command-desired)/.06).square().mean(-1)
        if labels:step_loss+=.05*(raw-target).square().mean((-1,-2))
        step_loss+=.002*(raw-previous).square().mean((-1,-2))
        if i>=burn:
            valid=data['valid'][e,ti]
            total+=(step_loss*valid).sum(1);denom+=valid.sum(1)
        if i==burn-1:
            model.state=model.state.detach()
            if model.kind=='gru':model.hidden=model.hidden.detach()
            filtered=filtered.detach();teacher_filter=teacher_filter.detach()
        previous=model.state
    return total/denom.clamp_min(1)


def weights_numpy(weights):
    return {name:value.detach().cpu().numpy().copy() for name,value in weights.items()}
