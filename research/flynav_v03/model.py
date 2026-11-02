"""Real LC4 support, learned local opponency, and matched artificial controls."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.flynav_v03.features import assets


def positive(x):
    return F.softplus(x) / np.log(2.)


def causal_filter(x, retention):
    state = torch.zeros_like(x[:, 0])
    result = []
    for t in range(x.shape[1]):
        state = retention * state + (1-retention) * x[:, t]
        result.append(state)
    return torch.stack(result, 1)


class LC4Branch(nn.Module):
    def __init__(self, mode='LC4_gain', scrambled=False, bound=.25):
        super().__init__()
        self.mode, self.bound = mode, bound
        data, _, _ = assets()
        rng = np.random.default_rng(303)
        self.sizes = [71, 55]
        for side in ('L', 'R'):
            d = data[side]
            k = d.kernel.copy()
            if scrambled:
                k = k[:, rng.permutation(k.shape[1])]
            self.register_buffer('K_'+side, torch.tensor(k, dtype=torch.float32))
            self.register_buffer('W_'+side, torch.tensor(d.bio, dtype=torch.float32))
            self.register_buffer('counts_'+side, torch.tensor(d.raw_weights, dtype=torch.float32))
            self.register_buffer('ids_'+side, torch.tensor(d.body_ids.astype(np.int64)))
            self.register_buffer('q_'+side, torch.tensor(d.cell_q, dtype=torch.float32))
            if mode == 'LC4_sparse_tune':
                ij = np.array(np.nonzero(k))
                self.register_buffer('edges_'+side, torch.tensor(ij))
                self.register_parameter('delta_'+side, nn.Parameter(torch.zeros(ij.shape[1])))
        self.scrambled = scrambled
        self.gain = nn.Parameter(torch.zeros(126))
        self.threshold = nn.Parameter(torch.zeros(126))
        self.norm = nn.Parameter(torch.zeros(126))
        self.time = nn.Parameter(torch.full((126,), -3.))
        self.readout_gain = nn.Parameter(torch.zeros(4))
        if mode == 'LC4_frozen':
            self.requires_grad_(False)

    def kernel(self, side):
        k = getattr(self, 'K_'+side)
        if self.mode != 'LC4_sparse_tune':
            return k
        ij = getattr(self, 'edges_'+side)
        tuned = k.clone()
        tuned[ij[0], ij[1]] = k[ij[0], ij[1]] * (1+self.bound*torch.tanh(getattr(self, 'delta_'+side)))
        return tuned  # Exact support preserved; no zero-edge parameters.

    def regularizer(self):
        if self.mode != 'LC4_sparse_tune':
            return self.gain.sum()*0
        return sum(getattr(self, 'delta_'+s).tanh().square().mean() for s in ('L','R'))

    def forward(self, x):
        # Fixed Kz is cached by the image-only frontend; tune/scramble recompute it.
        if self.scrambled and 'scrambled_cells' in x and self.mode != 'LC4_sparse_tune':
            cells = x['scrambled_cells']
        elif self.mode == 'LC4_sparse_tune' or self.scrambled:
            cells = torch.cat([x['z'][..., :867] @ self.kernel('L').T,
                               x['z'][..., 867:] @ self.kernel('R').T], -1)
        else:
            cells = x['cells']
        h = F.relu(cells*positive(self.gain) - self.threshold)
        h = h / (1+positive(self.norm)*h)
        h = causal_filter(h, torch.sigmoid(self.time))
        return torch.cat([h[..., :71]@self.W_L, h[..., 71:]@self.W_R], -1)*positive(self.readout_gain)


class LocalBranch(nn.Module):
    def __init__(self, frozen=False, scrambled=False, no_inhibition=False):
        super().__init__()
        self.outward = nn.Parameter(torch.zeros(9,4,2))
        self.inward = nn.Parameter(torch.zeros(9,4,2))
        self.pool = nn.Parameter(torch.zeros(9,4,2))
        self.radius_mix = nn.Parameter(torch.zeros(9,4,1))
        self.time = nn.Parameter(torch.full((9,), -3.))
        self.interaction = nn.Parameter(torch.zeros(9))
        self.no_inhibition = no_inhibition
        self.scrambled = scrambled
        self.register_buffer('permutation', torch.tensor([2,3,0,1] if scrambled else [0,1,2,3]))
        if frozen:
            self.requires_grad_(False)

    def forward(self, x):
        e = x['exc_scrambled' if self.scrambled else 'exc'].reshape(*x['exc'].shape[:-1],9,4,2)
        i = x['inh_scrambled' if self.scrambled else 'inh'].reshape_as(e)
        valid = x['local_valid'].reshape_as(e)
        # Convex blend of two already-local surround rings; cannot add distant support.
        mix = torch.sigmoid(self.radius_mix)
        i = mix*i + (1-mix)*i.flip(-1)
        e, i = e*positive(self.outward), i*positive(self.inward)
        if self.no_inhibition:
            i = i*0
        a = F.relu((e-i)/(1+e+i))*valid
        arms = (a*torch.softmax(self.pool,-1)).sum(-1)
        h = arms.mean(-1) + positive(self.interaction)*(arms[...,0]*arms[...,1]+arms[...,2]*arms[...,3])/2
        return causal_filter(h, torch.sigmoid(self.time))


class FlyNav(nn.Module):
    def __init__(self, name, lc4_mode='LC4_gain', hidden=32, sparse_bound=.25):
        super().__init__()
        self.name = name
        self.lc4 = LC4Branch('LC4_frozen' if name=='BioFrozen' else lc4_mode,
                             scrambled=name=='BioScrambled',bound=sparse_bound)
        self.local = LocalBranch(name=='BioFrozen', name=='BioScrambled', name=='NoLocalInhibition')
        if name in ('UnstructuredSmall','LEARNED_spatial','L2_fixed','MASK-only','MOMENT','NoLC4'):
            self.lc4.requires_grad_(False)
        if name in ('UnstructuredSmall','LEARNED_spatial','L2_fixed','MASK-only'):
            self.local.requires_grad_(False)
        # 64->2 is the historical two-filter spatial feature model. Its original
        # risk predictor is fitted separately without changing its definition.
        width = 2 if name=='LEARNED_spatial' else 8
        if name in ('UnstructuredSmall','LEARNED_spatial'):
            self.artificial = nn.Sequential(nn.Linear(64,width),nn.ReLU(),nn.Linear(width,13))
        self.register_buffer('qmean',torch.zeros(64))
        self.register_buffer('qscale',torch.ones(64))
        self.risk_head = nn.Sequential(nn.Linear(58,hidden),nn.ReLU(),nn.Linear(hidden,3))
        self.policy_head = nn.Sequential(nn.Linear(126,hidden),nn.ReLU(),nn.Linear(hidden,9))

    def fit_scaler(self, q):
        flat = q.reshape(-1,64)
        self.qmean.copy_(torch.nan_to_num(torch.nanmean(flat,0)))
        filled = torch.where(torch.isfinite(flat),flat,self.qmean)
        self.qscale.copy_(filled.std(0).clamp_min(.01))

    def representation(self, x):
        name = self.name
        if name in ('UnstructuredSmall','LEARNED_spatial'):
            q = torch.where(torch.isfinite(x['q']),x['q'],self.qmean)
            f = self.artificial((q-self.qmean)/self.qscale)
        elif name=='MASK-only':
            f = x['valid'][...,:13]*0
        elif name=='L2_fixed':
            f = torch.cat([x['l2']*0, x['l2'][...,:4]*0],-1)
            f = torch.cat([f[...,:4],x['l2']],-1)
        else:
            local = self.local(x)
            if name=='NoLC4':
                lc4 = local[...,:4]*0
            elif name=='MOMENT':
                c = x['cells']
                lc4 = torch.stack([c[...,:71].mean(-1),(c[...,:71]*self.lc4.q_L).sum(-1)/(c[...,:71].sum(-1)+1e-6),
                                  c[...,71:].mean(-1),(c[...,71:]*self.lc4.q_R).sum(-1)/(c[...,71:].sum(-1)+1e-6)],-1)
            else:
                lc4 = self.lc4(x)
            f = torch.cat([lc4,local],-1)
        return torch.cat([f,x['valid']],-1)

    def forward(self, x):
        f = self.representation(x)
        count = torch.arange(1,f.shape[1]+1,device=f.device)[None,:,None]
        temporal = torch.cat([f,f.cumsum(1)/count],-1)
        risk = self.risk_head(temporal)
        context = x.get('context',torch.zeros((*f.shape[:2],4),device=f.device))
        # MASK-only is a risk diagnostic; never included as a deployed policy.
        policy = self.policy_head(torch.cat([temporal,x['image'],context],-1))
        return dict(risk=risk[...,0], direction=risk[...,1:3], action=policy, features=temporal)

    def counts(self):
        return dict(trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    frozen_parameters=sum(p.numel() for p in self.parameters() if not p.requires_grad),
                    fixed_buffer_elements=sum(p.numel() for p in self.buffers()),
                    risk_trainable=sum(p.numel() for n,p in self.named_parameters()
                                       if p.requires_grad and not n.startswith('policy_head')))
