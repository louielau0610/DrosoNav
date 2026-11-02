"""Controlled graph experiment, separate from the deployed v9/native models.
Fixed anatomical encoder and pooling; only recurrence is varied, each readout fitted separately.
"""
from pathlib import Path
import sys,json,math,hashlib
import numpy as np
from .core import Command
from .models import ROOT,digest
sys.path.insert(0,str(ROOT/'neural'))
from connectome_net import Connectome
from circuit_io import CircuitIO
from network_factory import make_network
class Reservoir:
    def __init__(self,mode='original',seed=0):
        self.mode=mode;self.seed=seed;self.encoding=Connectome();self.io=CircuitIO(self.encoding)
        self.graph=Connectome(mode='shuffled' if mode=='shuffled' else 'original',seed=seed)
        self.net=make_network(self.graph,model='rate',matrix_mode='csr',recurrence_mode='none' if mode=='none' else 'full')
        self.groups=[np.flatnonzero((self.encoding.types==typ)&(self.encoding.sides==side)) for typ in ['EPG','PFL3','DNa02','DNa01','DNp01','MDN'] for side in ['L','R']]
        self.mu=self.scale=self.coef=None
    def reset(self):self.net.reset()
    def feature(self,ranges,angles,pose,goal):
        wrapped=(angles+180)%360-180;order=np.argsort(wrapped)
        prox=np.clip((1.5-np.minimum(ranges,3.5))/1.2,0,1)
        bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0])
        ext=self.io.external_input(pose[2],bearing,(np.deg2rad(wrapped[order]),prox[order]))
        # Both phases explicitly retained: pre-observation heading stage, then visual+goal stage.
        reference=self.io.external_input(pose[2],bearing,None)
        self.net.step(reference,n=10);self.net.step(ext,n=10)
        return np.array([f(self.net.r[g]) if len(g) else 0. for g in self.groups for f in [np.mean,np.std]],float)
    def command(self,ranges,angles,pose,goal):
        if self.coef is None:raise RuntimeError('Untrained experimental readout')
        feature=self.feature(ranges,angles,pose,goal);w=float(np.clip(np.r_[1.,(feature-self.mu)/self.scale]@self.coef,-1,1))
        return Command(.15,w),dict(graph_mode=self.mode,features=feature.tolist(),recurrence_nonzero=int(np.count_nonzero(self.net.W)))
    def close(self):pass
    def save(self,path):
        metadata=dict(mode=self.mode,seed=self.seed,graph_sha256=digest(ROOT/'connectome/malecns_subgraph.json'),matrix_sha256=hashlib.sha256(self.net.W.tobytes()).hexdigest(),experiment='controlled_rate_v2',encoder='fixed_original_CircuitIO',phases=[10,10],readout='type_side_mean_std_ridge',online_learning=False)
        np.savez(path,mu=self.mu,scale=self.scale,coef=self.coef,metadata=json.dumps(metadata))
    @classmethod
    def load(cls,path):
        a=np.load(path,allow_pickle=False);m=json.loads(str(a['metadata']));obj=cls(m['mode'],m['seed'])
        if m['experiment']!='controlled_rate_v2' or digest(ROOT/'connectome/malecns_subgraph.json')!=m['graph_sha256'] or hashlib.sha256(obj.net.W.tobytes()).hexdigest()!=m['matrix_sha256']:raise ValueError('Artifact model/graph mismatch')
        obj.mu=a['mu'];obj.scale=a['scale'];obj.coef=a['coef']
        if obj.coef.shape!=(25,) or obj.mu.shape!=(24,) or obj.scale.shape!=(24,) or not np.isfinite(np.r_[obj.mu,obj.scale,obj.coef]).all() or (obj.scale<=0).any():raise ValueError('Invalid readout artifact')
        return obj
