"""Benchmark-only adapter for the removed legacy LIF. No default model change.
Matched condition shares the current external-current encoder and rate scale;
linear condition preserves legacy ext semantics. Legacy recurrence normalization
and rate smoothing are intentionally unchanged and must be treated as differences.
"""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.sparse import csr_matrix
from lif_backend import LIFNetwork as Current
p=Path(__file__).resolve().parents[1]/'experiments/lif_pair_20261013/sources/legacy_lif.py'
spec=importlib.util.spec_from_file_location('benchmark_legacy_lif',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class _RightMultiply:
    __array_priority__=10000
    def __init__(self,w):self.transpose=csr_matrix(w.T)
    def __rmatmul__(self,s):return np.asarray(self.transpose@s).ravel()
class LegacyAdapter:
    def __init__(self,conn,dt=.005,gain=20.,norm_k=2.,r_max=80.,recurrence_mode='full',input_mode='matched'):
        if recurrence_mode not in ('full','none'):raise ValueError('Invalid recurrence mode')
        if input_mode not in ('matched','linear'):raise ValueError('Invalid input mode')
        if abs(dt/.001-round(dt/.001))>1e-9:raise ValueError('outer dt must match 1ms grid')
        self.dt=dt;self.substeps=round(dt/.001);self.n=conn.n;self.input_mode=input_mode;self.recurrence_mode=recurrence_mode
        self.inner=m.LIFNetwork(conn,dt=.001,gain=gain,bg_noise=0.,seed=0)
        self.W=self.inner.W.copy()
        if recurrence_mode=='none':self.W.fill(0.)
        self.inner.W=_RightMultiply(self.W)
        self.encoder=Current(conn,gain=gain,norm_k=norm_k,r_max=r_max,recurrence_mode=recurrence_mode)
        self.scale=r_max*Current.T_REFRAC
        self.reset()
    def reset(self):
        self.inner.reset();self.r=np.zeros(self.n,dtype=np.float32);self.rate=self.r
    def step(self,ext=None,n=1):
        drive=self.encoder._ext_current(ext) if self.input_mode=='matched' else ext
        for _ in range(int(n)*self.substeps):self.inner.step(drive)
        self.r[:]=self.inner.rate*self.scale
        return self.r
    def pop_rate(self,idx):return float(self.r[idx].mean()) if len(idx) else 0.
    @property
    def s(self):return self.inner.s
    @property
    def v(self):return self.inner.v
