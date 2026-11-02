"""Explicit optional numerical accelerator. Same states, phases, time and learning rule."""
import ctypes as ct
from pathlib import Path
import numpy as np
from lif_backend import LIFNetwork
class CppLIFNetwork(LIFNetwork):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  if self.bg_noise:raise ValueError('cpp backend currently requires bg_noise=0; no implicit RNG change')
  self.library=ct.CDLL(str(Path(__file__).with_name('_lif_kernel.so')));self.fn=self.library.advance
  self.fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*20+[ct.c_int];self.fn.restype=None
  self.pars=np.array([self.beta,self.alpha,self.gamma,self.V_REST,self.V_TH,self.refrac_steps,self.DA,self.r_scale,self.norm_k,self.hz_ref,self.DT_INTERNAL/self.TAU_RATE,self.DT_INTERNAL/self.VOLTAGE_OBSERVER_TAU,self.DT_INTERNAL,np.exp(-self.DT_INTERNAL/.02),np.exp(-self.DT_INTERNAL/.5)],dtype=np.float64)
 def step(self,ext=None,n=1):
  from online_learning import OnlineLearning
  learner=getattr(self,'online_learning',None)
  if learner is not None and type(learner).spikes is not OnlineLearning.spikes:raise ValueError('cpp only supports verified standard eligibility recurrence')
  ie=self._ext_current(ext)
  if getattr(self,"_source_matrix",None) is not self._csr:
   self._source_matrix=self._csr;self._source_columns=self._csr.tocsc()
  m=self._source_columns
  arrays=[self.pars,ie,m.data,m.indptr,m.indices,self.group,self._group_count,self.v,self.v_observer,self.s,self.I,self.I_readout,self.a,self.rho,self.r,self.refrac,learner.trace if learner else None,learner.eligibility if learner else None,np.ascontiguousarray(learner.pre) if learner else None,np.ascontiguousarray(learner.post) if learner else None]
  self.fn(self.n,self.n_groups,int(n)*self.substeps,*[ct.c_void_p(x.ctypes.data) if x is not None else None for x in arrays],len(learner.pre) if learner else 0)
  self.rate=self.r;return self.r
