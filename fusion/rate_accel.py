"""Explicit batched CSR numerical engine; original rate/dense remains untouched."""
import ctypes
import numpy as np
from .models import ROOT

def attach(net):
    from rate_net import RateNetwork
    if not isinstance(net,RateNetwork) or getattr(net,'matrix_mode',None)!='csr':raise ValueError('Rate accelerator requires explicit rate/CSR')
    library=ctypes.CDLL(str(ROOT/'support/_rate_kernel.so'));call=library.rate_step
    i32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');f32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    call.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,i32,i32,f32,i32,f64,f32,ctypes.c_void_p,ctypes.c_double,ctypes.c_double,ctypes.c_double];call.restype=None
    mat=net._csr;ptr=np.ascontiguousarray(mat.indptr,dtype=np.int32);idx=np.ascontiguousarray(mat.indices,dtype=np.int32);data=np.ascontiguousarray(mat.data,dtype=np.float32);group=np.ascontiguousarray(net.group,dtype=np.int32);counts=np.bincount(group,minlength=net.n_groups).astype(float)
    def step(ext=None,n=1):
        if not isinstance(n,int) or n<0:raise ValueError('Invalid step count')
        drive=None if ext is None else np.ascontiguousarray(ext,dtype=np.float32)
        if drive is not None and (drive.shape!=(net.n,) or not np.isfinite(drive).all()):raise ValueError('Invalid external drive')
        call(net.n,net.n_groups,n,ptr,idx,data,group,counts,net.r,None if drive is None else drive.ctypes.data,net.dt/net.tau,net.norm_k,net.r_max)
        return net.r
    net.step=step;net.explicit_engine='rate_cpp_csr';return net
