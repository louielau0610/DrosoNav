"""Neuron and matrix backends are explicit; defaults preserve the rate baseline."""
import numpy as np
from rate_net import RateNetwork
from lif_backend import LIFNetwork

def make_network(conn, model='rate', matrix_mode='dense', lif_engine='numpy', **kwargs):
    if model not in ('rate', 'lif', 'lif_legacy_matched', 'lif_legacy_linear'): raise ValueError('neuron_model must be rate or lif')
    if matrix_mode not in ('dense', 'csr'): raise ValueError('matrix_mode must be dense or csr')
    if model.startswith('lif_legacy_'):
        if lif_engine!='numpy':raise ValueError('cpp is not a legacy adapter')
        if matrix_mode != 'csr': raise ValueError('Legacy benchmark adapter requires csr')
        from experimental_lif_adapter import LegacyAdapter
        return LegacyAdapter(conn,input_mode='matched' if model.endswith('matched') else 'linear',**kwargs)
    if lif_engine not in ('numpy','cpp'):raise ValueError('Unknown lif_engine')
    cls=RateNetwork if model=='rate' else LIFNetwork
    if lif_engine=='cpp':
        if model!='lif' or matrix_mode!='csr':raise ValueError('cpp requires formal lif/csr')
        from lif_cpp import CppLIFNetwork
        cls=CppLIFNetwork
    net = cls(conn, **kwargs)
    net.lif_engine=lif_engine
    if matrix_mode == 'csr':
        from scipy.sparse import csr_matrix
        # Source rows / target columns: r @ W equals W.T @ r.
        net._csr = csr_matrix(net.W.T)
        net.recurrent_input = lambda: np.asarray(net._csr @ (net.r if model == 'rate' else net.s)).ravel()
    net.matrix_mode = matrix_mode
    return net
