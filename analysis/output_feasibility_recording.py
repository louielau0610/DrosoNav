"""Passive internal-step observation for the bounded Original-only diagnosis."""
import ctypes as ct

import numpy as np


class InternalRecorder:
    """Call the frozen LIF update with an additional write-only observation buffer."""

    def __init__(self, library, indices):
        self.library = ct.CDLL(str(library))
        self.fn = self.library.advance_recorded
        self.fn.argtypes = ([ct.c_int] * 3 + [ct.c_void_p] * 20 +
                            [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p])
        self.fn.restype = None
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)

    def step(self, net, external, n=10):
        """Return [internal step, observed cell, v/I/a/s/rho] after each update."""
        assert getattr(net, "online_learning", None) is None
        ie = net._ext_current(external)
        if getattr(net, "_source_matrix", None) is not net._csr:
            net._source_matrix = net._csr
            net._source_columns = net._csr.tocsc()
        matrix = net._source_columns
        arrays = [net.pars, ie, matrix.data, matrix.indptr, matrix.indices,
                  net.group, net._group_count, net.v, net.v_observer, net.s,
                  net.I, net.I_readout, net.a, net.rho, net.r, net.refrac,
                  None, None, None, None]
        steps = int(n) * net.substeps
        values = np.empty((steps, len(self.indices), 5), dtype=np.float64)
        self.fn(net.n, net.n_groups, steps,
                *[ct.c_void_p(x.ctypes.data) if x is not None else None for x in arrays],
                0, ct.c_void_p(self.indices.ctypes.data), len(self.indices),
                ct.c_void_p(values.ctypes.data))
        net.rate = net.r
        return values
