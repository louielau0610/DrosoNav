"""Vectorised leaky-integrate-and-fire network on a sparse connectome.

Model (same family as Shiu et al. 2024, "A Drosophila computational brain
model reveals sensorimotor processing", Nature):

    tau_m dV/dt = (V_rest - V) + R*I_ext(t)
    on presynaptic spike j:  V_i += W[i, j]        (delta synapse, 1-step delay)
    V >= V_th  ->  spike, V = V_reset, refractory for t_ref

All voltages in mV, times in ms.  ``I_ext`` is expressed directly as a
depolarisation rate (mV/ms).  Every neuron shares the same parameters — the
only neuron-specific information is the connectome itself (counts + sign).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class LIFParams:
    dt_ms: float = 1.0
    tau_m_ms: float = 20.0
    v_rest_mv: float = -52.0
    v_th_mv: float = -45.0
    v_reset_mv: float = -52.0
    t_ref_ms: float = 2.2
    w_unit_mv: float = 0.275      # mV per synapse per presynaptic spike (Shiu et al. 2024)
    w_max_mv: float = 6.0         # clip for extremely strong single connections
    inh_scale: float = 1.0            # multiplier on inhibitory synapses (global E/I ratio)
    in_norm_synapses: float = 160.0   # size normalisation of high fan-in neurons (see Connectome.weight_matrix)
    noise_mv: float = 0.3         # Gaussian membrane noise std per step (desynchronises identical cells)
    rate_tau_ms: float = 60.0     # EMA time constant for the firing-rate readout
    adapt_mv: float = 0.0         # spike-frequency adaptation: hyperpolarising increment per spike (mV)
    adapt_tau_ms: float = 200.0   # ...and its decay time constant


class LIFNetwork:
    def __init__(self, W: sp.csr_matrix, params: LIFParams, seed: int = 0):
        self.p = params
        self.W = W.tocsr()
        self.N = W.shape[0]
        self.rng = np.random.default_rng(seed)
        self.reset()
        self._decay = np.exp(-params.dt_ms / params.tau_m_ms)
        self._rate_decay = np.exp(-params.dt_ms / params.rate_tau_ms)
        self._ref_steps = int(np.ceil(params.t_ref_ms / params.dt_ms))
        self._adapt_decay = np.exp(-params.dt_ms / params.adapt_tau_ms)

    def reset(self) -> None:
        p = self.p
        self.v = np.full(self.N, p.v_rest_mv, dtype=np.float64)
        self.ref = np.zeros(self.N, dtype=np.int32)
        self.spikes = np.zeros(self.N, dtype=np.float64)   # last step's spikes (0/1)
        self.rate_hz = np.zeros(self.N, dtype=np.float64)  # EMA firing rate
        self.adapt = np.zeros(self.N, dtype=np.float64)    # adaptation variable (mV)
        self.t_ms = 0.0

    def step(self, i_ext_mv_per_ms: np.ndarray | None = None) -> np.ndarray:
        """Advance one dt. Returns the boolean spike vector for this step."""
        p = self.p
        # synaptic input from last step's spikes (1-step axonal delay)
        syn = self.W @ self.spikes if self.spikes.any() else 0.0
        # exact exponential leak + external drive + synaptic jumps
        dv_ext = 0.0 if i_ext_mv_per_ms is None else i_ext_mv_per_ms * p.dt_ms
        self.v = p.v_rest_mv + (self.v - p.v_rest_mv) * self._decay + dv_ext + syn
        if p.adapt_mv > 0:
            self.adapt *= self._adapt_decay
            self.v -= self.adapt * (1.0 - self._decay)   # adaptation acts like a hyperpolarising current
        if p.noise_mv > 0:
            self.v += self.rng.normal(0.0, p.noise_mv, self.N)
        refractory = self.ref > 0
        self.v[refractory] = p.v_reset_mv
        self.ref[refractory] -= 1
        fired = (self.v >= p.v_th_mv) & ~refractory
        self.v[fired] = p.v_reset_mv
        self.ref[fired] = self._ref_steps
        if p.adapt_mv > 0:
            self.adapt[fired] += p.adapt_mv
        self.spikes = fired.astype(np.float64)
        # rate readout in Hz: EMA of (spike / dt)
        self.rate_hz = self.rate_hz * self._rate_decay + \
            self.spikes * (1.0 - self._rate_decay) * (1000.0 / p.dt_ms)
        self.t_ms += p.dt_ms
        return fired

    def run(self, n_steps: int, i_ext_mv_per_ms: np.ndarray | None = None) -> np.ndarray:
        """Run n steps with constant external drive; returns spike counts per neuron."""
        counts = np.zeros(self.N, dtype=np.int64)
        for _ in range(n_steps):
            counts += self.step(i_ext_mv_per_ms)
        return counts
