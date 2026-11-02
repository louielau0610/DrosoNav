"""Connectome cache: the subgraph of MaleCNS that the controller simulates.

A cache is a directory with two CSV files written by ``tools/build_connectome.py``
(real data, queried from neuPrint ``male-cns:v1.0``) or by
``tools/synth_connectome.py`` (an idealised stand-in with the same schema).

neurons.csv columns
-------------------
idx        0..N-1, row index used by edges.csv
bodyId     MaleCNS body id (synthetic ids are negative)
type       MaleCNS cell type (e.g. ``LC4``, ``EPG``, ``DNa02``)
instance   MaleCNS instance string (e.g. ``DNp01(GF)_R``)
side       ``L`` / ``R`` / ``M`` (soma side; ``M`` = midline / unknown)
superclass MaleCNS superclass (``visual_projection``, ``descending_neuron``, ...)
nt         neurotransmitter used for the sign (``acetylcholine``/``gaba``/``glutamate``/...)
sign       +1 excitatory, -1 inhibitory (derived from ``nt``)
group      functional group used by encoders/decoders (see ``GROUP_OF_TYPE``)
rf_az      receptive-field azimuth in degrees for visual neurons (NaN otherwise);
           0 = straight ahead, +ve = left (ROS/REP-103 convention, CCW positive)
ring_theta preferred angle in degrees for ring/column neurons (EPG, FC2*, ...), NaN otherwise
soma_x/y/z soma location in dataset voxels (NaN if unknown) — only used for RViz

edges.csv columns
-----------------
pre, post  neuron ``idx``; weight = synapse count (pre -> post)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp

# --------------------------------------------------------------------------------------
# Biology -> controller role mapping.
#
# Visual projection neurons (lobula columnar, LC / LPLC) tile the visual field and
# project to optic glomeruli, where they synapse on descending neurons (DNs).
#   LC4, LPLC2, LC6, LPLC1 : looming / expansion detectors (Wu et al. 2016; Klapoetke 2017;
#                            Ache et al. 2019; Dombrovski et al. 2023)
#   LC16                   : drives backward walking via MDN (Sen et al. 2017)
# Central complex:
#   EPG                    : heading ring attractor (Seelig & Jayaraman 2015)
#   FC2A/B/C               : allocentric goal direction (Mussells Pires et al. 2024)
#   PFL3 -> DNa02          : steering = f(goal - heading) (Westeinde et al. 2024;
#                            Rayshubskiy et al. 2020)
# Descending neurons we read out:
#   DNa02 / DNa03          : turning (ipsilateral)
#   DNp02 / DNp04 / DNp11 / DNp06 : looming-evoked escape turns
#   DNp01 (Giant Fiber)    : looming-evoked stop / takeoff
#   DNp09                  : forward walking / freezing modulation
#   MDN                    : backward walking
# --------------------------------------------------------------------------------------
GROUP_OF_TYPE: Dict[str, str] = {
    "LC4": "vis_loom", "LPLC2": "vis_loom", "LC6": "vis_loom", "LPLC1": "vis_loom",
    "LC16": "vis_near",
    "EPG": "cx_heading",
    "FC2A": "cx_goal", "FC2B": "cx_goal", "FC2C": "cx_goal",
    "DNa02": "dn_steer", "DNa03": "dn_steer",
    "DNp02": "dn_escape_turn", "DNp04": "dn_escape_turn", "DNp11": "dn_escape_turn",
    "DNp06": "dn_escape_turn",
    "DNp01": "dn_stop",
    "DNp09": "dn_forward",
    "MDN": "dn_back",
}

# Sign convention follows Shiu et al. 2024 (Nature) and Lappalainen et al. 2024:
# cholinergic = excitatory, GABA and glutamate (GluCl) = inhibitory in Drosophila.
SIGN_OF_NT: Dict[str, int] = {
    "acetylcholine": +1, "ach": +1, "cholinergic": +1,
    "gaba": -1, "gabaergic": -1,
    "glutamate": -1, "glutamatergic": -1,
    "dopamine": +1, "serotonin": +1, "octopamine": +1, "histamine": -1,
    "unknown": +1, "": +1,
}

GROUPS: List[str] = sorted(set(GROUP_OF_TYPE.values())) + ["inter"]


def group_for_type(t: str) -> str:
    return GROUP_OF_TYPE.get(str(t), "inter")


def sign_for_nt(nt) -> int:
    if nt is None or (isinstance(nt, float) and np.isnan(nt)):
        return +1
    return SIGN_OF_NT.get(str(nt).strip().lower(), +1)


@dataclass
class Connectome:
    neurons: pd.DataFrame
    edges: pd.DataFrame
    source: str = "unknown"
    _groups: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- construction
    @classmethod
    def load(cls, path: str) -> "Connectome":
        """Load a cache directory (or a path to its neurons.csv)."""
        if os.path.isfile(path):
            path = os.path.dirname(path)
        neurons = pd.read_csv(os.path.join(path, "neurons.csv"))
        edges = pd.read_csv(os.path.join(path, "edges.csv"))
        meta_path = os.path.join(path, "META")
        source = open(meta_path).read().strip() if os.path.exists(meta_path) else "unknown"
        return cls(neurons=neurons, edges=edges, source=source).validate()

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.neurons.to_csv(os.path.join(path, "neurons.csv"), index=False)
        self.edges.to_csv(os.path.join(path, "edges.csv"), index=False)
        with open(os.path.join(path, "META"), "w") as f:
            f.write(self.source + "\n")

    def validate(self) -> "Connectome":
        n = self.neurons
        required = ["idx", "bodyId", "type", "instance", "side", "nt", "sign", "group",
                    "rf_az", "ring_theta"]
        for c in required:
            if c not in n.columns:
                raise ValueError(f"neurons.csv missing column {c!r}")
        if not np.array_equal(n["idx"].to_numpy(), np.arange(len(n))):
            raise ValueError("neurons.csv must be sorted with idx = 0..N-1")
        e = self.edges
        if e["pre"].max() >= len(n) or e["post"].max() >= len(n):
            raise ValueError("edges.csv references a neuron idx out of range")
        self._groups = {}
        return self

    # ---------------------------------------------------------------- accessors
    @property
    def N(self) -> int:
        return len(self.neurons)

    def idx(self, group: str | None = None, side: str | None = None,
            types=None) -> np.ndarray:
        """Row indices of neurons matching group / side / type(s)."""
        key = (group, side, tuple(types) if types is not None else None)
        if key in self._groups:
            return self._groups[key]
        m = np.ones(self.N, dtype=bool)
        if group is not None:
            m &= (self.neurons["group"] == group).to_numpy()
        if side is not None:
            m &= (self.neurons["side"] == side).to_numpy()
        if types is not None:
            m &= self.neurons["type"].isin(list(types)).to_numpy()
        out = np.flatnonzero(m)
        self._groups[key] = out
        return out

    def summary(self) -> str:
        n, e = self.neurons, self.edges
        lines = [f"Connectome source: {self.source}",
                 f"{len(n)} neurons, {len(e)} edges, {int(e['weight'].sum())} synapses"]
        g = n.groupby("group").size().sort_values(ascending=False)
        lines.append("groups: " + ", ".join(f"{k}={v}" for k, v in g.items()))
        t = n[n["group"] != "inter"].groupby(["type", "side"]).size()
        lines.append("types : " + ", ".join(f"{k[0]}_{k[1]}={v}" for k, v in t.items()))
        return "\n".join(lines)

    # ---------------------------------------------------------------- weights
    def weight_matrix(self, w_unit_mv: float, max_abs_mv: float | None = None,
                      in_norm_synapses: float | None = None, inh_scale: float = 1.0) -> sp.csr_matrix:
        """Signed post x pre weight matrix in mV per presynaptic spike.

        Each synapse contributes ``w_unit_mv`` mV (sign from the presynaptic
        neurotransmitter), so a connection with k synapses is ``k * w_unit_mv``.
        ``max_abs_mv`` optionally clips very strong connections.

        ``in_norm_synapses``: size normalisation. A neuron whose total input
        synapse count exceeds this value has all its incoming weights scaled by
        ``in_norm_synapses / total_in``. Large neurons (e.g. the Giant Fiber with
        thousands of LPLC2/LC4 inputs) have low input resistance, so a single
        synapse depolarises them far less than it would a small local
        interneuron; this is the simplest proxy for that (uniform-weight models
        such as Shiu et al. 2024 are known to over-excite such hubs).
        """
        pre = self.edges["pre"].to_numpy()
        post = self.edges["post"].to_numpy()
        w = self.edges["weight"].to_numpy(dtype=float) * w_unit_mv
        sign = self.neurons["sign"].to_numpy()[pre]
        w = w * np.where(sign < 0, -inh_scale, 1.0)   # inh_scale: global E/I ratio (1 = uniform)
        if in_norm_synapses:
            total_in = np.bincount(post, weights=self.edges["weight"].to_numpy(dtype=float),
                                   minlength=self.N)
            scale = np.minimum(1.0, in_norm_synapses / np.maximum(total_in, 1.0))
            w = w * scale[post]
        if max_abs_mv is not None:
            w = np.clip(w, -max_abs_mv, max_abs_mv)
        W = sp.csr_matrix((w, (post, pre)), shape=(self.N, self.N))
        W.sum_duplicates()
        return W
