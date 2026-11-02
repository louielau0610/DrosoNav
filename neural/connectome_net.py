"""用 male-cns 连接组权重构建 LIF 脉冲网络。

网络结构完全来自 Janelia FlyEM male-cns:v1.0 的真实连接：节点是真实神经元的 bodyId，
边权是真实突触计数，边的符号由预测递质决定（乙酰胆碱兴奋，GABA 与谷氨酸抑制，
后者在果蝇中主要通过 GluCl 通道起抑制作用）。

本文件不含任何手工设定的连接。可调的只有全局尺度：突触权重到电流的换算系数、
膜时间常数、阈值。这些是生物物理参数，不是连接结构。
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np

# 预测递质 → 符号。果蝇中谷氨酸多为抑制性（GluCl），其余单胺类按兴奋处理。
SIGN = {
    "acetylcholine": +1.0,
    "gaba": -1.0,
    "glutamate": -1.0,
    "dopamine": +1.0,
    "serotonin": +1.0,
    "octopamine": +1.0,
    "histamine": -1.0,
    "unclear": 0.0,
    None: 0.0,
}


class Connectome:
    """连接组子图：神经元表、权重矩阵、按类型与柱状编号的索引。"""

    def __init__(self, path=None, mode="original", seed=0):
        path = pathlib.Path(path or pathlib.Path(__file__).parent.parent
                            / "connectome" / "malecns_subgraph.json")
        d = json.loads(path.read_text())
        self.dataset = d["dataset"]
        self.neurons = d["neurons"]
        self.n = len(self.neurons)
        self.body_ids = [x["bodyId"] for x in self.neurons]
        self.index = {b: i for i, b in enumerate(self.body_ids)}
        self.types = np.array([x["type"] for x in self.neurons])
        self.sides = np.array([x["somaSide"] or "?" for x in self.neurons])
        self.instances = np.array([x["instance"] or "" for x in self.neurons])

        nt = [(x["predictedNt"] or x["consensusNt"] or x["celltypeNt"])
              for x in self.neurons]
        self.nt = np.array([s or "unclear" for s in nt])
        self.sign = np.array([SIGN.get(s, 0.0) for s in nt])

        # 权重矩阵 W[pre, post]，单位是突触数乘以突触前神经元的符号
        W = np.zeros((self.n, self.n), dtype=np.float32)
        for c in d["connections"]:
            i, j = self.index[c["pre"]], self.index[c["post"]]
            W[i, j] += c["weight"]
        if mode not in ("original", "shuffled"):
            raise ValueError("Unknown connectome mode")
        original = W.copy()
        if mode == "shuffled":
            rng = np.random.default_rng(seed)
            # Within postsynaptic cell type, permute targets independently per source.
            # Freeze self edges; preserve each source's weights, sign and type-to-type totals.
            groups = [np.where(self.types == t)[0] for t in sorted(set(self.types))]
            for i in range(self.n):
                for group in groups:
                    targets = group[group != i]
                    if len(targets) > 1 and np.any(W[i, targets]):
                        W[i, targets] = rng.permutation(W[i, targets])
        import hashlib
        self.structure_audit = dict(mode=mode, seed=int(seed),
            original_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
            matrix_sha256=hashlib.sha256(W.tobytes()).hexdigest(),
            nonzero_before=int(np.count_nonzero(original)), nonzero_after=int(np.count_nonzero(W)),
            changed_entries=int(np.count_nonzero(original != W)),
            row_sums_preserved=bool(np.array_equal(original.sum(1), W.sum(1))),
            outgoing_degrees_preserved=bool(np.array_equal(np.count_nonzero(original,axis=1),np.count_nonzero(W,axis=1))),
            diagonal_preserved=bool(np.array_equal(original.diagonal(),W.diagonal())))
        self.syn = W.copy()                       # 未带符号的突触计数
        self.W = W * self.sign[:, None]           # 带符号的权重（原始突触计数）

        # 子网络内部归一化：每个神经元把它在本模型中收到的输入权重归一到总和为 1。
        # 连接组给出的相对强度全部保留，只有整体尺度成为自由参数。
        # 直接用突触计数会饱和，按全脑总输入（n.post）归一化又会让只有少量输入
        # 落在本模型内的神经元（如 DNa02，仅 1.6%）永远驱动不起来。
        self.post_total = np.array([x.get("post") or 1 for x in self.neurons],
                                   dtype=np.float32)
        col = np.abs(self.W).sum(0)
        self.W_rel = (self.W / np.maximum(col, 1e-6)[None, :]).astype(np.float32)
        # 本模型覆盖了该神经元全脑输入的多少，用来给背景噪声定量
        self.in_frac = np.clip(self.syn.sum(0) / self.post_total, 0, 1).astype(np.float32)

    # ---- 索引辅助 ----
    def of_type(self, *types):
        return np.where(np.isin(self.types, types))[0]

    def of_type_side(self, t, side):
        return np.where((self.types == t) & (self.sides == side))[0]

    def pb_glomerulus(self):
        """从 instance 名解析原扇体桥柱编号，例如 EPG(PB08)_L3 → ('L', 3)。

        柱编号即神经元在罗盘环上的角位置，是把机器人朝向映射到具体神经元的依据。
        """
        out = {}
        for i, ins in enumerate(self.instances):
            m = re.search(r"_([LR])(\d)", ins)
            if m:
                out[i] = (m.group(1), int(m.group(2)))
        return out

    def fb_column(self):
        """解析扇形体柱编号，例如 PFL3(PB12c)_L4_C6 → 6。目标方向就注入到这些柱上。"""
        out = {}
        for i, ins in enumerate(self.instances):
            m = re.search(r"_C(\d)", ins)
            if m:
                out[i] = int(m.group(1))
        return out

    def summary(self):
        import collections
        c = collections.Counter(self.types)
        return "; ".join(f"{t}×{n}" for t, n in sorted(c.items()))

