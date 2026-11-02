"""连接组约束的发放率网络。

与 LIF 版本共用同一套权重（`Connectome.W_rel`，来自 male-cns 的真实突触计数与
预测递质符号），只是把单元的输出从脉冲换成发放率：

    τ · dr/dt = −r + f( G · Wᵀ r + ext )
    f(x) = r_max · tanh( max(x, 0) / r_max )

这样做的原因：本模型只截取全脑的一个子图，缺少其余输入带来的平衡，脉冲版在
真实权重下呈双稳态（要么静默要么饱和），需要逐群体拟合增益才能稳定。发放率版本
保留了连接组给出的全部相对权重结构，动力学稳定、可重复，适合先把闭环跑通。

自由参数只有三个，且都是全局的：G（总增益）、τ（时间常数）、r_max（饱和发放率）。
"""
from __future__ import annotations

import numpy as np

from connectome_net import Connectome


class RateNetwork:
    def __init__(self, conn: Connectome, dt=5e-3, tau=50e-3, gain=20.0, r_max=80.0,
                 norm_k=2.0, recurrence_mode="full"):
        if recurrence_mode not in ("full", "none"):
            raise ValueError("Unknown recurrence_mode")
        self.recurrence_mode = recurrence_mode
        self.c = conn
        self.n = conn.n
        self.dt = dt
        self.tau = tau
        self.gain = gain
        self.r_max = r_max
        self.norm_k = norm_k
        self.W = (conn.W_rel * gain).astype(np.float32)
        if recurrence_mode == "none":
            self.W.fill(0.0)
        # 分型除法归一化用的分组：同一细胞类型的神经元互相压制彼此的增益。
        # 这代表本模型未包含的局部抑制回路；视小叶的对比归一化与中央复合体的
        # 环抑制都是这种形式。没有它，类型内部的强自连接（如 LPLC2→LPLC2 共
        # 4.6 万突触）会让整群饱和，方位信息丢失。
        utypes, inv = np.unique(conn.types, return_inverse=True)
        self.group = inv.astype(np.int32)
        self.n_groups = len(utypes)
        self.reset()

    def reset(self):
        self.r = np.zeros(self.n, dtype=np.float32)

    @staticmethod
    def _f(x, r_max):
        return r_max * np.tanh(np.maximum(x, 0.0) / r_max)

    def recurrent_input(self):
        return self.r @ self.W

    def step(self, ext=None, n=1):
        for _ in range(n):
            rec = self.recurrent_input()
            if self.norm_k:
                # 只对递归部分做除法归一化：它代表同类型神经元之间未建模的局部抑制。
                # 外部感觉输入不参与归一化，否则整群发放率会被钉死、对输入不敏感。
                m = np.bincount(self.group, weights=self.r, minlength=self.n_groups) \
                    / np.bincount(self.group, minlength=self.n_groups)
                rec = rec / (1.0 + self.norm_k * m[self.group])
            drive = rec if ext is None else rec + ext
            target = self._f(drive, self.r_max)
            self.r += (self.dt / self.tau) * (target - self.r)
        return self.r

    def pop_rate(self, idx):
        return float(self.r[idx].mean()) if len(idx) else 0.0
