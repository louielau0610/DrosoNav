"""路径积分：把目标向量存在扇形体柱状群体里，用自身运动更新。

复用 Stone 等（Current Biology 2017）蜜蜂中央复合体模型里 CPU4 记忆层的做法：
向量以正弦型群体码存在一圈柱子上，每一步把「速度 × 朝向」按余弦调谐累加进去，
读出时取群体向量。该模型被多次复现，并驱动过地面机器人与微型飞行器。

在果蝇里对应的细胞类型已经清楚，而且本项目的连接组子图里都有：
    PFN（把朝向与速度写进扇形体） → hDelta（做向量积分） → PFL3（与朝向比较）
连接组中 PFNd → hDeltaB 有 20,165 个突触，hDeltaA / hDeltaI / hDeltaM → PFL3
分别有 3,881 / 3,468 / 2,428 个突触。

这里的柱相位不是均匀假设出来的，而是顺着连接组算出来的：
    EPG 的相位由原扇体桥柱编号给出
    → PFN 的相位由 EPG→PFN 的突触加权圆均值
    → hDelta 的相位由 PFN→hDelta 的突触加权圆均值

存的量是「机器人指向目标的向量」。每一步按自身位移更新：
    M ← M − 位移向量
读出角度即当前应当前往的方向，读出幅度即剩余距离。绕行之后向量会自动指回目标，
不需要重新读取绝对坐标，这正是路径积分的意义。
"""
from __future__ import annotations

import numpy as np

from connectome_net import Connectome

# 与 PFL3 有实质连接的 hDelta 类型（突触数见模块说明）
HD_TYPES = ("hDeltaA", "hDeltaI", "hDeltaM", "hDeltaB")
PFN_TYPES = ("PFNd", "PFNv")


class PathIntegrator:
    def __init__(self, conn: Connectome, epg_phase=None, epg_idx=None):
        self.c = conn
        if epg_idx is None:
            g = conn.pb_glomerulus()
            epg_idx = conn.of_type("EPG")
            epg_phase = np.array([
                2 * np.pi * ((g[i][1] - 1) / 8.0) + (np.pi / 8 if g[i][0] == "R" else 0.0)
                for i in epg_idx])
        self.epg, self.epg_phase = epg_idx, epg_phase

        self.pfn = conn.of_type(*PFN_TYPES)
        self.pfn_phase = self._phase_from(self.epg, self.epg_phase, self.pfn)
        ok_pfn = np.isfinite(self.pfn_phase)
        self.pfn, self.pfn_phase = self.pfn[ok_pfn], self.pfn_phase[ok_pfn]

        self.hd = conn.of_type(*HD_TYPES)
        self.hd_phase = self._phase_from(self.pfn, self.pfn_phase, self.hd)

        # 只保留相位能定下来的柱（上游权重非零）
        ok = np.isfinite(self.hd_phase)
        self.hd, self.hd_phase = self.hd[ok], self.hd_phase[ok]
        # 读出矩阵：柱相位分布不均匀，用最小二乘拟合正弦分量比朴素群体向量精确。
        # 设计矩阵为 [cos φ, sin φ, 1]，回归系数直接给出向量的两个分量。
        A = np.stack([np.cos(self.hd_phase), np.sin(self.hd_phase),
                      np.ones_like(self.hd_phase)], axis=1)
        self.readout = np.linalg.pinv(A)
        self.reset()

    def _phase_from(self, src_idx, src_phase, dst_idx):
        """用突触权重把上游的相位传到下游：加权圆均值。

        只用相位已知的上游神经元；相位未知的会让整列求和变成 NaN。
        """
        good = np.isfinite(src_phase)
        w = self.c.syn[np.ix_(np.asarray(src_idx)[good], dst_idx)]
        ph_src = np.asarray(src_phase)[good]
        tot = w.sum(0)
        vec = (w * np.exp(1j * ph_src)[:, None]).sum(0)
        return np.where(tot > 0, np.angle(np.where(tot > 0, vec, 1) / np.maximum(tot, 1e-9)), np.nan)

    # ---- 记忆 ----
    def reset(self, vector=(0.0, 0.0)):
        """把一个向量写进柱状记忆。vector 是世界坐标下「从当前位置指向目标」的向量。"""
        self.mem = self._encode(np.asarray(vector, dtype=float))

    def _encode(self, v):
        mag = float(np.hypot(*v))
        ang = float(np.arctan2(v[1], v[0]))
        return mag * np.cos(self.hd_phase - ang)

    def update(self, displacement):
        """按本步的世界坐标位移更新记忆：目标向量减去已经走过的位移。"""
        self.mem = self.mem - self._encode(np.asarray(displacement, dtype=float))

    def step(self, speed, heading, dt):
        """用「速度 × 朝向」更新，这一路对应 PFN 把自身运动写进扇形体。"""
        self.update((speed * dt * np.cos(heading), speed * dt * np.sin(heading)))

    def decode(self):
        """群体向量读出：返回 (方向, 剩余距离)。"""
        if len(self.hd) == 0:
            return 0.0, 0.0
        a, b, _ = self.readout @ self.mem
        return float(np.arctan2(b, a)), float(np.hypot(a, b))

    def drive(self, gain=1.0):
        """给 hDelta 群体的输入，使网络里的真实神经元也携带这段记忆。"""
        return gain * np.clip(self.mem, 0.0, None)


if __name__ == "__main__":
    c = Connectome()
    pi = PathIntegrator(c)
    print(f"PFN 柱 {len(pi.pfn)} 个，hDelta 柱 {len(pi.hd)} 个")
    print(f"hDelta 相位范围 {np.rad2deg(pi.hd_phase).min():.0f}° .. {np.rad2deg(pi.hd_phase).max():.0f}°")

    # 编码 / 读出精度
    print("\n编码与读出精度")
    errs, mags = [], []
    for ang in range(0, 360, 30):
        for dist in (1.0, 3.0):
            pi.reset((dist * np.cos(np.deg2rad(ang)), dist * np.sin(np.deg2rad(ang))))
            a, m = pi.decode()
            errs.append((np.rad2deg(a) - ang + 180) % 360 - 180)
            mags.append(m / dist)
    print(f"  方向误差 平均 {np.mean(errs):+.2f}°  标准差 {np.std(errs):.2f}°")
    print(f"  幅度比值 平均 {np.mean(mags):.3f}  标准差 {np.std(mags):.3f}")

    # 绕行后能否指回目标
    print("\n绕行测试：目标在正前方 4 m，先向左绕 2 m，再前进 2 m")
    pi.reset((4.0, 0.0))
    path = [(0.0, 2.0), (2.0, 0.0)]       # 先向 y 走 2 m，再向 x 走 2 m
    for dx, dy in path:
        pi.update((dx, dy))
        a, m = pi.decode()
        print(f"  位移 ({dx:+.1f},{dy:+.1f}) 后：应前往 {np.rad2deg(a):+7.1f}°，剩余 {m:.2f} m")
    truth = np.array([4.0, 0.0]) - np.array([2.0, 2.0])
    print(f"  真值：{np.rad2deg(np.arctan2(truth[1], truth[0])):+7.1f}°，{np.hypot(*truth):.2f} m")
