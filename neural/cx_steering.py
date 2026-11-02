"""中央复合体转向环路：按已发表且经机器人验证的模型实现，再用 MaleCNS 连接组约束。

功能形式取自两条线索：
  1. Stone 等（Current Biology 2017）的蜜蜂中央复合体路径积分与转向模型。
     该模型的 CPU1 层把「目标向量」与「朝向环」相比较，左右两半的活动差即转向指令，
     后续被多次复现并用于驱动地面机器人与微型飞行器。
  2. Westeinde 等与 Mussells Pires 等（Nature 2024）在果蝇上确认的 PFL3 机制：
     左右 PFL3 的扇形体（目标）输入与原扇体桥（朝向）输入之间存在 ±90° 的解剖偏移，
     两侧输出分别驱动对侧的 LAL，相减即得自我中心的转向信号。

与抽象模型不同的是，这里的两件事直接取自 MaleCNS 连接组，不是理想化假设：
  - 每个 PFL3 的偏好朝向由它收到的 EPG 突触加权平均得出；
  - 每个 PFL3 归到左转还是右转，由它投向左右 DNa02 的真实突触数决定
    （连接组中 DNa02 左侧 84% 的 PFL3 输入来自原扇体桥右半球，右侧反之）。

因此转向信号的「形状」来自已验证模型，「连线」来自真实连接组。
"""
from __future__ import annotations

import numpy as np

from connectome_net import Connectome


class CXSteering:
    def __init__(self, conn: Connectome, offset_deg=90.0, threshold=0.0):
        self.c = conn
        self.offset = np.deg2rad(offset_deg)
        self.threshold = threshold

        self.epg = conn.of_type("EPG")
        g = conn.pb_glomerulus()
        self.epg_phase = np.array([
            2 * np.pi * ((g[i][1] - 1) / 8.0) + (np.pi / 8 if g[i][0] == "R" else 0.0)
            for i in self.epg])

        self.pfl3 = conn.of_type("PFL3")
        # 偏好朝向：以 EPG→PFL3 的突触数为权重做圆均值
        w = conn.syn[np.ix_(self.epg, self.pfl3)]
        tot = w.sum(0)
        vec = (w * np.exp(1j * self.epg_phase)[:, None]).sum(0)
        self.pfl3_phase = np.angle(np.where(tot > 0, vec / np.maximum(tot, 1e-9), 0))

        # 左右归属：看每个 PFL3 投向左右 DNa02 的突触数之差
        dL = conn.of_type_side("DNa02", "L")
        dR = conn.of_type_side("DNa02", "R")
        wl = conn.syn[np.ix_(self.pfl3, dL)].sum(1)
        wr = conn.syn[np.ix_(self.pfl3, dR)].sum(1)
        self.to_left = wl / np.maximum(wl + wr, 1e-9)     # 投向左侧 DNa02 的比例
        self.to_right = 1.0 - self.to_left
        # 有 DNa02 投射的 PFL3 才参与转向
        self.has_dn = (wl + wr) > 0

    def drive(self, heading, goal):
        """给出每个 PFL3 应当收到的输入强度。

        每个 PFL3 同时接收两路：扇形体来的目标方向输入，与原扇体桥来的朝向输入。
        朝向输入相对该神经元的偏好朝向有 ±90° 偏移，偏移方向由它投向哪一侧 DNa02 决定。
        """
        sign = np.where(self.to_right > self.to_left, +1.0, -1.0)
        goal_term = np.cos(self.pfl3_phase - goal)
        head_term = np.cos(self.pfl3_phase + sign * self.offset - heading)
        return np.clip(goal_term + head_term - self.threshold, 0.0, None)

    def calibrate(self, heading, n=16):
        """按当前朝向对读出做零点与幅度校准。

        真实连接组里左右 PFL3 的柱覆盖不完全对称，直接相减会带一个直流偏置。
        这里在给定朝向下对目标方向绕一圈取平均得到零点，用极差归一化幅度。
        这是读出层的校准，不改动网络本身。
        """
        gs = heading + np.linspace(0, 2 * np.pi, n, endpoint=False)
        vals = np.array([self._motor_raw(heading, g) for g in gs])
        span = max(vals.max() - vals.min(), 1e-6)
        return float(vals.mean()), float(span)

    def motor(self, heading, goal):
        """校准后的转向信号，范围约 ±0.5，正值表示应向左转。"""
        bias, span = self.calibrate(heading)
        return (self._motor_raw(heading, goal) - bias) / span

    def _motor_raw(self, heading, goal):
        """理想读出：左右 PFL3 活动之差，正值表示应向左转（与 ROS 的 +yaw 一致）。"""
        a = self.drive(heading, goal)
        left = float((a * self.to_left * self.has_dn).sum())
        right = float((a * self.to_right * self.has_dn).sum())
        return left - right

    def external_input(self, n, heading, goal, gain=1.0):
        """构造注入整网的外部输入向量，只驱动 PFL3。"""
        ext = np.zeros(n, dtype=np.float32)
        ext[self.pfl3] = gain * self.drive(heading, goal)
        return ext


if __name__ == "__main__":
    c = Connectome()
    cx = CXSteering(c)
    print(f"PFL3 {len(cx.pfl3)} 个，其中 {int(cx.has_dn.sum())} 个有 DNa02 投射")
    print("\n转向信号 motor(朝向, 目标)，应当正比于 sin(目标 − 朝向)")
    print(f"{'朝向':>6}" + "".join(f"{d:>9}°" for d in range(-180, 180, 45)))
    cors = []
    for h in range(0, 360, 45):
        row = [cx.motor(np.deg2rad(h), np.deg2rad(h + d)) for d in range(-180, 180, 45)]
        cors.append(np.corrcoef(row, np.sin(np.deg2rad(np.arange(-180, 180, 45))))[0, 1])
        print(f"{h:5d}°" + "".join(f"{v:+10.3f}" for v in row))
    print(f"\n与 sin(目标−朝向) 的相关：{np.mean(cors):+.3f}（各朝向最小 {np.min(cors):+.3f}）")
