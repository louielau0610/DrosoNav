"""把机器人的传感器量映射到真实神经元上，再把神经活动读成运动指令。

映射依据全部来自连接组自带的解剖信息，不是任意指派：

  朝向 → EPG：EPG 的 instance 名里带原扇体桥的柱编号（如 EPG(PB08)_L3），
        柱编号就是该神经元在罗盘环上的角位置。机器人朝向按余弦调谐注入。
  目标方向 → PFL3：PFL3 的 instance 名里带扇形体柱编号（如 _C6）。真实果蝇中
        目标方向由 FC2 等神经元写入扇形体柱，这里直接注入到对应柱。
  障碍方位 → LC4 / LPLC2：这两类视觉投射神经元在视小叶中的树突位置是视网膜
        拓扑的，用突触质心在水平方向上的排序近似其感受野方位角。
  转向输出 ← DNa02：左右 DNa02 的发放率差，果蝇中该下行神经元驱动同侧转向。
  逃逸输出 ← DNp01：巨纤维，被膨胀刺激驱动，用作紧急停车与急转。
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from connectome_net import Connectome

CENTROIDS = pathlib.Path(__file__).parent.parent / "connectome" / "malecns_centroids.json"


class CircuitIO:
    def __init__(self, conn: Connectome, visual_types=("LC4", "LPLC2"), n_bins=16,
                 fov_deg=270.0):
        self.c = conn
        self.n_bins = n_bins
        self.fov = np.deg2rad(fov_deg)

        g = conn.pb_glomerulus()
        fb = conn.fb_column()

        self.epg = conn.of_type("EPG")
        # 柱编号 1..8 环绕 360°，左右半球相位相差半个柱
        self.epg_phase = np.array([
            2 * np.pi * ((g[i][1] - 1) / 8.0) + (np.pi / 8 if g[i][0] == "R" else 0.0)
            for i in self.epg])

        self.pfl3 = conn.of_type("PFL3")
        self.fb_col = np.array([fb.get(i, 0) for i in self.pfl3])
        # 每个 PFL3 的偏好朝向不靠假设，直接由它收到的 EPG 突触算出：
        # 以突触数为权重，对上游 EPG 的罗盘相位做圆均值。目标方向按同一坐标注入，
        # 于是「朝向包」与「目标」是否重合就由真实的 EPG→PFL3 权重判定，
        # 左右转向差则来自 PFL3→DNa02 的对侧投射（DNa02 左侧 84% 的输入来自
        # 原扇体桥右半球的 PFL3，右侧反之）。
        w = conn.syn[np.ix_(self.epg, self.pfl3)]
        vec = (w * np.exp(1j * self.epg_phase)[:, None]).sum(0)
        tot = w.sum(0)
        self.pfl3_phase = np.angle(np.where(tot > 0, vec / np.maximum(tot, 1e-9), 0))
        self.pfl3_sharp = np.abs(np.where(tot > 0, vec / np.maximum(tot, 1e-9), 0))

        self.dna02_L = conn.of_type_side("DNa02", "L")
        self.dna02_R = conn.of_type_side("DNa02", "R")
        self.dna01_L = conn.of_type_side("DNa01", "L")
        self.dna01_R = conn.of_type_side("DNa01", "R")
        self.dnp01 = conn.of_type("DNp01")

        self.visual = self._visual_map(visual_types)

    # ---- 视觉方位映射 ----
    def _visual_map(self, types):
        """按突触质心给每个视觉投射神经元定一个方位角，再分到方位格里。

        果蝇左右复眼各覆盖约 180°，两眼合起来接近全景。这里把每侧的神经元按质心
        的水平坐标排序，映射到该侧视野的方位区间。
        """
        cents = json.loads(CENTROIDS.read_text()) if CENTROIDS.exists() else {}
        out = {}
        for t in types:
            rows = cents.get(t, [])
            if not rows:
                continue
            by_side = {}
            for side in ("L", "R"):
                sub = [r for r in rows if r["somaSide"] == side]
                if not sub:
                    continue
                # 用质心的主轴（x 与 z 的主成分）作为方位方向
                xz = np.array([[r["x"], r["z"]] for r in sub])
                xz = xz - xz.mean(0)
                u, s, vt = np.linalg.svd(xz, full_matrices=False)
                proj = xz @ vt[0]
                order = np.argsort(proj)
                # 左眼看左半视野，右眼看右半视野
                # ROS/DVS 方位角以左为正；同侧视觉投射必须保持这个约定。
                sign = 1.0 if side == "L" else -1.0
                az = sign * np.linspace(0.05, 1.0, len(sub))[np.argsort(order)] * (self.fov / 2)
                for r, a in zip(sub, az):
                    idx = self.c.index.get(r["bodyId"])
                    if idx is not None:
                        by_side.setdefault(side, []).append((idx, float(a)))
            flat = [p for v in by_side.values() for p in v]
            out[t] = (np.array([p[0] for p in flat], dtype=int),
                      np.array([p[1] for p in flat], dtype=float))
        return out

    # ---- 输入 ----
    def external_input(self, heading, goal, obstacle_az=None, obstacle_gain=1.0,
                       heading_drive=6.0, goal_drive=6.0, visual_drive=30.0):
        """构造外部输入向量（单位与网络内部驱动一致）。

        obstacle_az：函数或数组，给出每个方位角上的接近度（0 无障碍，1 最近）。
        """
        ext = np.zeros(self.c.n, dtype=np.float32)
        ext[self.epg] = heading_drive * np.clip(np.cos(self.epg_phase - heading), 0, None)
        ext[self.pfl3] = goal_drive * np.clip(np.cos(self.pfl3_phase - goal), 0, None)
        if obstacle_az is not None:
            for t, (idx, az) in self.visual.items():
                prox = np.interp(az, obstacle_az[0], obstacle_az[1], left=0.0, right=0.0)
                sectors = getattr(self, 'visual_missing_sectors', [])
                if sectors:
                    from fusion.degradation import interpolate_observed
                    prox = interpolate_observed(az, obstacle_az[0], obstacle_az[1], sectors)
                    # Missing external current is zero; recurrent state still evolves.
                    prox = np.nan_to_num(prox, nan=0.0)
                ext[idx] += visual_drive * obstacle_gain * prox
        return ext

    # ---- 输出 ----
    def readout(self, net):
        r = net.r if hasattr(net, "r") else net.rate
        return {
            "dna02_L": float(r[self.dna02_L].mean()),
            "dna02_R": float(r[self.dna02_R].mean()),
            "dna01_L": float(r[self.dna01_L].mean()),
            "dna01_R": float(r[self.dna01_R].mean()),
            "dnp01": float(r[self.dnp01].mean()),
            "turn": float(r[self.dna02_R].mean() - r[self.dna02_L].mean()),
        }
