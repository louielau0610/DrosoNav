"""把两路相机图像转成事件流，再转成按方位分布的视觉驱动，替代原来的激光雷达输入。

为什么这样做：果蝇的避障依据是视野中物体张角变大的速率（膨胀），不是距离。
事件相机每个像素在亮度变化超过阈值时独立输出一个事件，输出天然就是「变化率」，
与 LC4 / LPLC2 的工作方式同构。本模块用帧差分模拟事件相机（v2e 的简化版），
仿真阶段不需要真硬件。

为什么用两个相机：连接组本身是左右分离的（子图里 LC4 左 71 右 55、LPLC2 左 94 右 91），
每侧复眼投到同侧视叶与同侧 LC 群体，左右 DNa02 的活动差正建立在两路独立输入之上。
两个相机各偏航 ±55°、水平视场约 100°，合起来覆盖约 210°，正前方留约 10° 重叠，
这是果蝇式的近全景排布，不是用于立体测距的平行双目。

事件生成（标准 DVS 模型）：
    L = log(亮度 + eps)
    L − L_ref >  θ  → ON 事件，L_ref += θ
    L − L_ref < −θ  → OFF 事件，L_ref −= θ
"""
from __future__ import annotations

import numpy as np


class DVSEye:
    """单只眼：图像进，按方位的事件密度出。"""

    def __init__(self, yaw_deg, fov_deg=100.3, threshold=0.15, n_bins=24,
                 horizon_band=(0.25, 0.85)):
        self.yaw = np.deg2rad(yaw_deg)
        self.fov = np.deg2rad(fov_deg)
        self.th = threshold
        self.n_bins = n_bins
        self.band = horizon_band
        self.ref = None
        self.last_frame = None      # 最近一帧的地平线横带（灰度），供可视化
        self.last_on = None         # 最近一帧的 ON 事件掩码
        self.last_off = None        # 最近一帧的 OFF 事件掩码

    def update(self, img, omega=0.0, dt=0.05):
        """img: HxWx3 uint8。omega: 自身角速度 rad/s，用于抵消转动引起的全局光流。

        果蝇会用传出副本（运动指令的内部拷贝）压制自身运动造成的视觉流，
        否则一转身整个视野都在动，膨胀信号会被淹没。这里的做法是：
        在做帧差之前，把参考图按预期的转动量整体平移回去，
        于是事件只反映「超出自身运动预期」的那部分变化，主要就是逼近的物体。
        """
        g = img[:, :, :3].astype(np.float32).mean(axis=2)
        h0, h1 = int(self.band[0] * g.shape[0]), int(self.band[1] * g.shape[0])
        g = g[h0:h1]                      # 只取地平线附近的横带，去掉地面与天空
        L = np.log(g + 8.0)               # 对数亮度，模拟 DVS 的对数响应
        self.last_frame = g
        if self.ref is None or self.ref.shape != L.shape:
            self.ref = L.copy()
            self.last_on = np.zeros_like(g, dtype=bool)
            self.last_off = np.zeros_like(g, dtype=bool)
            return self._azimuths(), np.zeros(self.n_bins, dtype=np.float32)

        # 传出副本补偿：按角速度把参考图平移。用亚像素平移（相邻两次整数平移的线性插值），
        # 否则残余误差会在快速转动时产生大量假事件。
        if abs(omega) > 1e-4:
            px_per_rad = L.shape[1] / self.fov
            shift = omega * dt * px_per_rad
            i0 = int(np.floor(shift))
            frac = float(shift - i0)
            r0 = np.roll(self.ref, i0, axis=1)
            r1 = np.roll(self.ref, i0 + 1, axis=1)
            self.ref = (1 - frac) * r0 + frac * r1
            edge = abs(i0) + 1
            if shift > 0:
                self.ref[:, :edge] = L[:, :edge]
            else:
                self.ref[:, -edge:] = L[:, -edge:]

        d = L - self.ref
        on = d > self.th
        off = d < -self.th
        self.last_on, self.last_off = on, off
        # 参考电平按事件个数阶梯式更新，与真实 DVS 的复位方式一致
        self.ref = self.ref + self.th * (on.astype(np.float32) - off.astype(np.float32))

        ev = (on | off).astype(np.float32)          # 每个像素是否产生事件
        col = ev.mean(axis=0)                       # 按列统计事件密度
        # 相机像素列 → 该相机视野内的方位角（图像左侧对应视野左侧，即 +az）
        n = len(col)
        edges = np.linspace(0, n, self.n_bins + 1).astype(int)
        binned = np.array([col[edges[i]:edges[i + 1]].mean() if edges[i + 1] > edges[i] else 0.0
                           for i in range(self.n_bins)], dtype=np.float32)
        # 侧抑制式归一化：减去本帧的中位数，只保留比背景更强的那部分。
        # 这对应视小叶里的对比归一化，作用是让均匀的全局光流不产生驱动，
        # 只有局部显著变化（正在逼近的物体）才被送往 LC4 / LPLC2。
        # 侧抑制式归一化：减去本帧的高分位数，只保留显著高于背景的那部分。
        # 这对应视小叶的对比归一化，使均匀的全局光流不产生驱动。
        binned = np.clip(binned - np.percentile(binned, 75), 0.0, None)
        return self._azimuths(), binned

    def event_image(self, scale=3):
        """把最近一帧渲染成可视化图：底图是压暗的灰度地平线带，ON 事件红、OFF 事件蓝。

        这是给人看的，不参与计算。神经模型只用到按方位统计的事件密度。
        """
        if self.last_frame is None:
            return np.zeros((8, 8, 3), dtype=np.uint8)
        g = np.clip(self.last_frame, 0, 255).astype(np.uint8)
        img = np.repeat(g[:, :, None] // 3, 3, axis=2)          # 底图压暗到三分之一
        if self.last_on is not None and self.last_on.shape == g.shape:
            img[self.last_on] = (235, 70, 60)                   # ON：变亮 → 红
            img[self.last_off] = (60, 130, 245)                 # OFF：变暗 → 蓝
        if scale > 1:
            img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
        return img

    def _azimuths(self):
        """本眼各方位格在机器人坐标系下的角度（左为正，与 ROS 一致）。"""
        local = np.linspace(self.fov / 2, -self.fov / 2, self.n_bins)   # 图像左→右 = 角度大→小
        return local + self.yaw


class DVSPair:
    """一对眼睛：两路图像进，合并成一条按方位排序的视觉驱动。"""

    def __init__(self, yaw_deg=55.0, fov_deg=100.3, threshold=0.15, n_bins=24,
                 scale=0.06, omega_suppress=1.2, tau_smooth=0.15):
        self.left = DVSEye(+yaw_deg, fov_deg, threshold, n_bins)
        self.right = DVSEye(-yaw_deg, fov_deg, threshold, n_bins)
        self.scale = scale              # 事件密度 → 驱动强度的换算，唯一的标定量
        self.omega_suppress = omega_suppress   # 扫视抑制的特征角速度
        self.tau_smooth = tau_smooth
        self.prev = None

    def update(self, img_left, img_right, omega=0.0, dt=0.05):
        az_l, ev_l = self.left.update(img_left, omega, dt)
        az_r, ev_r = self.right.update(img_right, omega, dt)
        az = np.concatenate([az_r, az_l])           # 从右到左排好序
        ev = np.concatenate([ev_r, ev_l])
        order = np.argsort(az)
        az, ev = az[order], ev[order]
        drive = np.clip(ev / self.scale, 0.0, 1.0)

        # 扫视抑制：果蝇在快速转身（扫视）期间会压制视觉反应，
        # 否则自身转动引起的全局运动会被误读成外界物体在动。
        drive = drive * float(np.exp(-abs(omega) / self.omega_suppress))

        # 时间平滑，抑制单帧噪声
        a = dt / (self.tau_smooth + dt)
        self.prev = drive if self.prev is None or self.prev.shape != drive.shape \
            else (1 - a) * self.prev + a * drive
        return az, self.prev.copy()

    @staticmethod
    def frontal(az, drive, half_width_deg=40.0):
        """正前方扇区的视觉强度，用于减速与避障权重。"""
        sel = np.abs(az) < np.deg2rad(half_width_deg)
        return float(drive[sel].max(initial=0.0))
