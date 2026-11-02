"""Optional Grok-derived LIF backend; original input semantics retained by fusion controller."""
import numpy as np
from connectome_net import Connectome

class LIFNetwork:
    """漏积分发放网络。膜参数取自 FlyWire 全脑 LIF 模型（Shiu 等，Nature 2024）。

    静息 −52 mV，阈值 −45 mV，复位到静息，膜时间常数 20 ms，不应期 2.2 ms，
    突触电流 5 ms，适应 120 ms、每脉冲 1.2 mV。递归权重是列归一化后的
    `W_rel * gain`（毫伏/脉冲），不是原始突触计数。原始计数会让本子图饱和，
    全脑输入归一化又驱动不了只保留少量输入的下行神经元。

    控制器仍按 5 ms 调用一次 `step`，与发放率网络的 `n` 对齐；膜本身每 1 ms 积分。
    `r` 是 50 ms 低通后的发放率，再乘 `r_max * 不应期`，使不应期限幅对应发放率模型的
    `r_max`。默认无背景噪声，同一输入得到同一脉冲。

    感觉电流不能线性沿用发放率模型的外部驱动。这组适应参数下，恒定电流要么
    不发放，要么一过基强度就到约 3 Hz，没有更低的稳态。朝向驱动峰值约 60，
    视觉驱动峰值约 0.6，线性缩放到同一基强度时视觉永远过不了阈。因此正的外部
    驱动经 `floor + amp * tanh(ext / c)` 压到基强度的数倍内：视觉峰值刚过阈，
    朝向峰值留在仍随电流升高的一段。这是编码尺度，不改突触。
    """

    V_REST = -52.0
    V_TH = -45.0
    TAU_M = 20e-3
    T_REFRAC = 2.2e-3
    TAU_SYN = 5e-3
    TAU_ADAPT = 120e-3
    TAU_RATE = 50e-3
    DA = 1.2
    DT_INTERNAL = 1e-3
    VOLTAGE_OBSERVER_TAU = .2  # Research-only passive observation timescale.
    EXT_FLOOR = 1.15
    EXT_AMP = 3.0
    EXT_C = 8.0

    def __init__(self, conn: Connectome, dt=5e-3, gain=20.0, norm_k=2.0, r_max=80.0,
                 hz_ref=20.0, bg_noise=0.0, seed=0, recurrence_mode="full"):
        if recurrence_mode not in ("full", "none"): raise ValueError("Unknown recurrence_mode")
        self.recurrence_mode = recurrence_mode
        self.c = conn
        self.n = conn.n
        self.dt = float(dt)
        sub = self.dt / self.DT_INTERNAL
        if abs(sub - round(sub)) > 1e-6 or sub < 1:
            raise ValueError("LIF outer dt must be a positive multiple of 1 ms")
        self.substeps = int(round(sub))
        self.gain = float(gain)
        self.norm_k = float(norm_k)
        self.r_max = float(r_max)
        self.hz_ref = float(hz_ref)
        self.bg_noise = float(bg_noise)
        self.rng = np.random.default_rng(seed)
        dt_i = self.DT_INTERNAL
        self.beta = float(np.exp(-dt_i / self.TAU_M))
        self.alpha = float(np.exp(-dt_i / self.TAU_SYN))
        self.gamma = float(np.exp(-dt_i / self.TAU_ADAPT))
        self.refrac_steps = int(round(self.T_REFRAC / dt_i))
        self.rheo = (self.V_TH - self.V_REST) * (1.0 - self.beta)
        # 不应期决定的上限约 455 Hz，对齐到发放率模型的 r_max。
        self.r_scale = self.r_max * self.T_REFRAC
        self.W = (conn.W_rel * self.gain).astype(np.float64)
        if recurrence_mode == "none": self.W.fill(0.0)
        self.bg = (self.bg_noise * (1.0 - conn.in_frac)).astype(np.float64)
        utypes, inv = np.unique(conn.types, return_inverse=True)
        self.group = inv.astype(np.int32)
        self.n_groups = len(utypes)
        self._group_count = np.bincount(self.group).astype(np.float64)
        self.reset()

    def reset(self):
        self.v = np.full(self.n, self.V_REST, dtype=np.float64)
        self.v_observer = self.v.copy()  # Passive monitor; never feeds dynamics.
        self.s = np.zeros(self.n, dtype=np.float64)
        self.refrac = np.zeros(self.n, dtype=np.int32)
        self.I = np.zeros(self.n, dtype=np.float64)
        self.I_readout = np.zeros(self.n, dtype=np.float64)  # Passive 50ms synaptic-current observer; never feeds dynamics.
        self.a = np.zeros(self.n, dtype=np.float64)
        self.rho = np.zeros(self.n, dtype=np.float64)   # Hz
        self.r = np.zeros(self.n, dtype=np.float32)
        self.rate = self.r

    def _ext_current(self, ext):
        if ext is None:
            return None
        x = np.maximum(np.asarray(ext, dtype=np.float64), 0.0)
        scaled = self.rheo * (self.EXT_FLOOR + self.EXT_AMP * np.tanh(x / self.EXT_C))
        return np.where(x > 0.0, scaled, 0.0)

    def recurrent_input(self):
        return self.s @ self.W

    def step(self, ext=None, n=1):
        """推进 n 个外部步。ext 在这 n 步内保持不变，单位与 CircuitIO 的驱动一致。"""
        ie = self._ext_current(ext)
        for _ in range(int(n)):
            for _ in range(self.substeps):
                self._tick(ie)
        return self.r

    def _tick(self, ie):
        rec = self.recurrent_input()
        if self.norm_k:
            # 与发放率网络相同：只压制递归电流，代表子图里没有的同型局部抑制。
            mean = np.bincount(self.group, weights=self.rho, minlength=self.n_groups) \
                / self._group_count
            rec = rec / (1.0 + self.norm_k * (mean[self.group] / self.hz_ref))
        self.I = self.alpha * self.I + (1.0 - self.alpha) * rec
        self.I_readout += (self.DT_INTERNAL / self.TAU_RATE) * (self.I - self.I_readout)
        drive = self.I if ie is None else self.I + ie
        if self.bg_noise:
            drive = drive + self.rng.normal(0.0, 1.0, self.n) * self.bg
        free = self.refrac <= 0
        v = self.V_REST + self.beta * (self.v - self.V_REST) + drive - self.a
        self.v = np.where(free, v, self.V_REST)
        self.s = (self.v > self.V_TH).astype(np.float64)
        self.v = np.where(self.s > 0.0, self.V_REST, self.v)
        self.v_observer += (self.DT_INTERNAL / self.VOLTAGE_OBSERVER_TAU) * (self.v - self.v_observer)
        self.refrac = np.where(self.s > 0.0, self.refrac_steps, self.refrac - 1)
        self.a = self.gamma * self.a + self.DA * self.s
        decay = self.DT_INTERNAL / self.TAU_RATE
        self.rho += decay * (self.s / self.DT_INTERNAL - self.rho)
        self.r[:] = self.rho * self.r_scale
        self.rate = self.r
        if getattr(self, "online_learning", None) is not None:
            self.online_learning.spikes(self.s, self.DT_INTERNAL)

    def pop_rate(self, idx):
        return float(self.r[idx].mean()) if len(idx) else 0.0
