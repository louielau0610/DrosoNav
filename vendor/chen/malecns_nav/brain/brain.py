"""The closed loop: sensors -> encoders -> connectome LIF -> decoder -> twist."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

import numpy as np

from .connectome import Connectome
from .decoders import DecoderParams, MotorDecoder
from .encoders import RingEncoder, ScanFeatures, VisualEncoder, wrap_deg
from .lif import LIFNetwork, LIFParams


@dataclass
class BrainConfig:
    cache_dir: str
    control_dt_s: float = 0.05            # one control tick = 50 ms of neural time
    lif: LIFParams = field(default_factory=LIFParams)
    decoder: DecoderParams = field(default_factory=DecoderParams)
    # scan -> nearness/expansion
    d_near_m: float = 0.30
    d_far_m: float = 1.5
    expansion_gain_s: float = 0.8
    near_exponent: float = 1.0
    vis_baseline: float = 0.0             # fraction of vis drive present with an empty field
    rf_sigma_deg: float = 14.0
    # external drive strengths (mV/ms). 0.35 mV/ms ~ threshold in 20 ms from rest.
    vis_loom_drive: float = 1.2
    vis_gain_near: float = 0.65           # static nearness weight in the looming drive
    vis_gain_exp: float = 1.3             # expansion (approach) weight in the looming drive
    vis_near_drive: float = 1.6
    vis_near_fov_deg: float = 35.0        # LC16 only sees the frontal sector
    vis_near_range_m: float = 0.45        # ...and only very close objects
    heading_drive: float = 0.9
    goal_drive: float = 0.9
    ring_kappa: float = 2.0
    gf_target_hz: float = 50.0            # calibration target: GF rate for a frontal wall at 0.5 m
    # calibrated
    fc2_phase_offset_deg: float = 0.0
    seed: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def apply(self, params: dict) -> "BrainConfig":
        """Apply overrides given as {"field": v, "lif.field": v, "decoder.field": v}; unknown keys raise."""
        for k, v in params.items():
            if k.startswith("_"):
                continue
            target, name = (self, k) if "." not in k else ({"lif": self.lif, "decoder": self.decoder}[k.split(".")[0]], k.split(".")[1])
            if not hasattr(target, name):
                raise KeyError(f"unknown parameter {k!r}")
            setattr(target, name, type(getattr(target, name))(v) if not isinstance(getattr(target, name), list) else v)
        return self

    @classmethod
    def from_json(cls, cache_dir: str, path: str | None = None, **kw) -> "BrainConfig":
        cfg = cls(cache_dir, **kw)
        if path:
            cfg.apply(json.load(open(path)))
        return cfg


@dataclass
class Command:
    v: float
    w: float
    debug: dict


class Brain:
    def __init__(self, cfg: BrainConfig, connectome: Connectome | None = None):
        self.cfg = cfg
        self.cx = connectome or Connectome.load(cfg.cache_dir)
        self.W = self.cx.weight_matrix(cfg.lif.w_unit_mv, cfg.lif.w_max_mv, cfg.lif.in_norm_synapses, cfg.lif.inh_scale)
        self.net = LIFNetwork(self.W, cfg.lif, seed=cfg.seed)
        self.decoder = MotorDecoder(cfg.decoder)
        self.scan_feat = ScanFeatures(cfg.d_near_m, cfg.d_far_m, cfg.expansion_gain_s, cfg.near_exponent)
        self.steps_per_tick = max(1, int(round(cfg.control_dt_s * 1000.0 / cfg.lif.dt_ms)))

        n = self.cx.neurons
        self.i_loom = self.cx.idx("vis_loom")
        self.i_near = self.cx.idx("vis_near")
        self.i_epg = self.cx.idx("cx_heading")
        self.i_fc2 = self.cx.idx("cx_goal")
        self.pop_idx = {
            "dn_steer_L": self.cx.idx("dn_steer", "L"),
            "dn_steer_R": self.cx.idx("dn_steer", "R"),
            "dn_escape_turn_L": self.cx.idx("dn_escape_turn", "L"),
            "dn_escape_turn_R": self.cx.idx("dn_escape_turn", "R"),
            "dn_stop": self.cx.idx("dn_stop"),
            "dn_back": self.cx.idx("dn_back"),
            "dn_forward": self.cx.idx("dn_forward"),
            "dn_forward_L": self.cx.idx("dn_forward", "L"),
            "dn_forward_R": self.cx.idx("dn_forward", "R"),
        }
        self.rf_loom = n["rf_az"].to_numpy()[self.i_loom]
        self.rf_near = n["rf_az"].to_numpy()[self.i_near]
        self.epg_enc = RingEncoder(n["ring_theta"].to_numpy()[self.i_epg], cfg.ring_kappa, cfg.heading_drive)
        self.fc2_enc = RingEncoder(n["ring_theta"].to_numpy()[self.i_fc2], cfg.ring_kappa, cfg.goal_drive)
        self._vis_cache: dict = {}
        self.i_ext = np.zeros(self.cx.N)
        self.last_cmd = Command(0.0, 0.0, {})
        self._prev_heading = None

    # ------------------------------------------------------------------ helpers
    def _visual_encoders(self, ray_az_deg: np.ndarray):
        key = (len(ray_az_deg), round(float(ray_az_deg[0]), 3), round(float(ray_az_deg[-1]), 3))
        if key not in self._vis_cache:
            cfg = self.cfg
            loom = VisualEncoder(self.rf_loom, ray_az_deg, cfg.rf_sigma_deg,
                                 gain_near=cfg.vis_gain_near, gain_exp=cfg.vis_gain_exp)
            near = VisualEncoder(self.rf_near, ray_az_deg, cfg.rf_sigma_deg,
                                 gain_near=1.0, gain_exp=0.3, fov_deg=cfg.vis_near_fov_deg)
            self._vis_cache[key] = (loom, near)
        return self._vis_cache[key]

    def population_rates(self) -> dict:
        r = self.net.rate_hz
        return {k: r[v] for k, v in self.pop_idx.items()}

    def reset(self):
        self.net.reset()
        self.scan_feat.reset()
        self.decoder.reset()
        self._prev_heading = None

    # ------------------------------------------------------------------ drive
    def build_drive(self, ranges, ray_az_deg, heading_rad, goal_bearing_rad, dt_s) -> np.ndarray:
        cfg = self.cfg
        i_ext = np.zeros(self.cx.N)
        if ranges is not None and len(ranges):
            ranges = np.asarray(ranges, dtype=float)
            dyaw = 0.0
            if heading_rad is not None and self._prev_heading is not None:
                dyaw = (float(heading_rad) - self._prev_heading + np.pi) % (2 * np.pi) - np.pi
            self._prev_heading = None if heading_rad is None else float(heading_rad)
            near, exp = self.scan_feat(ranges, dt_s, dyaw)
            loom_enc, near_enc = self._visual_encoders(np.asarray(ray_az_deg, dtype=float))
            i_ext[self.i_loom] = cfg.vis_loom_drive * (cfg.vis_baseline + (1 - cfg.vis_baseline) * loom_enc(near, exp))
            # LC16: only objects closer than vis_near_range_m in the frontal sector
            near_close = np.clip((cfg.vis_near_range_m - ranges) / cfg.vis_near_range_m, 0.0, 1.0)
            i_ext[self.i_near] = cfg.vis_near_drive * near_enc(near_close, exp * 0.0)
        if heading_rad is not None and len(self.i_epg):
            i_ext[self.i_epg] = self.epg_enc(float(heading_rad))
        if goal_bearing_rad is not None and len(self.i_fc2):
            i_ext[self.i_fc2] = self.fc2_enc(float(goal_bearing_rad) + np.deg2rad(cfg.fc2_phase_offset_deg))
        return i_ext

    # ------------------------------------------------------------------ main step
    def step(self, ranges, ray_az_deg, heading_rad=None, goal_bearing_rad=None,
             dt_s: float | None = None) -> Command:
        """One control tick.

        ranges            LiDAR ranges (m), inf/nan for no return
        ray_az_deg        azimuth of each ray in the robot frame (deg, +ve = left)
        heading_rad       robot yaw in the world frame (odom)
        goal_bearing_rad  allocentric bearing from robot to goal (world frame), or None
        """
        dt_s = self.cfg.control_dt_s if dt_s is None else dt_s
        self.i_ext = self.build_drive(ranges, ray_az_deg, heading_rad, goal_bearing_rad, dt_s)
        for _ in range(self.steps_per_tick):
            self.net.step(self.i_ext)
        v, w, dbg = self.decoder(self.population_rates(), dt_s)
        dbg["heading_decoded"] = self.epg_enc.decode(self.net.rate_hz[self.i_epg]) if len(self.i_epg) else float("nan")
        self.last_cmd = Command(v, w, dbg)
        return self.last_cmd

    # ------------------------------------------------------------------ calibration
    def _measure(self, i_ext, warm_ms=150, meas_ms=300) -> dict:
        self.net.reset()
        self.net.run(int(warm_ms / self.cfg.lif.dt_ms), i_ext)
        counts = self.net.run(int(meas_ms / self.cfg.lif.dt_ms), i_ext)
        hz = counts / (meas_ms / 1000.0)
        return {k: (hz[v].mean() if len(v) else 0.0) for k, v in self.pop_idx.items()}

    def calibrate(self, n_angles: int = 24, verbose: bool = True) -> dict:
        """Fit the two readout signs and the FC2 phase on the loaded connectome.

        1. Steering: drive EPG at heading 0 and FC2 at goal angle D for D in
           [-180,180). The DNa02/DNa03 asymmetry a(D) is fitted to
           c + A sin(D + phi). We then inject FC2 at (goal - phi) so that
           a ~ A sin(goal - heading), and choose steer_sign so that a goal to the
           left yields a left turn.
        2. Escape: a close object at -60 deg (right). If the right escape DNs
           respond more than the left, escape_sign = +1 (turn away = left).
        """
        rep = {}
        p = self.cfg.decoder
        # --- 1. steering sinusoid
        if len(self.i_epg) and len(self.i_fc2) and len(self.pop_idx["dn_steer_L"]) and len(self.pop_idx["dn_steer_R"]):
            self.cfg.fc2_phase_offset_deg = 0.0
            D = np.linspace(-180, 180, n_angles, endpoint=False)
            a = []
            for d in D:
                i_ext = self.build_drive(None, None, 0.0, np.deg2rad(d), self.cfg.control_dt_s)
                m = self._measure(i_ext)
                a.append((m["dn_steer_R"] - m["dn_steer_L"]) / p.r_ref_hz)
            a = np.array(a)
            X = np.stack([np.ones_like(D), np.sin(np.deg2rad(D)), np.cos(np.deg2rad(D))], 1)
            coef, *_ = np.linalg.lstsq(X, a, rcond=None)
            c0, s, c = coef
            A = float(np.hypot(s, c))
            phi = float(np.degrees(np.arctan2(c, s)))        # a = c0 + A sin(D + phi)
            if abs(phi) > 90.0:          # keep the FC2 phase shift small; absorb 180 deg in the sign
                phi -= 180.0 * np.sign(phi)
                A = -A
            resid = a - X @ coef
            r2 = (1.0 - resid.var() / a.var()) if a.var() > 1e-6 else 0.0   # flat curve: no sinusoid
            self.cfg.fc2_phase_offset_deg = -phi
            # after the offset: steer_raw(D) = A sin(D). Goal to the left (D>0) must
            # turn left => decoder 'steer' (+ve = right) must be negative => sign = -sgn(A)
            p.steer_sign = -float(np.sign(A)) if abs(A) > 1e-6 else 1.0
            p.steer_gain_norm = float(min(1.0 / max(abs(A), 1e-3), 10.0))   # cap: no sinusoid -> no steering, not noise amplification
            p.steer_offset = float(c0)
            rep["steer"] = dict(A=A, phi_deg=phi, offset=c0, r2=float(r2),
                                fc2_phase_offset_deg=self.cfg.fc2_phase_offset_deg,
                                steer_sign=p.steer_sign, steer_gain_norm=p.steer_gain_norm,
                                steer_offset=p.steer_offset, curve=dict(D=D.tolist(), a=a.tolist()))
        # --- 2. operating points of the visual pathway (all measured on this graph)
        if len(self.i_loom):
            rep["operating_points"] = self._calibrate_operating_points()
        # --- 3. escape lateralisation
        if len(self.i_loom):
            ray_az = np.arange(-180, 180, 1.0)
            ranges = np.full(ray_az.shape, np.inf)
            ranges[(ray_az > -75) & (ray_az < -45)] = 0.3    # object on the right
            self.scan_feat.reset()
            self.scan_feat(ranges, self.cfg.control_dt_s)      # static object (no expansion transient)
            i_ext = self.build_drive(ranges, ray_az, None, None, self.cfg.control_dt_s)
            m = self._measure(i_ext)
            dR, dL = m["dn_escape_turn_R"], m["dn_escape_turn_L"]
            p.escape_sign = 1.0 if dR >= dL else -1.0
            rep["escape"] = dict(right_obj_escR_hz=float(dR), right_obj_escL_hz=float(dL),
                                 stop_hz=float(m["dn_stop"]), escape_sign=p.escape_sign)
            self.scan_feat.reset()
        self.net.reset()
        if verbose:
            print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "curve"}
                              for k, v in rep.items()}, indent=2))
        return rep

    # ------------------------------------------------------------------ operating points
    @staticmethod
    def _scene(kind: str, ray_az: np.ndarray) -> np.ndarray:
        """Canonical LiDAR scenes used for calibration (ranges in m)."""
        r = np.full(ray_az.shape, np.inf)
        if kind.startswith("room"):            # square room, robot at centre, half-size d
            d = float(kind[4:])
            a = np.deg2rad(ray_az)
            return d / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
        where, d = kind.split("@")
        d = float(d)
        c = {"front": 0.0, "left": 60.0, "right": -60.0}[where]
        m = np.abs(ray_az - c) < (40 if where == "front" else 20)
        r[m] = d / np.cos(np.deg2rad(ray_az[m] - c))
        return r

    def _measure_scene(self, kind: str, heading=None, goal=None, ticks: int = 14, approach: bool = False) -> dict:
        """Steady-state population rates in a scene (optionally with CX input).

        ``approach``: the scene is seen while moving towards it at 0.15 m/s
        (adds the expansion component the looming neurons respond to)."""
        ray_az = np.arange(-180.0, 180.0, 1.0)
        r = self._scene(kind, ray_az)
        self.reset()
        prev = r + (0.15 * self.cfg.control_dt_s if approach else 0.0)
        self.scan_feat(prev, self.cfg.control_dt_s)   # prime: static input (or one step further away)
        i_ext = self.build_drive(r, ray_az, heading, goal, self.cfg.control_dt_s)
        counts = self.net.run(int(ticks * self.cfg.control_dt_s * 1000 / self.cfg.lif.dt_ms), i_ext)
        # use the second half only
        self.net.reset()
        self.net.run(int(ticks * self.cfg.control_dt_s * 500 / self.cfg.lif.dt_ms), i_ext)
        counts = self.net.run(int(ticks * self.cfg.control_dt_s * 500 / self.cfg.lif.dt_ms), i_ext)
        hz = counts / (ticks * self.cfg.control_dt_s * 0.5)
        out = {k: (float(hz[v].mean()) if len(v) else 0.0) for k, v in self.pop_idx.items()}
        self.reset()
        return out

    def _calibrate_operating_points(self) -> dict:
        """Set the visual gain and the decoder reference rates from measured responses.

        a. vis_loom_drive: bisection so that the Giant Fiber fires at
           ``gf_target_hz`` for a frontal wall at 0.5 m.
        b. stop_ref_hz: GF rate with walls 1 m away on all sides (cluttered-room
           ambient) -> no braking for ambient clutter.
        c. back_ref_hz: MDN rate for a frontal wall at 0.5 m -> backing only closer.
        d. visual bias of the steering DNs: DNa02/03 also receive visual input;
           regress their (R-L) asymmetry on the escape DNs over obstacle scenes and
           subtract that component when reading goal steering.
        """
        cfg, p = self.cfg, self.cfg.decoder
        rep = {}
        # a. visual gain
        lo, hi = 0.1, 8.0
        for _ in range(12):
            cfg.vis_loom_drive = 0.5 * (lo + hi)
            gf = self._measure_scene("front@0.5")["dn_stop"]
            if gf > cfg.gf_target_hz:
                hi = cfg.vis_loom_drive
            else:
                lo = cfg.vis_loom_drive
        cfg.vis_loom_drive = 0.5 * (lo + hi)
        cfg.vis_near_drive = cfg.vis_loom_drive
        rep["vis_loom_drive"] = cfg.vis_loom_drive
        rep["gf_front0.5_hz"] = self._measure_scene("front@0.5")["dn_stop"]
        # b, c. reference rates (with the CX driven, goal straight ahead, as in operation)
        amb = self._measure_scene("room1.0", 0.0, 0.0, ticks=28)
        near = self._measure_scene("front@0.5", 0.0, 0.0, ticks=28)
        p.stop_ref_hz = amb["dn_stop"]
        p.back_ref_hz = 1.25 * max(near["dn_back"], amb["dn_back"])   # margin for the 2-cell rate noise
        rep["stop_ref_hz"], rep["back_ref_hz"] = p.stop_ref_hz, p.back_ref_hz
        # d. visual component of the steering readout
        X, y = [], []
        for kind in ("front@0.5", "front@0.3", "front@0.7", "left@0.5", "right@0.5", "left@0.3", "right@0.3",
                     "left@0.7", "right@0.7", "room1.0", "room0.6"):
            for approach in (False, True):
                m = self._measure_scene(kind, 0.0, 0.0, approach=approach)
                eL, eR = m["dn_escape_turn_L"] / p.r_ref_hz, m["dn_escape_turn_R"] / p.r_ref_hz
                fL, fR = m["dn_forward_L"] / p.r_ref_hz, m["dn_forward_R"] / p.r_ref_hz
                X.append([eR - eL, eR + eL, fR - fL, 1.0])
                y.append((m["dn_steer_R"] - m["dn_steer_L"]) / p.r_ref_hz - p.steer_offset)
        coef, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
        p.steer_vis_coef = [float(c) for c in coef]
        rep["steer_vis_coef"] = p.steer_vis_coef
        rep["steer_vis_fit_r2"] = float(1 - np.var(np.array(y) - np.array(X) @ coef) / max(np.var(y), 1e-9))
        return rep

    def save_calibration(self, path: str) -> None:
        p = self.cfg.decoder
        with open(path, "w") as f:
            json.dump(dict(fc2_phase_offset_deg=self.cfg.fc2_phase_offset_deg,
                           steer_sign=p.steer_sign, steer_gain_norm=p.steer_gain_norm,
                           steer_offset=p.steer_offset, escape_sign=p.escape_sign,
                           vis_loom_drive=self.cfg.vis_loom_drive, vis_near_drive=self.cfg.vis_near_drive,
                           stop_ref_hz=p.stop_ref_hz, back_ref_hz=p.back_ref_hz,
                           steer_vis_coef=p.steer_vis_coef), f, indent=2)

    def load_calibration(self, path: str) -> None:
        if not os.path.exists(path):
            return
        d = json.load(open(path))
        self.cfg.fc2_phase_offset_deg = float(d.get("fc2_phase_offset_deg", 0.0))
        p = self.cfg.decoder
        p.steer_sign = float(d.get("steer_sign", 1.0))
        p.steer_gain_norm = float(d.get("steer_gain_norm", 1.0))
        p.steer_offset = float(d.get("steer_offset", 0.0))
        p.escape_sign = float(d.get("escape_sign", 1.0))
        self.cfg.vis_loom_drive = float(d.get("vis_loom_drive", self.cfg.vis_loom_drive))
        self.cfg.vis_near_drive = float(d.get("vis_near_drive", self.cfg.vis_near_drive))
        p.stop_ref_hz = float(d.get("stop_ref_hz", 0.0))
        p.back_ref_hz = float(d.get("back_ref_hz", 0.0))
        p.steer_vis_coef = list(d.get("steer_vis_coef", [0.0, 0.0, 0.0]))
