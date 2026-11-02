#!/usr/bin/env python3
"""Headless 2-D stand-in for Gazebo: differential-drive robot + 360° LiDAR in a
walled room with pillars.  Used to test the fly-brain controller end to end
without ROS/Gazebo.  Robot and LiDAR numbers follow TurtleBot3 burger / LDS-01.

Usage:
    python3 sim/mock_world.py --cache connectome_cache/synthetic --episodes 10 --plot out.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from malecns_nav.brain import Brain, BrainConfig  # noqa: E402


# ---------------------------------------------------------------------------- geometry
def ray_segments(ox, oy, dx, dy, segs):
    """Smallest positive t for rays (n) vs segments (m,4). Returns (n,) distances."""
    x1, y1, x2, y2 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    ex, ey = (x2 - x1)[None, :], (y2 - y1)[None, :]
    dx, dy = dx[:, None], dy[:, None]
    denom = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((x1[None, :] - ox) * ey - (y1[None, :] - oy) * ex) / denom
        u = ((x1[None, :] - ox) * dy - (y1[None, :] - oy) * dx) / denom
    ok = (np.abs(denom) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    t = np.where(ok, t, np.inf)
    return t.min(axis=1)


def ray_circles(ox, oy, dx, dy, circles):
    """Rays vs circles (m,3: cx, cy, r)."""
    cx, cy, r = circles[:, 0][None, :], circles[:, 1][None, :], circles[:, 2][None, :]
    dx, dy = dx[:, None], dy[:, None]
    fx, fy = ox - cx, oy - cy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4 * c
    with np.errstate(invalid="ignore"):
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
    t1 = (-b - sq) / 2
    t2 = (-b + sq) / 2
    t = np.where(t1 > 0, t1, np.where(t2 > 0, t2, np.inf))
    t = np.where(np.isnan(t), np.inf, t)
    return t.min(axis=1)


class World:
    def __init__(self, half=3.0, pillar_r=0.2, pillar_grid=(-1.5, 0.0, 1.5), seed=0,
                 extra_boxes=0):
        rng = np.random.default_rng(seed)
        h = half
        self.segs = np.array([[-h, -h, h, -h], [h, -h, h, h], [h, h, -h, h], [-h, h, -h, -h]], float)
        circles = [(x, y, pillar_r) for x in pillar_grid for y in pillar_grid]
        self.circles = np.array(circles, float) if circles else np.zeros((0, 3))
        for _ in range(extra_boxes):
            cx, cy, s = rng.uniform(-2.2, 2.2), rng.uniform(-2.2, 2.2), 0.3
            box = np.array([[cx - s, cy - s, cx + s, cy - s], [cx + s, cy - s, cx + s, cy + s],
                            [cx + s, cy + s, cx - s, cy + s], [cx - s, cy + s, cx - s, cy - s]])
            self.segs = np.vstack([self.segs, box])

    def scan(self, x, y, th, az_deg, r_min=0.12, r_max=3.5, noise=0.01, rng=None):
        a = th + np.deg2rad(az_deg)
        dx, dy = np.cos(a), np.sin(a)
        t = ray_segments(x, y, dx, dy, self.segs)
        if len(self.circles):
            t = np.minimum(t, ray_circles(x, y, dx, dy, self.circles))
        if rng is not None and noise > 0:
            t = t + rng.normal(0, noise, t.shape)
        t = np.where((t < r_min) | (t > r_max), np.inf, t)
        return t

    def clearance(self, x, y):
        """Distance from (x,y) to the nearest obstacle surface."""
        d = np.inf
        for x1, y1, x2, y2 in self.segs:
            px, py = x2 - x1, y2 - y1
            u = np.clip(((x - x1) * px + (y - y1) * py) / (px * px + py * py), 0, 1)
            d = min(d, math.hypot(x - (x1 + u * px), y - (y1 + u * py)))
        for cx, cy, r in self.circles:
            d = min(d, math.hypot(x - cx, y - cy) - r)
        return d

    def free(self, x, y, margin=0.35):
        return self.clearance(x, y) > margin and abs(x) < 2.6 and abs(y) < 2.6


# ---------------------------------------------------------------------------- episode
def run_episode(brain: Brain, world: World, start, goal, *, dt=0.05, t_max=120.0,
                robot_r=0.11, v_acc=0.6, w_acc=4.0, rng=None, log=False):
    x, y, th = start
    v, w = 0.0, 0.0
    az = np.arange(-180.0, 180.0, 1.0)          # LDS-01: 360 rays, 1 deg
    brain.reset()
    traj, rates, t = [], [], 0.0
    min_clear = np.inf
    status = "timeout"
    while t < t_max:
        ranges = world.scan(x, y, th, az, rng=rng)
        bearing = None if goal is None else math.atan2(goal[1] - y, goal[0] - x)
        cmd = brain.step(ranges, az, th, bearing, dt)
        # acceleration-limited tracking of the commanded twist (like a real base)
        v += np.clip(cmd.v - v, -v_acc * dt, v_acc * dt)
        w += np.clip(cmd.w - w, -w_acc * dt, w_acc * dt)
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th = (th + w * dt + math.pi) % (2 * math.pi) - math.pi
        t += dt
        clear = world.clearance(x, y)
        min_clear = min(min_clear, clear)
        traj.append((t, x, y, th, v, w))
        if log:
            d = cmd.debug
            err = 0.0 if bearing is None else math.degrees(((bearing - th) + math.pi) % (2 * math.pi) - math.pi)
            rates.append((t, d["steer_L"], d["steer_R"], d["esc_L"], d["esc_R"], d["stop"], d["back"], err))
        if clear < robot_r:
            status = "collision"
            break
        if goal is not None and math.hypot(goal[0] - x, goal[1] - y) < 0.25:
            status = "success"
            break
    return dict(status=status, t=t, min_clearance=float(min_clear),
                path_len=float(sum(math.hypot(traj[i][1] - traj[i - 1][1], traj[i][2] - traj[i - 1][2])
                                   for i in range(1, len(traj)))),
                traj=np.array(traj), rates=np.array(rates) if log else None)


def sample_pose(world, rng, margin=0.35):
    while True:
        x, y = rng.uniform(-2.5, 2.5, 2)
        if world.free(x, y, margin):
            return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="connectome_cache/synthetic")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default="", help="JSON with BrainConfig overrides (e.g. config/real_graph_params.json)")
    ap.add_argument("--t-max", type=float, default=120.0)
    ap.add_argument("--extra-boxes", type=int, default=2)
    ap.add_argument("--plot", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--no-goal", action="store_true", help="pure obstacle avoidance (wander)")
    ap.add_argument("--no-calibrate", action="store_true")
    args = ap.parse_args()

    cfg = BrainConfig.from_json(args.cache, args.params or None)
    brain = Brain(cfg)
    print(brain.cx.summary())
    calib = os.path.join(args.cache, "calibration.json")
    if os.path.exists(calib) and args.no_calibrate:
        brain.load_calibration(calib)
    else:
        brain.calibrate(verbose=False)
        brain.save_calibration(calib)
    print("calibration:", json.load(open(calib)))

    rng = np.random.default_rng(args.seed)
    results = []
    t0 = time.time()
    for ep in range(args.episodes):
        world = World(seed=args.seed + ep, extra_boxes=args.extra_boxes)
        sx, sy = sample_pose(world, rng)
        while True:
            gx, gy = sample_pose(world, rng, margin=0.6)
            if math.hypot(gx - sx, gy - sy) > 2.5:
                break
        start = (sx, sy, rng.uniform(-math.pi, math.pi))
        goal = (gx, gy)
        if args.no_goal:
            goal = None
            res = run_episode_nogoal(brain, world, start, dt=cfg.control_dt_s, t_max=args.t_max, rng=rng)
        else:
            res = run_episode(brain, world, start, goal, dt=cfg.control_dt_s, t_max=args.t_max,
                              rng=rng, log=(ep == 0))
        res["start"], res["goal"], res["world"] = start, goal, world
        results.append(res)
        print(f"ep {ep:2d} {res['status']:9s} t={res['t']:6.1f}s path={res['path_len']:5.2f}m "
              f"min_clear={res['min_clearance']:.2f}m")
    n_ok = sum(r["status"] == "success" for r in results)
    n_col = sum(r["status"] == "collision" for r in results)
    print(f"\n{n_ok}/{len(results)} reached goal, {n_col} collisions, "
          f"{time.time() - t0:.1f}s wall for {sum(r['t'] for r in results):.0f}s sim")

    if args.json:
        json.dump([{k: v for k, v in r.items() if k not in ("traj", "rates", "world")} for r in results],
                  open(args.json, "w"), indent=1, default=float)
    if args.plot:
        plot(results, args.plot, brain)


def run_episode_nogoal(brain, world, start, dt, t_max, rng):
    return run_episode(brain, world, start, None, dt=dt, t_max=t_max, rng=rng, log=True)


def plot(results, path, brain):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(results)
    cols = min(n, 5)
    rows = int(math.ceil(n / cols)) + 1
    fig = plt.figure(figsize=(3.2 * cols, 3.2 * rows))
    for i, r in enumerate(results):
        ax = fig.add_subplot(rows, cols, i + 1)
        w = r["world"]
        for x1, y1, x2, y2 in w.segs:
            ax.plot([x1, x2], [y1, y2], "k-", lw=1)
        for cx, cy, rr in w.circles:
            ax.add_patch(plt.Circle((cx, cy), rr, color="0.4"))
        tr = r["traj"]
        ax.plot(tr[:, 1], tr[:, 2], "-", lw=1.2,
                color={"success": "tab:green", "collision": "tab:red", "timeout": "tab:orange"}[r["status"]])
        ax.plot(r["start"][0], r["start"][1], "bo", ms=4)
        if r["goal"] is not None:
            ax.plot(r["goal"][0], r["goal"][1], "g*", ms=10)
        ax.set_aspect("equal"); ax.set_xlim(-3.1, 3.1); ax.set_ylim(-3.1, 3.1)
        ax.set_title(f"ep{i} {r['status']} {r['t']:.0f}s", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    # neural trace for episode 0
    r0 = results[0]
    if r0["rates"] is not None and len(r0["rates"]):
        R = r0["rates"]
        ax = fig.add_subplot(rows, 1, rows)
        ax.plot(R[:, 0], R[:, 1], label="DNa02/03 L", color="tab:blue")
        ax.plot(R[:, 0], R[:, 2], label="DNa02/03 R", color="tab:cyan")
        ax.plot(R[:, 0], R[:, 3], label="escape DN L", color="tab:red")
        ax.plot(R[:, 0], R[:, 4], label="escape DN R", color="tab:pink")
        ax.plot(R[:, 0], R[:, 5], label="GF (stop)", color="k", lw=0.8)
        ax.plot(R[:, 0], R[:, 6], label="MDN (back)", color="tab:brown", lw=0.8)
        ax2 = ax.twinx()
        ax2.plot(R[:, 0], R[:, 7], color="tab:green", lw=0.8, alpha=0.6, label="heading error (deg)")
        ax2.set_ylim(-180, 180); ax2.set_ylabel("heading error (deg)")
        ax.set_xlabel("t (s)"); ax.set_ylabel("normalised DN rate")
        ax.legend(loc="upper right", fontsize=7, ncol=4)
        ax.set_title("episode 0: descending-neuron readout", fontsize=9)
    fig.suptitle(f"{brain.cx.source[:60]}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    main()
