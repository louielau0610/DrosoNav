"""Headless Go2 motion tests, actual joint/contact traces and optional video."""
import argparse
import json
import time as timer
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import mujoco
from .control import Go2Plant, Settings, ReferencePolicy, ik


def targets(time, task):
    speed = .20
    heading = 0.
    if task == "turn" and time >= 3.: heading = .6
    if task == "reverse_turn" and time >= 3.: heading = -.6
    if task == "switch": speed = .12 if time < 3. else (.30 if time < 6. else .18)
    if task == "stand": speed = 0.
    return heading, speed


def policy_activity(policy, obs):
    if isinstance(policy, ReferencePolicy):
        policy(obs)
        return policy.activity[0]
    with torch.no_grad():
        policy(tuple(torch.as_tensor(x, dtype=torch.float32) for x in obs))
    return policy.activity.detach().cpu().numpy()[0]


def episode(policy, task="straight", settings=None, duration=10., phase0=0., video=None, profile=None, disturbance=None, plant=None):
    plant = plant or Go2Plant(settings, visual=video is not None)
    plant.reset(phase0)
    c, d = plant.c, plant.data
    dt = c.control_dt; substeps = round(dt/c.dt)
    activity = np.tile([1., 0.], (4, 1))
    for _ in range(round(1./dt)):
        tau, _, _ = plant.low_level(activity, 0., standing=True)
        for _ in range(substeps): plant.step(tau)
    warmup_height = float(d.qpos[2])
    policy.reset(1)
    if not isinstance(policy, ReferencePolicy):
        # Previous activity is the actual common warmup command, not an unknown zero.
        policy.state[:] = torch.as_tensor(activity, dtype=policy.state.dtype, device=policy.state.device)
    records = []
    frames = []
    renderer = mujoco.Renderer(plant.model, height=368, width=640) if video is not None else None
    camera = mujoco.MjvCamera(); camera.distance = 1.6; camera.azimuth = 130.; camera.elevation = -22.
    fall = False
    start = timer.perf_counter()
    previous_raw = activity.copy()
    for i in range(round(duration/dt)):
        t = i*dt
        heading, speed = targets(t, task)
        if profile is not None:
            heading = profile["angle"] if t >= profile["heading_time"] else 0.
            speed = profile["speed"] if t >= profile["speed_time"] else profile.get("initial_speed", .16)
        if disturbance is not None:
            leg = disturbance["leg"]
            plant.model.geom_friction[plant.geoms[leg], 0] = disturbance["friction"] if disturbance["start"] <= t < disturbance["end"] else c.friction
        if i % round(c.policy_dt/dt) == 0:
            obs = plant.observe(heading, speed, t)
            history = previous_raw.copy()
            raw = policy_activity(policy, obs)
            previous_raw = raw.copy()
            ramp = min(t/.8, 1.)
            activity = (1-ramp)*np.tile([1., 0.], (4, 1))+ramp*raw
        tau, feet, stance = plant.low_level(activity, t, standing=task == "stand")
        for _ in range(substeps): plant.step(tau)
        rotation, angles, velocity, omega = plant.body_state()
        error = np.arctan2(np.sin(heading-angles[2]), np.cos(heading-angles[2]))
        fall = bool(d.qpos[2] < .17 or np.max(np.abs(angles[:2])) > .9)
        if i % 2 == 0:
            records.append(dict(time=t, body=np.r_[d.qpos[:3], angles, velocity, omega],
                joints=d.qpos[plant.qadr].copy(), joint_velocity=d.qvel[plant.vadr].copy(),
                torque=plant.torque.copy(), activity=activity.copy(), foot_target=feet.copy(),
                foot_actual=plant.feet(), contact=plant.contact(), error=error, speed_error=velocity[0]-speed,
                target_heading=heading, target_speed=speed, global_obs=obs[0][0], local_obs=obs[1][0],
                history=history, raw_activity=raw))
        if renderer is not None and i % 5 == 0:
            camera.lookat[:] = d.qpos[:3]
            renderer.update_scene(d, camera=camera); frames.append(renderer.render())
        if fall: break
    trace = {k: np.asarray([row[k] for row in records]) for k in records[0]}
    late = trace["time"] >= max(duration-2., duration*.6)
    if not late.any(): late = np.ones(len(records), dtype=bool)
    speed_mae = float(np.abs(trace["speed_error"][late]).mean())
    heading_mae = float(np.abs(trace["error"][late]).mean())
    whole = trace["time"] >= min(1., trace["time"][-1])
    speed_all = float(np.abs(trace["speed_error"][whole]).mean())
    heading_all = float(np.abs(trace["error"][whole]).mean())
    challenge = (trace["time"] >= 3.1) & (trace["time"] < 5.)
    challenge_speed = float(np.abs(trace["speed_error"][challenge]).mean()) if challenge.any() else None
    challenge_heading = float(np.abs(trace["error"][challenge]).mean()) if challenge.any() else None
    metric = dict(task=task, duration_simulated=float((i+1)*dt), requested_duration=duration,
        fall=fall, speed_mae=speed_mae, heading_mae=heading_mae,
        speed_mae_all=speed_all, heading_mae_all=heading_all,
        challenge_speed_mae=challenge_speed, challenge_heading_mae=challenge_heading,
        challenge_observed_seconds=float(challenge.sum()*.02),
        challenge_joint_pass=bool(not fall and challenge_speed is not None and challenge_speed < .08 and challenge_heading < .20),
        actual_speed=float(trace["body"][late, 6].mean()),
        height_min=float(trace["body"][:, 2].min()), warmup_height=warmup_height,
        roll_pitch_max=float(np.abs(trace["body"][:, 3:5]).max()),
        contact_samples=int(trace["contact"].sum()),
        joint_pass=bool(not fall and speed_mae < .08 and heading_mae < .20),
        objective=float(speed_mae/.08+heading_mae/.20+.2*(speed_all/.08+heading_all/.20)+10*fall+2*(1-(i+1)*dt/duration)),
        wall_seconds=timer.perf_counter()-start, settings=asdict(c))
    if renderer is not None:
        import imageio.v2 as imageio
        imageio.mimwrite(video, frames, fps=20)
        renderer.close()
    return metric, trace


def ik_check():
    p = Go2Plant(); p.reset()
    actual = p.feet(); proposed = ik(actual)
    original = p.data.qpos[p.qadr].copy()
    p.data.qpos[p.qadr] = proposed
    mujoco.mj_forward(p.model, p.data)
    error = float(np.abs(p.feet()-actual).max())
    print(json.dumps(dict(ik_position_error_m=error, joint_reconstruction_error_rad=float(np.abs(proposed-original).max()),
        nq=p.model.nq, nv=p.model.nv, nu=p.model.nu, mass=p.mass)))
    return error


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["ik", "basic"]); a.add_argument("output", type=Path, nargs="?")
    a.add_argument("--tasks", nargs="+", default=["stand", "straight", "turn", "reverse_turn", "switch"])
    a.add_argument("--duration", type=float, default=10.); a.add_argument("--video", action="store_true")
    v = a.parse_args()
    if v.stage == "ik": ik_check(); return
    v.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for task in v.tasks:
        metric, trace = episode(ReferencePolicy(), task, duration=v.duration,
            video=v.output/f"{task}.mp4" if v.video else None)
        np.savez_compressed(v.output/f"{task}.npz", **trace)
        (v.output/f"{task}.json").write_text(json.dumps(metric, indent=2), encoding="utf-8")
        rows.append(metric); print(json.dumps(metric), flush=True)
    pd.DataFrame([{k:v for k,v in x.items() if k != "settings"} for x in rows]).to_csv(v.output/"metrics.csv", index=False)


if __name__ == "__main__": main()
