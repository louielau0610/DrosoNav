"""Four-condition S/P probe: legal stride adjustment x unannounced trunk push."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np

from common.sp.control import Go2Plant, ReferencePolicy
from active_disturbance.sp_feedback import EncoderStream, FeedbackParameters, SelectiveFeedback


@dataclass
class Task:
    duration: float = 8.
    settle: float = .8
    speed: float = .14
    adjustment: float = .10
    action_start: float = 2.4
    action_end: float = 4.8
    ramp: float = .4
    push_start: float = 3.1
    push_duration: float = .18
    push_force: float = -25.


def reference(t, active, task):
    ramp_up = np.clip((t-task.action_start)/task.ramp, 0., 1.)
    ramp_down = np.clip((task.action_end-t)/task.ramp, 0., 1.)
    amount = min(ramp_up, ramp_down)
    amount = amount*amount*(3-2*amount)
    return task.speed+active*task.adjustment*amount


def push_force(t, disturbed, task):
    return task.push_force if disturbed and task.push_start-1e-10 <= t < task.push_start+task.push_duration-1e-10 else 0.


def run_episode(method, parameters, task, seed, active, disturbed):
    started = time.perf_counter()
    plant = Go2Plant()
    phase = float(np.random.default_rng(seed).uniform())
    plant.reset(phase0=phase)
    policy = ReferencePolicy(plant.c)
    encoder = EncoderStream(seed, dt=plant.c.control_dt)
    feedback = None if method == 'base' else SelectiveFeedback(method, parameters, plant.c.control_dt)
    activity = np.tile([1., 0.], (4, 1))
    target = np.zeros(plant.model.nu)
    control_every = round(plant.c.control_dt/plant.c.dt)
    policy_every = round(plant.c.policy_dt/plant.c.dt)
    log = []
    q_log, qref_log, dqref_log, nominal_log, applied_log, gate_log = [], [], [], [], [], []
    applied_qref_log, applied_dqref_log = [], []
    force_impulse = 0.
    force_steps = 0
    effort = 0.
    upright = True
    for step in range(round((task.settle+task.duration)/plant.c.dt)):
        t = step*plant.c.dt-task.settle
        speed = reference(t, active, task) if t >= 0 else 0.
        if step % policy_every == 0 and t >= 0:
            policy(plant.observe(0., speed, t))
            activity = policy.activity[0].copy()
        if step % control_every == 0:
            q, dq = encoder.sample(plant.data.qpos[plant.qadr], plant.data.qvel[plant.vadr])
            if feedback is not None:
                feedback.observe(q, dq)
            target, _, _ = plant.low_level(activity, max(t, 0.), standing=t < 0,
                                           feedback=feedback if t >= 0 else None)
            if t >= 0:
                _, angles, velocity, _ = plant.body_state()
                trace = plant.reference_trace
                gate = feedback.last['gate'] if feedback is not None else np.ones(4)
                increment = trace['applied_activity']-trace['nominal_activity']
                log.append([t, speed, velocity[0], velocity[1], angles[0], angles[1], angles[2],
                            plant.data.qpos[2], plant.data.qpos[0], plant.data.qpos[1],
                            push_force(t, disturbed, task),
                            np.sqrt(np.mean((trace['nominal_qref']-plant.data.qpos[plant.qadr])**2)),
                            np.sqrt(np.mean(increment**2)), np.mean(gate)])
                q_log.append(plant.data.qpos[plant.qadr].copy())
                qref_log.append(trace['nominal_qref'])
                dqref_log.append(trace['nominal_dqref'])
                applied_qref_log.append(trace['qref'])
                applied_dqref_log.append(trace['dqref'])
                nominal_log.append(trace['nominal_activity'])
                applied_log.append(trace['applied_activity'])
                gate_log.append(gate.copy())
                if not np.isfinite(plant.data.qpos).all() or plant.data.qpos[2] < .18 or np.linalg.norm(angles[:2]) > .8:
                    upright = False
                    break
        plant.data.xfrc_applied[:] = 0.
        force = push_force(t, disturbed, task)
        plant.data.xfrc_applied[plant.base, 0] = force
        force_impulse += force*plant.c.dt
        force_steps += int(force != 0.)
        plant.step(target)
        if t >= 0:
            effort += float(np.sum(plant.data.ctrl**2))*plant.c.dt
    plant.data.xfrc_applied[:] = 0.
    data = np.asarray(log)
    valid = data[:, 0] >= 1.5
    action = (data[:, 0] >= task.action_start) & (data[:, 0] <= task.action_end)
    result = dict(method=method, seed=seed, active=active, disturbed=disturbed, phase=phase,
                  upright=upright, speed_mae=float(np.abs(data[valid, 2]-data[valid, 1]).mean()) if valid.any() else None,
                  action_speed_mae=float(np.abs(data[action, 2]-data[action, 1]).mean()) if action.any() else None,
                  joint_rmse=float(np.sqrt(np.mean(data[valid, 11]**2))) if valid.any() else None,
                  activity_rms=float(np.sqrt(np.mean(data[valid, 12]**2))) if valid.any() else None,
                  max_tilt=float(np.linalg.norm(data[:, 4:6], axis=1).max()),
                  max_lateral_m=float(np.abs(data[:, 9]).max()), distance_m=float(data[-1, 8]-data[0, 8]),
                  effort_nm2_s=effort, force_impulse_ns=force_impulse, force_steps=force_steps,
                  simulated_seconds=float(plant.data.time), wall_seconds=time.perf_counter()-started)
    arrays = dict(trace=data, q=np.asarray(q_log), nominal_qref=np.asarray(qref_log),
                  nominal_dqref=np.asarray(dqref_log), nominal_activity=np.asarray(nominal_log),
                  applied_activity=np.asarray(applied_log), gate=np.asarray(gate_log))
    arrays.update(applied_qref=np.asarray(applied_qref_log), applied_dqref=np.asarray(applied_dqref_log))
    return result, arrays


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=['base', 'fixed', 'scheduled', 'dynamic'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[11])
    parser.add_argument('--config', type=Path, help='Explicit method parameter dictionaries and task overrides')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
    task = Task(**config.get('task', {}))
    args.out.mkdir(parents=True, exist_ok=False)
    parameter_sets = config.get('parameter_sets', {'initial': {}})
    save_json(args.out/'protocol.json', dict(version='sp_vnc_02', task=asdict(task), methods=args.methods,
        seeds=args.seeds, parameter_sets=parameter_sets,
        method_parameters=config.get('method_parameters', {}),
        selection='mean four-condition speed MAE after 1.5 s; upright required; joint error/effort reported separately',
        information='common reference policy/posture uses declared simulation body state; local feedback uses delayed noisy joint encoders, current nominal q/dq references and kinematic projection only',
        encoder=dict(delay_s=.01, q_std_rad=.001, dq_std_rad_s=.01, extrapolation='constant velocity'),
        engineering='all numerical task values, encoder noise, gains, projection and dynamics; not measured physiology',
        columns=['t','reference_speed','vx','vy','roll','pitch','yaw','height','x','y','world_force_x','joint_rmse','activity_rms','mean_gate'],
        training=0, pretrained_policy_used=False, base='shared hand-designed S/P ReferencePolicy and low-level control',
        independence='development probe; no confirmatory reliability or data-efficiency claim'))
    results = []
    try:
        for label, values in parameter_sets.items():
            for method in args.methods:
                if method == 'base' and label != next(iter(parameter_sets)):
                    continue
                parameters = FeedbackParameters(**config.get('method_parameters', {}).get(method, values))
                for seed in args.seeds:
                    for active, disturbed in ((0, 0), (1, 0), (0, 1), (1, 1)):
                        name = f'{label}_{method}_s{seed}_C{active}{disturbed}'
                        result, arrays = run_episode(method, parameters, task, seed, active, disturbed)
                        result.update(name=name, parameters=asdict(parameters), parameter_set=label)
                        np.savez_compressed(args.out/f'{name}.npz', **arrays)
                        results.append(result)
                        save_json(args.out/'episodes.json', results)
                        print(f'{name}: upright={result["upright"]} speed_MAE={result["speed_mae"]} joint_RMSE={result["joint_rmse"]}', flush=True)
    finally:
        save_json(args.out/'cost.json', dict(episodes=len(results), simulated_seconds=sum(r['simulated_seconds'] for r in results),
                  wall_seconds=sum(r['wall_seconds'] for r in results), training=0,
                  fallen=sum(not r['upright'] for r in results)))


if __name__ == '__main__':
    main()
