"""A/B four-condition probe: local S/P action x unannounced toe force."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from common.sp.control import Go2Plant, ReferencePolicy, LEGS
from active_disturbance.sp_experiment import save_json
from active_disturbance.sp_feedback import EncoderStream
from active_disturbance.sp_role_feedback import CommandPredictor, RoleFeedback, RoleParameters
from active_disturbance.sp_role_feedback import CoordinationParameters
from common.sp.sensory import SharedSensing, SensingParameters


@dataclass
class RoleTask:
    duration: float = 4.5
    settle: float = .8
    speed: float = .14
    action_after: float = 2.
    action_leg: int = 0
    support_leg: int = 2
    action_phase: float = .55
    action_cycles: float = .60
    adjustment: float = .25
    push_phase: float = .84
    push_duration: float = .04
    push_force: float = -12.
    support_friction: float = .08
    slip_duration: float = .10
    sequence: tuple = ()
    phase0: float | None = None


def event_schedule(task, phase0, frequency, dt):
    if task.sequence:
        items = [event_schedule(replace(task, sequence=(), **item), phase0, frequency, dt)
                 for item in task.sequence]
        items.sort(key=lambda event: event['action_start'])
        return dict(items[0], items=items)
    offsets = (0., .5, .5, 0.)
    phase = (task.action_after*frequency+phase0+offsets[task.action_leg]) % 1.
    start = task.action_after+((task.action_phase-phase) % 1.)/frequency
    push = start+(task.push_phase-task.action_phase)/frequency
    return dict(action_start=start, action_end=start+task.action_cycles/frequency,
                swing_start=start+(.70-task.action_phase)/frequency,
                touchdown=start+(1-task.action_phase)/frequency,
                push_start=round(push/dt)*dt,
                push_end=round(push/dt)*dt+round(task.push_duration/dt)*dt,
                slip_end=round(push/dt)*dt+round(task.slip_duration/dt)*dt,
                action_leg=task.action_leg, support_leg=task.support_leg, adjustment=task.adjustment,
                push_force=task.push_force, support_friction=task.support_friction)


def action_command(activity, t, active, task, events):
    command = activity.copy()
    intent = np.zeros(4)
    for event in events.get('items', [events]):
        fraction = (t-event['action_start'])/(event['action_end']-event['action_start'])
        envelope = float(np.sin(np.pi*fraction)**2) if active and 0. < fraction < 1. else 0.
        leg = event['action_leg']
        command[leg, 0] -= event['adjustment']*envelope
        intent[leg] = max(intent[leg], envelope)
    return np.clip(command, 0., 1.), intent


def local_force(t, disturbed, task, events):
    return task.push_force if disturbed and events['push_start']-1e-10 <= t < events['push_end']-1e-10 else 0.


def world_disturbances(t, disturbed, task, events, scenario, nominal_friction):
    """World-side events only; these packets never enter the feedback module."""
    forces = np.zeros(4); friction = np.full(4, nominal_friction)
    for event in events.get('items', [events]):
        leg = event['action_leg'] if scenario == 'A' else event['support_leg']
        if disturbed and event['push_start']-1e-10 <= t < event['push_end']-1e-10:
            forces[leg] += event['push_force']
        if scenario == 'B' and disturbed and event['push_start']-1e-10 <= t < event['slip_end']-1e-10:
            friction[leg] = min(friction[leg], event['support_friction'])
    return forces, friction


def apply_toe_forces(plant, forces):
    plant.data.qfrc_applied[:] = 0.
    for leg in np.flatnonzero(forces):
        site = int(plant.sites[leg])
        mujoco.mj_applyFT(plant.model, plant.data, np.array([forces[leg], 0., 0.]), np.zeros(3),
                         plant.data.site_xpos[site], int(plant.model.site_bodyid[site]),
                         plant.data.qfrc_applied)


def apply_toe_force(plant, leg, force):
    forces = np.zeros(4); forces[leg] = force
    apply_toe_forces(plant, forces)


def contact_forces(plant):
    """Evaluation only: world-frame ground reaction at each named toe."""
    forces = np.zeros((4, 3)); wrench = np.zeros(6)
    for index, contact in enumerate(plant.data.contact):
        mujoco.mj_contactForce(plant.model, plant.data, index, wrench)
        world_force = contact.frame.reshape(3, 3).T@wrench[:3]
        for leg, geom in enumerate(plant.geoms):
            if contact.geom2 == geom:
                forces[leg] += world_force
            elif contact.geom1 == geom:
                forces[leg] -= world_force
    return forces


def episode_metrics(arrays, task, events, disturbed_leg, scenario='B'):
    if 'items' in events:
        records = []
        for event in events['items']:
            local_task = replace(task, action_leg=event['action_leg'], sequence=())
            leg = event['action_leg'] if scenario == 'A' else event['support_leg']
            row = episode_metrics(arrays, local_task, event, leg)
            during = (arrays['time'] >= event['push_start']) & (arrays['time'] < event['push_end'])
            row['scheduled_contact_fraction'] = float(arrays['contact'][during, leg].mean()) if during.any() else None
            row['push_contact_fraction'] = row['scheduled_contact_fraction'] if np.any(arrays['toe_force'][during, leg]) else None
            records.append(row)
        result = dict(records[0])
        for key in ('task_foot_rmse_m', 'action_foot_rmse_m', 'correction_rms'):
            result[key] = float(np.sqrt(np.mean([r[key]**2 for r in records])))
        result['event_metrics'] = records
        return result
    t = arrays['time']; body = arrays['body']
    window = (t >= events['action_start']) & (t < events['action_end']+1/3)
    error = arrays['feet'][:, :, 0]-arrays['nominal_feet'][:, :, 0]
    legs = sorted(set((task.action_leg, disturbed_leg)))
    result = dict(task_foot_rmse_m=float(np.sqrt(np.mean(error[window][:, legs]**2))),
                  action_foot_rmse_m=float(np.sqrt(np.mean(error[window, task.action_leg]**2))),
                  speed_mae=float(np.mean(np.abs(body[t >= 1.5, 0]-task.speed))),
                  max_tilt_rad=float(np.linalg.norm(body[t >= 1.5, 2:4], axis=1).max()),
                  correction_rms=float(np.sqrt(np.mean((arrays['applied_activity'][window]-arrays['nominal_activity'][window])**2))))
    contact = arrays['contact'][:, task.action_leg]
    touchdown = np.flatnonzero((t[1:] >= events['swing_start']) & (t[1:] <= events['touchdown']+.2)
                              & (contact[1:] > 0) & (contact[:-1] == 0))+1
    result['touchdown_error_s'] = float(t[touchdown[0]]-events['touchdown']) if len(touchdown) else None
    during = np.abs(arrays['force']) > 0
    result['push_contact_fraction'] = float(arrays['contact'][during, disturbed_leg].mean()) if during.any() else None
    slip = (t[1:] >= events['push_start']) & (t[1:] < events['slip_end'])
    result['toe_travel_during_event_m'] = float(np.abs(np.diff(arrays['world_feet'][:, disturbed_leg, 0]))[slip].sum())
    return result


def run_episode(method, parameters, task, seed, active, disturbed, scenario, model=None, coordination=None):
    started = time.perf_counter()
    plant = Go2Plant()
    plant.reset(phase0=float(np.random.default_rng(seed).uniform()) if task.phase0 is None else task.phase0)
    # Foot priority makes its friction explicit rather than max-mixed with floor.
    plant.model.geom_priority[plant.geoms] = 1
    events = event_schedule(task, plant.phase0, plant.c.frequency, plant.c.dt)
    disturbed_leg = task.action_leg if scenario == 'A' else task.support_leg
    policy, encoder = ReferencePolicy(plant.c), EncoderStream(seed, dt=plant.c.control_dt)
    predictor = CommandPredictor(model)
    observer=SharedSensing(seed,dt=plant.c.control_dt) if coordination is not None else None
    feedback = None if method == 'base' and (coordination is None or coordination.mode=='none') else RoleFeedback(method, parameters, plant.c.control_dt,coordination)
    activity = np.tile([1., 0.], (4, 1)); target = np.zeros(plant.model.nu)
    every = round(plant.c.control_dt/plant.c.dt); policy_every = round(plant.c.policy_dt/plant.c.dt)
    logs = {key: [] for key in ('time', 'body', 'feet', 'world_feet', 'nominal_feet', 'applied_feet',
            'contact', 'phase', 'intent', 'nominal_activity', 'applied_activity', 'applied_dqref',
            'encoder_q','encoder_dq', 'predictor_features', 'predicted_dq', 'gate', 'force', 'toe_friction',
            'contact_force', 'requested_shift', 'applied_shift', 'joint_torque',
            'estimated_contact','estimated_velocity','estimated_angles','imu_acc','imu_gyro','local_shift','body_shift',
            'allocated_shift','support_residual','toe_force','channel_gate','readout_gain')}
    impulse = effort = 0.; force_steps = 0; upright = True
    feedback_seconds = prediction_seconds = 0.; control_calls = 0

    class TimedFeedback:
        def correct(self, *args):
            nonlocal feedback_seconds
            start = time.perf_counter()
            result = feedback.correct(*args)
            feedback_seconds += time.perf_counter()-start
            return result

    timed_feedback = TimedFeedback()
    for step in range(round((task.settle+task.duration)/plant.c.dt)):
        t = step*plant.c.dt-task.settle
        forces, friction = world_disturbances(t, disturbed, task, events, scenario, plant.c.friction)
        plant.model.geom_friction[plant.geoms, 0] = friction
        if step % policy_every == 0 and t >= 0:
            policy(plant.observe(0., task.speed, t)); activity = policy.activity[0].copy()
        if step % every == 0:
            phase = plant.gait(max(t, 0.))[0]
            command, intent = action_command(activity, t, active, task, events)
            q, dq = encoder.sample(plant.data.qpos[plant.qadr], plant.data.qvel[plant.vadr])
            body_packet=None
            if observer is not None:
                body_packet=observer.update(q,dq,plant.data.sensor('study_acc').data,plant.data.sensor('study_gyro').data,phase)
                body_packet['desired_speed']=task.speed if t>=0 else 0.
            features = predictor.features(phase)
            predicted = np.zeros((4, 3))
            if model is not None:
                start = time.perf_counter(); predicted = predictor.predict(features)
                prediction_seconds += time.perf_counter()-start
            if feedback is not None:
                feedback.observe(q, dq, phase, intent, predicted,body_packet)
            plant_feedback = timed_feedback if t >= 0 and feedback is not None else None
            target, _, _ = plant.low_level(command, max(t, 0.), standing=t < 0, feedback=plant_feedback)
            trace = plant.reference_trace
            predictor.remember(trace['dqref'])
            if t >= 0:
                control_calls += 1
                _, angles, velocity, _ = plant.body_state()
                values = dict(time=t, body=np.r_[velocity[:2], angles, plant.data.qpos[2], plant.data.qpos[:2]],
                    feet=plant.feet(), world_feet=plant.data.site_xpos[plant.sites].copy(),
                    nominal_feet=trace['nominal_feet'], applied_feet=trace['applied_feet'],
                    contact=plant.contact(), phase=phase, intent=intent,
                    nominal_activity=trace['nominal_activity'], applied_activity=trace['applied_activity'],
                    applied_dqref=trace['dqref'], encoder_q=q,encoder_dq=dq, predictor_features=features,
                    predicted_dq=predicted, gate=feedback.last['gate'] if feedback else np.ones(4),
                    force=float(forces.sum()), toe_friction=friction[disturbed_leg], toe_force=forces.copy(),
                    contact_force=contact_forces(plant),
                    requested_shift=feedback.last['shift'] if feedback else np.zeros(4),
                    applied_shift=np.sign((trace['applied_feet']-trace['nominal_feet'])[:,0])*np.linalg.norm(trace['applied_feet']-trace['nominal_feet'],axis=1),
                    joint_torque=plant.data.ctrl[plant.act].copy(),
                    estimated_contact=body_packet['contact'] if observer else np.zeros(4),
                    estimated_velocity=body_packet['velocity'] if observer else np.zeros(3),
                    estimated_angles=body_packet['angles'] if observer else np.zeros(2),
                    imu_acc=body_packet['acc'] if observer else np.zeros(3),
                    imu_gyro=body_packet['gyro'] if observer else np.zeros(3),
                    local_shift=feedback.last['local_shift'] if feedback else np.zeros(4),
                    body_shift=feedback.last['body_shift'] if feedback else np.zeros(4),
                    allocated_shift=feedback.last['allocated_shift'] if feedback else np.zeros(4),
                    support_residual=feedback.last['support_residual'] if feedback else np.zeros(2),
                    channel_gate=feedback.last['channel_gate'] if feedback else np.ones((4, 2)),
                    readout_gain=feedback.last['readout_gain'] if feedback else np.ones(4))
                for key, value in values.items():
                    logs[key].append(value)
                if plant.data.qpos[2] < .18 or np.linalg.norm(angles[:2]) > .8:
                    upright = False
                    break
        apply_toe_forces(plant, forces)
        impulse += forces.sum()*plant.c.dt; force_steps += int(np.count_nonzero(forces))
        plant.step(target)
        if t >= 0:
            effort += float(np.sum(plant.data.ctrl**2))*plant.c.dt
    arrays = {k: np.asarray(v) for k, v in logs.items()}
    result = dict(method=method, scenario=scenario, seed=seed, active=active, disturbed=disturbed,
                  action_leg=task.action_leg, disturbed_leg=disturbed_leg, phase0=plant.phase0, events=events,
                  disturbed_legs=sorted(set(e['action_leg'] if scenario == 'A' else e['support_leg']
                      for e in events.get('items', [events]))),
                  upright=upright, force_impulse_ns=impulse, force_steps=force_steps, effort_nm2_s=effort,
                  simulated_seconds=float(plant.data.time), wall_seconds=time.perf_counter()-started,
                  feedback_us=feedback_seconds/max(control_calls, 1)*1e6,
                  predictor_us=prediction_seconds/max(control_calls, 1)*1e6)
    result.update(episode_metrics(arrays, task, events, disturbed_leg, scenario))
    return result, arrays


def paired_metrics(rows, folder):
    lookup = {(r['parameter_set'], r['method'], r['scenario'], r['seed'], r['active'], r['disturbed']): r for r in rows}
    for row in rows:
        prefix = (row['parameter_set'], row['method'], row['scenario'], row['seed'])
        with np.load(folder/(row['name']+'.npz')) as data:
            t = data['time']; events = row['events']
            if row['disturbed']:
                clean = lookup[(*prefix, row['active'], 0)]
                with np.load(folder/(clean['name']+'.npz')) as baseline:
                    n = min(len(t), len(baseline['time']))
                    speed_delta = np.linalg.norm(data['body'][:n, :2]-baseline['body'][:n, :2], axis=1)
                    legs = row.get('disturbed_legs', [row['disturbed_leg']])
                    foot_delta = np.max(np.abs(data['feet'][:n, legs, 0]-baseline['feet'][:n, legs, 0]), axis=1)
                    items = events.get('items', [events])
                    starts = sorted(e['push_start'] for e in items)
                    after = t[:n] >= starts[0]-1e-9
                    row['paired_speed_area_m'] = float(np.sum(speed_delta[after])*.01)
                    if row['active']:
                        passive = lookup[(*prefix, 0, 1)]; neutral = lookup[(*prefix, 0, 0)]
                        with np.load(folder/(passive['name']+'.npz')) as passive_data, np.load(folder/(neutral['name']+'.npz')) as neutral_data:
                            count = min(n, len(passive_data['time']), len(neutral_data['time']))
                            interaction = (data['body'][:count, :2]-baseline['body'][:count, :2]
                                -passive_data['body'][:count, :2]+neutral_data['body'][:count, :2])
                            row['body_interaction_area_m'] = float(np.linalg.norm(interaction[after[:count]], axis=1).sum()*.01)
                    row['paired_foot_area_m_s'] = float(np.sum(foot_delta[after])*.01)
                    row['recovery_s'] = None
                    ends = [max(e['push_end'], e['slip_end']) if row['scenario'] == 'B' else e['push_end'] for e in items]
                    event_end = max(ends)
                    row['event_body_area_m'] = [float(speed_delta[(t[:n] >= start-1e-9) &
                        (t[:n] < (starts[j+1]-1e-9 if j+1 < len(starts) else np.inf))].sum()*.01)
                        for j, start in enumerate(starts)]
                    for i in np.flatnonzero(t[:n] >= event_end-1e-9):
                        if i+20 <= n and np.all(speed_delta[i:i+20] <= .03) and np.all(foot_delta[i:i+20] <= .005):
                            row['recovery_s'] = max(0., float(t[i]-event_end))
                            break
            if row['active'] and not row['disturbed']:
                clean = lookup[(*prefix, 0, 0)]
                with np.load(folder/(clean['name']+'.npz')) as baseline:
                    n = min(len(t), len(baseline['time']))
                    response = []
                    for event in events.get('items', [events]):
                        leg = event.get('action_leg', row['action_leg'])
                        window = (t[:n] >= event['action_start']) & (t[:n] < event['action_end']+.1)
                        requested = data['nominal_feet'][:n, leg, 0]-baseline['nominal_feet'][:n, leg, 0]
                        actual = data['feet'][:n, leg, 0]-baseline['feet'][:n, leg, 0]
                        response.append(dict(rmse_m=float(np.sqrt(np.mean((actual[window]-requested[window])**2))),
                            requested_peak_m=float(np.max(np.abs(requested[window]))),
                            actual_peak_m=float(np.max(np.abs(actual[window])))))
                    row['action_response_rmse_m'] = float(np.sqrt(np.mean([r['rmse_m']**2 for r in response])))
                    for key in ('requested_peak_m', 'actual_peak_m'):
                        row[key] = float(np.mean([r[key] for r in response]))
                    row['event_action_response'] = response


def summarize(rows):
    output = []
    for method, label, scenario in dict.fromkeys((r['method'], r['parameter_set'], r['scenario']) for r in rows):
        group = [r for r in rows if (r['method'], r['parameter_set'], r['scenario']) == (method, label, scenario)]
        item = dict(method=method, parameter_set=label, scenario=scenario, episodes=len(group),
                    upright=sum(r['upright'] for r in group), parameters=group[0]['parameters'])
        for key in ('task_foot_rmse_m', 'action_foot_rmse_m', 'speed_mae', 'max_tilt_rad', 'correction_rms',
                    'paired_speed_area_m', 'paired_foot_area_m_s', 'action_response_rmse_m',
                    'requested_peak_m', 'actual_peak_m', 'effort_nm2_s', 'feedback_us', 'predictor_us'):
            values = [r[key] for r in group if r.get(key) is not None]
            item[key] = float(np.mean(values)) if values else None
        item['recovery_s'] = [r['recovery_s'] for r in group if r['disturbed']]
        output.append(item)
    return output


def fit_predictor(folders):
    features, velocity, sources = [], [], []
    for folder in folders:
        for row in json.loads((folder/'episodes.json').read_text(encoding='utf-8')):
            # A and B unperturbed runs coincide; use A only, never disturbed traces.
            if row['method'] != 'base' or row['disturbed'] or row['scenario'] != 'A':
                continue
            with np.load(folder/(row['name']+'.npz')) as data:
                valid = data['time'] >= 1.
                features.append(data['predictor_features'][valid]); velocity.append(data['encoder_dq'][valid])
            sources.append(dict(folder=str(folder), episode=row['name']))
    start = time.perf_counter()
    model = CommandPredictor.fit(np.concatenate(features), np.concatenate(velocity))
    model.update(sources=sources, fit_seconds=time.perf_counter()-start)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=['base', 'fixed', 'scheduled', 'dynamic'])
    parser.add_argument('--scenarios', nargs='+', choices=['A', 'B'], default=['A', 'B'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[11])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--fit-from', nargs='+', type=Path, help='Clean base A runs for command-response identification')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
    task = RoleTask(**config.get('task', {}))
    model = fit_predictor(args.fit_from) if args.fit_from else config.get('predictor')
    if model is None and config.get('predictor_from'):
        model=json.loads((args.config.parent/config['predictor_from']).read_text(encoding='utf-8'))['predictor']
    parameter_sets = config.get('parameter_sets', {'initial': {}})
    candidates=config.get('candidates')
    if candidates is None:
        candidates=[dict(label=label,method=method,parameters=config.get('method_parameters',{}).get(method,values),
                         coordination=config.get('coordination'))
                    for label,values in parameter_sets.items() for method in args.methods
                    if method!='base' or label==next(iter(parameter_sets))]
    if any(c['method']=='predictive' for c in candidates) and model is None:
        parser.error('predictive requires an identified predictor or --fit-from')
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out/'protocol.json', dict(version='sp_roles_02', task=asdict(task), methods=args.methods,
        scenarios=args.scenarios, seeds=args.seeds, parameter_sets=parameter_sets,
        method_parameters=config.get('method_parameters', {}), predictor=model,
        candidates=candidates,sensing=asdict(SensingParameters()),
        selection=config.get('selection','development mean A/B four-condition task-leg fore/aft RMSE; all upright; paired recovery and body metrics separate'),
        information='local feedback shares delayed noisy encoders, issued targets, planned phase and local intent; coordination adds delayed noisy accelerometer/gyro and encoder-derived contact/velocity estimates; common PD uses ideal simulation joints, common support uses simulation body state/dynamics',
        engineering='task numbers, role-to-gate mapping, FIR model, gains and readout are engineering choices',
        force='world-x toe force through mj_applyFT; B also reduces only the disturbed toe friction for slip_duration; foot geom priority=1; no event/force/contact truth passed to local feedback',
        leg_order=LEGS, body_columns=['vx','vy','roll','pitch','yaw','height','x','y'],
        encoder=dict(delay_s=.01, q_std_rad=.001, dq_std_rad_s=.01),
        pretrained_policy_used=False, neural_training=0,
        identification='ridge FIR fit on clean development data; costs and sources in predictor'))
    rows = []
    try:
        for candidate in candidates:
            label,method=candidate['label'],candidate['method']
            parameters=RoleParameters(**candidate.get('parameters',{}))
            values=candidate.get('coordination')
            coordination=CoordinationParameters(**values) if values is not None else None
            for seed in args.seeds:
                for scenario in args.scenarios:
                    for active, disturbed in ((0,0), (1,0), (0,1), (1,1)):
                        name = f'{label}_{method}_{scenario}_s{seed}_C{active}{disturbed}'
                        result, arrays = run_episode(method, parameters, task, seed, active, disturbed, scenario, model,coordination)
                        result.update(name=name, parameter_set=label, parameters=asdict(parameters),coordination=values)
                        np.savez_compressed(args.out/(name+'.npz'), **arrays)
                        rows.append(result); save_json(args.out/'episodes.json', rows)
                        print(f'{name}: upright={result["upright"]} foot_mm={1000*result["task_foot_rmse_m"]:.3f}', flush=True)
        paired_metrics(rows, args.out)
        save_json(args.out/'episodes.json', rows)
        save_json(args.out/'summary.json', summarize(rows))
    finally:
        save_json(args.out/'cost.json', dict(episodes=len(rows), simulated_seconds=sum(r['simulated_seconds'] for r in rows),
            wall_seconds=sum(r['wall_seconds'] for r in rows), fallen=sum(not r['upright'] for r in rows),
            neural_training=0, identification_fit_seconds=model.get('fit_seconds', 0.) if model and args.fit_from else 0.))


if __name__ == '__main__':
    main()
