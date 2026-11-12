"""Information-value gate for coupled sensing/actuation changes in MuJoCo.

This experiment evaluates ordinary controllers and diagnostic truth assistance.
It does not implement or claim a new biological state-update mechanism.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from common.experiment import save_json
from common.go2w.base import Go2WBase
from common.go2w.navigation import DT, Localization, SensorConfig, LocalModule, sensor_reading, wrap
from common.go2w.obstacle_navigation import Detour, CapabilityNavigator, capability_at
from common.go2w.sensory_interface import HeadingCues
from transient_persistent.heading import HeadingState, HeadingParameters

HERE = Path(__file__).parent


def calibration_command(t):
    if 1. <= t < 4.: return np.array([.65, 0.])
    if 6. <= t < 9.: return np.array([.45, .80])
    if 11. <= t < 14.: return np.array([.45, -.80])
    return np.zeros(2)


def calibrate(job):
    folder, efficiency, seed = job
    started = time.perf_counter()
    base = Go2WBase(); base.set_friction(.8); base.prepare(seed)
    base.model.actuator_gainprm[base.aids[12:], 0] *= efficiency
    localization = Localization(SensorConfig(), seed)
    pi = LocalModule('pi')
    log = {k: [] for k in ('time', 'pose', 'true_twist', 'command', 'desired', 'tilt', 'height')}
    for step in range(round(16./DT)):
        t = step*DT
        pose, gyro = sensor_reading(base)
        observed = localization.update(pose, gyro, step)
        desired = calibration_command(t)
        command = pi.update(desired, observed['twist']) if observed is not None else np.zeros(2)
        truth = base.measure()
        values = dict(time=t, pose=pose, true_twist=[truth['vx_mps'], truth['yaw_rate_rps']],
                      command=command, desired=desired, tilt=truth['tilt_rad'], height=truth['height_m'])
        for k, v in values.items(): log[k].append(v)
        base.step([command[0], 0., command[1]])
        if truth['height_m'] < .22 or truth['tilt_rad'] > .7: break
    a = {k: np.asarray(v) for k, v in log.items()}
    source = folder/f'gain{efficiency:g}_s{seed}.npz'
    np.savez_compressed(source, **a)
    row = dict(efficiency=efficiency, seed=seed, source=str(source),
        simulated_seconds=float(base.data.time), wall_seconds=time.perf_counter()-started,
        control_samples=len(a['time']), fallen=bool(a['height'].min() < .22 or a['tilt'].max() > .7))
    if not row['fallen']:
        t, v, w = a['time'], a['true_twist'][:, 0], a['true_twist'][:, 1]
        row['forward_mps'] = max(.03, float(np.quantile(v[(t >= 3) & (t < 4)], .1)))
        row['left_rps'] = max(.03, float(np.quantile(w[(t >= 8) & (t < 9)], .1)))
        row['right_rps'] = max(.03, float(np.quantile(-w[(t >= 13) & (t < 14)], .1)))
        start = round(4./DT)
        stopped = np.flatnonzero((t >= 4.) & (t < 6.) & (abs(v) < .05))
        last = int(stopped[0]) if len(stopped) else round(6./DT)-1
        distance = float(np.linalg.norm(np.diff(a['pose'][start:last+1, :2], axis=0), axis=1).sum())
        row['brake_distance_m'] = distance
        row['brake_mps2'] = float(max(.03, v[start]**2/(2*max(.01, distance))))
        # Time to 63% of the steady straight response; includes closed-loop lag.
        onset = np.flatnonzero((t >= 1.) & (t < 4.) & (v >= .63*row['forward_mps']))
        row['delay_s'] = float(t[onset[0]]-1.) if len(onset) else 3.
    save_json(source.with_suffix('.json'), row)
    print('calibrate', efficiency, seed, {k: round(row[k], 3) for k in ('forward_mps', 'left_rps', 'right_rps', 'brake_mps2', 'delay_s') if k in row}, flush=True)
    return row


def calibration_table(rows):
    if any(r['fallen'] for r in rows): raise RuntimeError('Capability calibration includes a fall; inspect before navigation.')
    keys = ('forward_mps', 'left_rps', 'right_rps', 'brake_mps2', 'delay_s')
    return [dict(efficiency=g, **{k: float(np.mean([r[k] for r in rows if r['efficiency'] == g])) for k in keys})
            for g in sorted({r['efficiency'] for r in rows})]


def protocol():
    def e(kind, onset, duration, value, source=0):
        return dict(kind=kind, onset=onset, duration=duration, value=value, source=source)
    development = [dict(name='clean', events=[]),
        dict(name='cue', events=[e('cue', 3., 7., .6)]),
        dict(name='drive', events=[e('drive', 3., 7., .15)]),
        dict(name='joint', events=[e('cue', 3., 7., .6), e('drive', 3., 7., .15)])]
    validation = [dict(name='mirror_clean', mirror=-1, scale=.95, events=[]),
        dict(name='mirror_cue', mirror=-1, scale=.95, events=[e('cue', 3.6, 8., -.5, 1)]),
        dict(name='mirror_drive', mirror=-1, scale=.95, events=[e('drive', 3.6, 8., .22)]),
        dict(name='mirror_joint', mirror=-1, scale=.95, events=[e('cue', 3.6, 8., -.5, 1), e('drive', 3.6, 8., .22)]),
        dict(name='swap_recovery', scale=1.05, events=[e('cue', 3., 5., .55), e('drive', 6., 9., .18), e('cue', 10., 5., -.55, 1)]),
        dict(name='correlated_boundary', events=[e('drift', 3., 12., .04), e('drive', 5., 8., .22)])]
    return dict(development=development, validation=validation, development_seeds=[1311], validation_seeds=[1321, 1322],
        methods=['ordinary', 'sense_truth', 'body_truth', 'both_truth', 'conservative'],
        task='Known static island detour and precise parking. Geometric path + capability speed/braking governor + existing terminal tracker/PI/policy. Not SLAM, perception or a novel global planner.',
        hypothesis='Current reliable sensing and current body response information improve safe arrival/efficiency beyond an ordinary conservative slowdown. This is a prerequisite, not evidence of selective adaptation or neural structure.',
        sensing='External position: 25 Hz, 40 ms latency, .002 m noise. Two landmark headings: 25 Hz, 40 ms latency, .03 rad noise. Gyro: 50 Hz, .008 rad/s noise. Same adaptive Kalman: Q=1e-6, reliability_tau=.3, inherited from prior time-scale diagnostic. No fresh estimator tuning.',
        oracle='sense_truth removes current sensor corruption at acquisition, keeping nominal noise/timestamps and restoring cue availability. body_truth reveals only current wheel efficiency to a shared measured response lookup. Both are diagnostic assistance, not deployable methods or mathematically optimal upper bounds. No future events.',
        physical='MuJoCo wheel motor force gain multiplied by efficiency. This is a motor-authority change, not a slip label. Ideal IMU/joints remain inside the shared pretrained policy. Physical contacts sampled every physics step; footprint safety margin evaluated at 50 Hz.',
        safety='Collision = any robot/obstacle penetrating contact. Safety violation = true conservative rectangle clearance < .05 m or tilt > .35 rad. Fall = height < .22 m or tilt > .7 rad.',
        success='Controller declares settled AND actual goal distance < .05 m, heading error < .10 rad, planar speed < .04 m/s, yaw rate < .08 rad/s continuously for .6 s. Safe success additionally requires no collision/safety violation. Deadline 45 s; failures count in every denominator.',
        fairness='All methods share map, geometric route, tracker, PI, policy, bounds and initialization. Ordinary/body oracle use identical heading filter. Conservative uses the ordinary estimate and .30 m/s cruise without fault attribution.',
        cost='Calibration and all pilot/development episodes counted. No neural gradient training. Existing external policy training cost unknown. Online estimator and navigation wall latency excludes physics, logs and low-level inference.',
        limitation='Only one maneuvering topology in the first gate; two alternative route decisions, active probing and independent body estimation are not implemented. Failure here cannot rule out every planner or task.',
        evaluation='Goal/safe success, physical collision and footprint violation, success-conditioned arrival time plus 45 s failure-penalized time, actual path length and straight-distance/length efficiency, estimate errors, source weight recovery, paired post-release command difference, worst task success. Mechanism terms not implemented are null rather than zero.')


def world_inputs(spec, t):
    offsets = np.zeros(2); efficiency = 1.; gyro_bias = 0.
    for event in spec['events']:
        if not event['onset'] <= t < event['onset']+event['duration']: continue
        if event['kind'] == 'cue': offsets[event['source']] += event['value']
        elif event['kind'] == 'drive': efficiency = min(efficiency, event['value'])
        elif event['kind'] == 'drift':
            offsets += event['value']*(t-event['onset']); gyro_bias += event['value']
    return offsets, efficiency, gyro_bias


def confirmation_protocol():
    """Fresh cases fixed after discovery of the common stop-contract mismatch."""
    def e(kind, onset, duration, value, source=0):
        return dict(kind=kind, onset=onset, duration=duration, value=value, source=source)
    return dict(seeds=[1331, 1332], tasks=[
        dict(name='new_mirror_clean', mirror=-1, scale=.9, events=[]),
        dict(name='new_mirror_cue', mirror=-1, scale=.9, events=[e('cue', 4., 7.5, -.55)]),
        dict(name='new_mirror_drive', mirror=-1, scale=.9, events=[e('drive', 4., 7.5, .25)]),
        dict(name='new_mirror_joint', mirror=-1, scale=.9, events=[e('cue', 4., 7.5, -.55), e('drive', 4., 7.5, .25)]),
        dict(name='new_swap_recovery', scale=1.1, events=[e('cue', 3.4, 4.7, .5), e('drive', 6.4, 9.2, .2), e('cue', 10.4, 5.2, -.5, 1)]),
        dict(name='new_correlated_boundary', events=[e('drift', 3.4, 12.5, .035), e('drive', 5.4, 8.5, .2)])],
        change='The old common tracker stopped after .4 s observed dwell while the evaluator required .6 s true dwell. Keep all earlier results as development/diagnostic, set shared observed dwell to .8 s, retain .6 s true evaluation. No truth-dependent stopping. New seeds, geometry/timing/amplitudes; no further speed or estimator selection.',
        safety='All thresholds, collision recording, action bounds and estimator information remain identical.')


class ContactObserver:
    """Evaluation-only event latch; never read by the navigator."""
    def __init__(self, base, names):
        self.ids = {base.model.geom(name).id for name in names}
        self.collided = False
        self.contact_steps = 0

    def __call__(self, base):
        contact = any((int(c.geom1) in self.ids or int(c.geom2) in self.ids) and c.dist <= 0.
                      for c in base.data.contact)
        self.collided |= contact
        self.contact_steps += int(contact)


def episode_metrics(a, path, contact, reported, elapsed):
    goal_error = np.linalg.norm(a['pose'][-1, :2]-path.goal[:2])
    goal_heading = abs(float(wrap(a['pose'][-1, 2]-path.goal[2])))
    length = float(np.linalg.norm(np.diff(a['pose'][:, :2], axis=0), axis=1).sum())
    violated = (a['clearance'] < .05) | (a['tilt'] > .35)
    completed = bool(reported and a['true_dwell_s'][-1] >= .6-1e-9)
    fallen = bool(a['height'].min() < .22 or a['tilt'].max() > .7)
    return dict(completed=completed, safe_completed=bool(completed and not contact.collided and not violated.any()),
        reported_complete=reported, collision=bool(contact.collided), collision_contact_seconds=contact.contact_steps*.001,
        safety_violation=bool(violated.any()), safety_violation_fraction=float(violated.mean()), fallen=fallen,
        elapsed_s=elapsed, arrival_s=elapsed if completed else None, penalized_time_s=elapsed if completed else 45.,
        path_length_m=length, path_efficiency=float(min(1., np.linalg.norm(path.goal[:2]-a['pose'][0, :2])/max(length, .001))) if completed else 0.,
        min_clearance_m=float(a['clearance'].min()), final_position_error_m=float(goal_error), final_heading_error_rad=goal_heading,
        heading_rmse_rad=float(np.sqrt(np.mean(a['heading_error']**2))),
        speed_rmse_mps=float(np.sqrt(np.mean(a['speed_error']**2))),
        max_tilt_rad=float(a['tilt'].max()), control_samples=len(a['time']),
        state_planner_mean_ms=float(a['latency_ms'].mean()), state_planner_p95_ms=float(np.quantile(a['latency_ms'], .95)),
        body_estimation_error=None, body_compensation_residue=None, correct_update_delay=None,
        active_information_gain=None, active_action_cost=None)


def navigate(job):
    folder, method, spec, seed, table, settings = job
    started = time.perf_counter()
    path = Detour(spec.get('mirror', 1), spec.get('scale', 1.))
    base = Go2WBase(obstacles=path.obstacles); base.set_friction(.8); base.prepare(seed)
    nominal_gain = base.model.actuator_gainprm[base.aids[12:], 0].copy()
    contact = ContactObserver(base, [o['name'] for o in path.obstacles])
    localization = Localization(SensorConfig(), seed)
    cues = HeadingCues(seed); rng = np.random.default_rng(seed+390031)
    estimator = HeadingState('adaptive', HeadingParameters(process_variance=1e-6, reliability_tau=.3))
    navigator = CapabilityNavigator(path, cruise=.30 if method == 'conservative' else settings['cruise'], safety_factor=settings['safety_factor'])
    pi = LocalModule('pi')
    log = {k: [] for k in ('time', 'pose', 'true_twist', 'heading', 'measured', 'weights', 'command', 'desired', 'planned_speed',
                          'efficiency', 'capability', 'clearance', 'tilt', 'height', 'index', 'terminal', 'true_dwell_s', 'latency_ms',
                          'heading_error', 'speed_error')}
    dwell = 0.; reported = False
    for step in range(round(45./DT)):
        t = step*DT
        offsets, efficiency, bias = world_inputs(spec, t)
        base.model.actuator_gainprm[base.aids[12:], 0] = nominal_gain*efficiency
        pose, gyro_true = sensor_reading(base)
        localized = localization.update(pose, gyro_true, step)
        sense_oracle = method in ('sense_truth', 'both_truth')
        packets = cues.sample(pose[2], step, offsets=np.zeros(2) if sense_oracle else offsets)
        gyro = gyro_true+(0. if sense_oracle else bias)+rng.normal(0., .008)
        tick = time.perf_counter()
        estimated = estimator.update(gyro, packets, step)
        if localized is None or estimated is None:
            base.step([0., 0., 0.], step_observer=contact); continue
        observed_pose = np.r_[localized['pose'][:2], estimated['heading']]
        forward = np.array([np.cos(estimated['heading']), np.sin(estimated['heading'])])
        measured = np.array([localization.velocity_world@forward, estimated['yaw_rate']])
        capability = capability_at(table, efficiency if method in ('body_truth', 'both_truth') else 1.)
        desired = navigator.command(observed_pose, measured, capability)
        command = pi.update(desired, measured)
        latency = 1000*(time.perf_counter()-tick)
        heading_error = float(wrap(estimated['heading']-pose[2]))
        true_v = float((base.data.xmat[base.base_id].reshape(3, 3).T@base.data.qvel[:3])[0])
        speed_error = measured[0]-true_v
        base.step([command[0], 0., command[1]], step_observer=contact)
        truth = base.measure()
        actual = np.array([truth['x_m'], truth['y_m'], truth['yaw_rad']])
        good = (np.linalg.norm(actual[:2]-path.goal[:2]) < .05 and abs(wrap(actual[2]-path.goal[2])) < .1
                and truth['speed_mps'] < .04 and abs(truth['yaw_rate_rps']) < .08)
        dwell = dwell+DT if good else 0.
        # Estimates are compared to the pre-action physical state they estimate.
        values = dict(time=t, pose=actual, true_twist=[truth['vx_mps'], truth['yaw_rate_rps']],
            heading=estimated['heading'], measured=measured, weights=estimated['weights'], command=command, desired=desired,
            planned_speed=navigator.last['planned_speed_mps'], efficiency=efficiency,
            capability=list(capability.values()), clearance=path.clearance(actual), tilt=truth['tilt_rad'], height=truth['height_m'],
            index=navigator.index, terminal=navigator.terminal, true_dwell_s=dwell, latency_ms=latency,
            heading_error=heading_error, speed_error=speed_error)
        for k, v in values.items(): log[k].append(v)
        if truth['height_m'] < .22 or truth['tilt_rad'] > .7: break
        if navigator.tracker.settled:
            reported = True
            # The deployed stop decision is sensor-only. Truth judges it afterward.
            break
    a = {k: np.asarray(v) for k, v in log.items()}
    source = folder/f"{method}_{spec['name']}_s{seed}.npz"
    np.savez_compressed(source, **a)
    row = dict(method=method, task=spec['name'], spec=spec, seed=seed, source=str(source), settings=settings,
        **episode_metrics(a, path, contact, reported, (step+1)*DT),
        observed_settle_s=navigator.tracker.terminal_parameters['settle_duration_s'],
        simulated_seconds=float(base.data.time), wall_seconds=time.perf_counter()-started,
        new_gradient_updates=0, external_pretraining_cost='unknown; unchanged shared policy')
    save_json(source.with_suffix('.json'), row)
    print(method, spec['name'], seed, 'goal', row['completed'], 'safe', row['safe_completed'],
          'contact', row['collision'], 'clearance', round(row['min_clearance_m'], 3), 'time', round(row['elapsed_s'], 2), flush=True)
    return row


def summarize(rows):
    result = []
    for method in dict.fromkeys(r['method'] for r in rows):
        group = [r for r in rows if r['method'] == method]
        successful = [r for r in group if r['completed']]
        cases = {task: [r for r in group if r['task'] == task] for task in dict.fromkeys(r['task'] for r in group)}
        result.append(dict(method=method, episodes=len(group),
            **{k: sum(r[k] for r in group) for k in ('completed', 'safe_completed', 'collision', 'safety_violation', 'fallen')},
            arrival_success_mean_s=float(np.mean([r['elapsed_s'] for r in successful])) if successful else None,
            safe_penalized_time_s=float(np.mean([r['elapsed_s'] if r['safe_completed'] else 45. for r in group])),
            worst_task_safe_success=min(sum(r['safe_completed'] for r in case)/len(case) for case in cases.values()),
            **{k: float(np.mean([r[k] for r in group])) for k in ('penalized_time_s', 'path_length_m', 'path_efficiency', 'heading_rmse_rad',
                'speed_rmse_mps', 'safety_violation_fraction', 'state_planner_mean_ms', 'state_planner_p95_ms')},
            min_clearance_m=min(r['min_clearance_m'] for r in group)))
    return result


def batch(folder, methods, tasks, seeds, table, settings, workers):
    folder.mkdir(exist_ok=False)
    save_json(folder/'protocol.json', dict(methods=methods, tasks=tasks, seeds=seeds, table=table, settings=settings))
    jobs = [(folder, m, spec, seed, table, settings) for m in methods for spec in tasks for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(navigate, jobs))
    save_json(folder/'episodes.json', rows); save_json(folder/'summary.json', summarize(rows))
    return rows


def recovery_diagnostics(rows):
    result = []
    for row in rows:
        with np.load(row['source']) as a:
            for event in row['spec']['events']:
                end = event['onset']+event['duration']+.04
                post = (a['time'] >= end) & (a['time'] < end+3.)
                if not post.any(): continue
                record = dict(method=row['method'], task=row['task'], seed=row['seed'], event=event,
                    observed_post_release_s=float(post.sum()*DT),
                    post_heading_rmse_rad=float(np.sqrt(np.mean(a['heading_error'][post]**2))),
                    post_pi_residual_l1=float(np.abs(a['command'][post]-a['desired'][post]).sum()*DT),
                    heading_recovery_s=None, recovery_censored=True)
                good = (abs(a['heading_error']) < .02) & (a['time'] >= end)
                run = 0
                for i in np.flatnonzero(a['time'] >= end):
                    run = run+1 if good[i] else 0
                    if run >= round(.5/DT):
                        record['heading_recovery_s'] = float(a['time'][i-run+1]-end)
                        record['recovery_censored'] = False
                        break
                if event['kind'] == 'cue':
                    source = event['source']
                    before = (a['time'] >= max(.04, event['onset']-1.)) & (a['time'] < event['onset'])
                    reference = float(a['weights'][before, source].mean())
                    record['pre_event_source_weight'] = reference
                    record['post_source_weight_deficit_s'] = float(np.maximum(0., reference-a['weights'][post, source]).sum()*DT)
                result.append(record)
    return result


def report(root, output=HERE):
    stages = {}; all_rows = []
    for name in ('calibrate', 'calibrate_deep', 'pilot', 'refine', 'validate', 'confirm'):
        file = root/name/'episodes.json'
        if not file.exists(): continue
        rows = json.loads(file.read_text(encoding='utf-8')); all_rows += rows
        stages[name] = dict(episodes=rows, summary=summarize(rows) if name not in ('calibrate', 'calibrate_deep') else None)
    validation = stages.get('confirm', stages.get('validate', {})).get('episodes', [])
    result = dict(protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8')), stages=stages,
        selected=json.loads((root/'selected.json').read_text(encoding='utf-8')),
        cost=dict(episodes=len(all_rows), simulated_seconds=sum(r['simulated_seconds'] for r in all_rows),
            episode_wall_seconds=sum(r['wall_seconds'] for r in all_rows), control_samples=sum(r['control_samples'] for r in all_rows),
            fallen=sum(r['fallen'] for r in all_rows), neural_gradient_updates=0, external_pretraining_cost='unknown'),
        recovery=recovery_diagnostics(validation),
        interpretation='Diagnostic information-value gate only. No independent body estimator, selective-update candidate, active probing or new biological mechanism evaluated. Recovery PI effort includes necessary tracking correction; source deficit is relative to pre-event weight, not a calibrated probability error. Small paired seeds are not significance evidence.')
    result['state_budget'] = dict(heading_estimator='2 heading/bias means + 2 source inconsistency states; 2x2 covariance; 10 gyro-integral timestamp entries and current integral',
        active_heading_tunable_parameters=2, new_online_body_states=0, capability_table_rows=3, capability_values_per_row=5,
        shared_speed_settings_searched=2, new_neural_candidate_parameters=0,
        storage_caveat='The reused HeadingState also allocates unused 32-unit ring arrays. Active state counts exclude fixed constants, common localization/tracker/PI state and pretrained policy. Not a total memory benchmark.')
    if (root/'confirm'/'protocol.json').exists():
        result['confirmation_protocol'] = json.loads((root/'confirmation_plan.json').read_text(encoding='utf-8'))
    # The original diagnostic batch predates the observed_settle_s field.
    if 'validate' in stages and any(r.get('observed_settle_s', .4) < .6 for r in stages['validate']['episodes']):
        result['pre_correction_status'] = 'pilot/refine/validate used .4 s observed stopping against .6 s true dwell; not valid evidence for information-value success comparisons. Original metrics retained. Current code uses .8 s observed stopping.'
    if (root/'calibration_reuse.json').exists():
        result['calibration_reuse'] = json.loads((root/'calibration_reuse.json').read_text(encoding='utf-8'))
    result['final_failure_diagnostics'] = []
    for row in validation:
        if row['safe_completed']: continue
        path = Detour(row['spec'].get('mirror', 1), row['spec'].get('scale', 1.))
        with np.load(row['source']) as a:
            result['final_failure_diagnostics'].append(dict(method=row['method'], task=row['task'], seed=row['seed'],
                completed=row['completed'], collision=row['collision'], final_path_index=int(a['index'][-1]),
                final_remaining_reference_m=float(path.arc[-1]-path.arc[int(a['index'][-1])]),
                terminal_active=bool(a['terminal'][-1]), true_dwell_s=float(a['true_dwell_s'][-1]),
                final_command=a['command'][-1].tolist(), final_true_twist=a['true_twist'][-1].tolist(),
                final_position_error_m=row['final_position_error_m']))
    result['paired_task_costs'] = []
    for row in validation:
        if not row['spec']['events']: continue
        clean = next((r for r in validation if r['method'] == row['method'] and r['seed'] == row['seed']
                      and not r['spec']['events'] and r['spec'].get('mirror', 1) == row['spec'].get('mirror', 1)
                      and r['spec'].get('scale', 1.) == row['spec'].get('scale', 1.)), None)
        if clean is not None:
            result['paired_task_costs'].append(dict(method=row['method'], task=row['task'], seed=row['seed'],
                added_penalized_time_s=row['penalized_time_s']-clean['penalized_time_s'],
                added_path_length_m=row['path_length_m']-clean['path_length_m']))
    save_json(output/'fusion_results.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    points = summarize(validation)
    labels = [p['method'].replace('_', '\n') for p in points]
    axes[0].bar(labels, [p['safe_completed']/p['episodes'] for p in points]); axes[0].set(ylabel='Safe goal success', ylim=(0, 1.05))
    axes[1].bar(labels, [p['safe_penalized_time_s'] for p in points]); axes[1].set(ylabel='Time; unsafe/failure = 45 s')
    for row in validation:
        if row['seed'] != min(r['seed'] for r in validation) or 'correlated_boundary' not in row['task']: continue
        with np.load(row['source']) as a: axes[2].plot(a['pose'][:, 0], a['pose'][:, 1], label=row['method'])
    path = Detour()
    for poly in path.polygons: axes[2].fill(poly[:, 0], poly[:, 1], color='0.7')
    axes[2].plot(*path.goal[:2], '*', color='black'); axes[2].set_aspect('equal'); axes[2].set(title='Correlated drift boundary', xlabel='x (m)', ylabel='y (m)')
    axes[2].legend(loc='lower center', bbox_to_anchor=(.5, 1.28), ncol=3, fontsize=7)
    for ax in axes: ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'fusion_comparison.png', dpi=150); plt.close(fig)
    print(json.dumps(dict(cost=result['cost'], validation=points), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('calibrate', 'calibrate_deep', 'pilot', 'refine', 'validate', 'assess', 'confirm', 'report', 'reproduce'), required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'reproduce':
        evidence = json.loads((HERE/'fusion_results.json').read_text(encoding='utf-8'))
        table = calibration_table(evidence['stages']['calibrate']['episodes'])
        confirm = evidence['confirmation_protocol']
        save_json(args.root/'protocol.json', evidence['protocol'])
        save_json(args.root/'selected.json', evidence['selected'])
        save_json(args.root/'capabilities.json', table)
        save_json(args.root/'confirmation_plan.json', confirm)
        save_json(args.root/'calibration_reuse.json', dict(source='channel_competition/fusion_results.json',
            reused_calibration_episodes=len(evidence['stages']['calibrate']['episodes']),
            cost_note='Reused calibration is not counted as newly executed episodes. Historical development and failed calibration costs remain in the source evidence.'))
        batch(args.root/'confirm', evidence['protocol']['methods'], confirm['tasks'], confirm['seeds'], table,
              evidence['selected']['settings'], args.workers)
        report(args.root, output=args.root)
        return
    if args.stage == 'report': report(args.root); return
    if args.stage not in ('calibrate', 'calibrate_deep'):
        p = protocol()
        if args.stage == 'pilot': save_json(args.root/'protocol.json', p)
        else: p = json.loads((args.root/'protocol.json').read_text(encoding='utf-8'))
        table = json.loads((args.root/'capabilities.json').read_text(encoding='utf-8'))
        if args.stage == 'confirm':
            confirm = confirmation_protocol()
            save_json(args.root/'confirmation_plan.json', confirm)
            chosen = json.loads((args.root/'selected.json').read_text(encoding='utf-8'))['settings']
            batch(args.root/'confirm', p['methods'], confirm['tasks'], confirm['seeds'], table, chosen, args.workers)
            report(args.root)
            return
        if args.stage == 'pilot':
            batch(args.root/'pilot', p['methods'], p['development'], p['development_seeds'], table, dict(cruise=.6, safety_factor=.85), args.workers)
        if args.stage in ('refine', 'assess'):
            # Ordinary-only selection; truth-assisted performance cannot select parameters.
            refined = dict(cruise=.7, safety_factor=1.)
            rows = batch(args.root/'refine', p['methods'], p['development'], p['development_seeds'], table, refined, args.workers)
            previous = json.loads((args.root/'pilot'/'episodes.json').read_text(encoding='utf-8'))
            score = lambda data: (-sum(r['safe_completed'] for r in data if r['method'] == 'ordinary'),
                                  sum(r['penalized_time_s'] for r in data if r['method'] == 'ordinary'))
            chosen = refined if score(rows) < score(previous) else dict(cruise=.6, safety_factor=.85)
            save_json(args.root/'selected.json', dict(settings=chosen,
                rationale='After the initial gate, test one less conservative shared envelope on the same four development tasks. Choose ordinary safe-success count, then penalized time. No validation or oracle selection.',
                evaluated_settings=[dict(cruise=.6, safety_factor=.85), refined]))
        if args.stage in ('validate', 'assess'):
            chosen = json.loads((args.root/'selected.json').read_text(encoding='utf-8'))['settings']
            batch(args.root/'validate', p['methods'], p['validation'], p['validation_seeds'], table, chosen, args.workers)
        if args.stage == 'assess': report(args.root)
        return
    folder = args.root/args.stage; folder.mkdir(exist_ok=False)
    efficiencies = (1., .4, .15) if args.stage == 'calibrate' else (.06, .03)
    jobs = [(folder, g, s) for g in efficiencies for s in (1301, 1302)]
    save_json(folder/'protocol.json', dict(efficiencies=efficiencies, seeds=[1301, 1302],
        command='16 s: stand; straight .65 m/s; brake; .45 m/s + .8 rad/s; brake; opposite turn; brake.',
        purpose='Shared physical response calibration; not validation. Wheel force multiplier does not imply equal body response.',
        costs='Includes initialization, failure and every calibration episode; no gradient training.'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(calibrate, jobs))
    save_json(folder/'episodes.json', rows)
    if args.stage == 'calibrate_deep':
        rows += json.loads((args.root/'calibrate'/'episodes.json').read_text(encoding='utf-8'))
    save_json(args.root/'capabilities.json', calibration_table(rows))


if __name__ == '__main__': main()
