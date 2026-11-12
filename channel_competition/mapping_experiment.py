"""Plastic sensory mapping: mechanism assays and shared MuJoCo navigation.

Each stage writes its protocol before execution, refuses an existing output
directory, and keeps every episode. Model-only assays are not robot episodes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np

from common.experiment import save_json
from common.go2w.base import Go2WBase
from common.go2w.navigation import DT, Localization, SensorConfig, LocalModule, sensor_reading, wrap
from common.go2w.landmark_sensing import LandmarkBearings
from common.go2w.obstacle_navigation import Detour, CapabilityNavigator, capability_at
from transient_persistent.sensory_mapping import METHODS, make_mapper, RingMappingParameters, MappingEKFParameters
from channel_competition.fusion_experiment import ContactObserver, episode_metrics, summarize
from channel_competition.joint_experiment import episode_rate_intervals, paired_safety_efficiency

HERE = Path(__file__).parent
NAV_METHODS = ('gyro_only', 'mapping_ekf', 'ring_static', 'plastic_ring', 'retained_ring')


def parameters(method, learning_rate=.34):
    if method == 'gyro_only': return {}
    if method == 'mapping_ekf':
        return asdict(MappingEKFParameters())
    # Source dynamics/learning retained; velocity gain calibrated in a dark
    # model assay, cue amplitude reduced for robot-time novice acquisition.
    return asdict(RingMappingParameters(velocity_scale=3.84, cue_amplitude=1., learning_rate=learning_rate))


def landmarks(distance=80., rotation=0.):
    return {name: distance*np.array([np.cos(angle+rotation), np.sin(angle+rotation)])
            for name, angle in (('tag17', .8), ('tag42', -1.1))}


def numerics(root):
    """Reproduce the bounded development checks used before mechanism()."""
    folder = root/'numerics'; folder.mkdir(parents=True, exist_ok=False)
    jobs = [dict(kind='dark', velocity=v, velocity_scale=g, cue_amplitude=2.124, learning_rate=.34)
            for g in (3.64, 3.84) for v in (.1, .4, .8)]
    jobs += [dict(kind='learning', velocity=.6, velocity_scale=3.84, cue_amplitude=a, learning_rate=lr)
             for a in (.5, 1., 2.124) for lr in (.034, .34, 3.4)]
    save_json(folder/'protocol.json', dict(jobs=jobs, duration_s=30., stage='model development',
        selection='Inspect dark transport scale and novice mapping interference, not robot performance. Choose velocity_scale=3.84, cue_amplitude=1; carry .034 and .34 learning rates into the separate recurrence assay.'))
    rows = []
    for n, job in enumerate(jobs):
        started = time.perf_counter()
        config = asdict(RingMappingParameters(**{k: v for k, v in job.items() if k not in ('kind', 'velocity')}))
        estimator = make_mapper('plastic_ring', config)
        trace = []
        for step in range(1500):
            t = step*DT; theta = float(wrap(job['velocity']*t))
            observations = [] if job['kind'] == 'dark' else [dict(identity='tag17', bearing=float(wrap(.8-theta)))]
            packets = [dict(step=step, observations=observations)] if step%2 == 0 else []
            estimate = estimator.update(job['velocity'], packets, step)
            trace.append([t, theta, estimate['heading'], wrap(estimate['heading']-theta), estimator.activity.sum()])
        a = np.asarray(trace)
        np.savez_compressed(folder/f'case{n:02d}.npz', trace=a)
        rows.append(dict(**job, rmse_rad=float(np.sqrt(np.mean(a[:, 3]**2))),
            final_error_rad=float(a[-1, 3]), wall_seconds=time.perf_counter()-started, samples=len(a), model_seconds=30.))
    save_json(folder/'results.json', rows)


def mechanism_sequence(task, t):
    if t < 25.: visible = ['tag17']
    elif t < 35.: visible = ['tag17', 'tag42']
    elif t < 65.: visible = ['tag42']
    else: visible = ['tag17', 'tag42']
    shift = .45 if task == 'remap' and 45. <= t < 75. else 0.
    return visible, shift


def mechanism_episode(folder, method, task, seed, config):
    started = time.perf_counter()
    estimator, sensor = make_mapper(method, config), LandmarkBearings(seed)
    rng = np.random.default_rng(seed+390031)
    theta = 0.; previous_velocity = 0.; trace = []; snapshot = None
    points = landmarks()
    for step in range(round(90./DT)):
        t = step*DT
        theta = float(wrap(theta+previous_velocity*DT))
        # Nonuniform rotation covers the whole circle, including both signs.
        velocity = .7*np.sin(.23*t)+.25
        visible, shift = mechanism_sequence(task, t)
        current = {name: xy.copy() for name, xy in points.items()}
        angle = -1.1+shift
        current['tag42'] = 80.*np.array([np.cos(angle), np.sin(angle)])
        packets = sensor.sample(np.array([0., 0., theta]), step, current, visible)
        gyro = velocity+.006+rng.normal(0., .008)
        tick = time.perf_counter()
        estimate = estimator.update(gyro, packets, step)
        latency = 1000*(time.perf_counter()-tick)
        memory = estimator.weights.get('tag17') if hasattr(estimator, 'weights') else estimator.x[2:3]
        if step == round(35.04/DT): snapshot = memory.copy()
        change = float(np.linalg.norm(memory-snapshot)) if snapshot is not None else 0.
        phase = float(wrap(theta-.8))
        has_map = 'tag17' in (estimator.weights if hasattr(estimator, 'weights') else estimator.indices)
        predicted = estimator.predict_from_cue('tag17', phase)[0] if has_map else None
        map_error = wrap(predicted-theta) if predicted is not None else np.nan
        trace.append([t, theta, estimate['heading'], wrap(estimate['heading']-theta),
                      map_error, change, latency, estimate['visible']])
        previous_velocity = velocity
    a = np.asarray(trace)
    source = folder/f'{method}_{task}_lr{config.get("learning_rate", 0.):g}_s{seed}.npz'
    memory = ({'map_'+key: value for key, value in estimator.weights.items()} if hasattr(estimator, 'weights')
              else dict(state=estimator.x, covariance=estimator.covariance))
    np.savez_compressed(source, trace=a, **memory)
    row = dict(method=method, task=task, seed=seed, config=config, source=str(source),
        model_seconds=90., samples=len(a), wall_seconds=time.perf_counter()-started,
        heading_rmse_rad=float(np.sqrt(np.mean(a[:, 3]**2))),
        return_heading_rmse_rad=float(np.sqrt(np.mean(a[(a[:, 0]>=65)&(a[:, 0]<70), 3]**2))),
        absent_memory_change=float(a[round(65./DT)-1, 5]),
        final_map_rmse_rad=float(np.sqrt(np.mean(a[a[:, 0]>=80, 4]**2))),
        mean_latency_ms=float(a[:, 6].mean()), budget=estimator.budget())
    save_json(source.with_suffix('.json'), row)
    print('mechanism', method, task, config.get('learning_rate'), seed,
          'heading', round(row['heading_rmse_rad'], 3), 'return', round(row['return_heading_rmse_rad'], 3), flush=True)
    return row


def mechanism(root):
    folder = root/'mechanism'; folder.mkdir(parents=True, exist_ok=False)
    jobs = [(m, task, seed, parameters(m, rate)) for m in METHODS
            for rate in ((.34,) if m == 'mapping_ekf' else (.034, .34))
            for task in ('revisit', 'remap') for seed in (16101,)]
    save_json(folder/'protocol.json', dict(jobs=jobs, duration_s=90., stage='development',
        selection='Choose one shared ring learning rate by lower mean heading RMSE across both tasks and both ring variants; do not select retention separately. This is model development, not navigation evidence.',
        observations='Same noisy identity-bearing packets with 40 ms delay and measured gyro, known heading at launch only.',
        boundary='Rotational synthetic assay, no translation, no physics or body state. Change schedule exists only in observation generation and evaluation.'))
    rows = [mechanism_episode(folder, *job) for job in jobs]
    save_json(folder/'episodes.json', rows)
    scores = {rate: float(np.mean([r['heading_rmse_rad'] for r in rows if r['config'].get('learning_rate') == rate]))
              for rate in (.034, .34)}
    selected_rate = min(scores, key=scores.get)
    shared = json.loads((HERE/'joint_results.json').read_text(encoding='utf-8'))['plan']['settings']
    save_json(root/'selected.json', dict(parameters={m: parameters(m, selected_rate) for m in NAV_METHODS},
        learning_rate_scores=scores, selection='Predeclared model development heading RMSE rule; no physics outcome used.',
        navigator=shared))


def visibility(spec, pose):
    if spec['name'] == 'clean': return ['tag17', 'tag42']
    x = pose[0]/spec.get('scale', 1.)
    if x < 1.8: return ['tag17']
    if x < 2.8: return ['tag17', 'tag42']
    if x < 5.8: return ['tag42']
    return ['tag17', 'tag42']


def cue_offsets(events, acquisition_time, position=None, scale=1.):
    """Environment/evaluation only: detector offsets, never cause labels in packets."""
    offsets = {}
    for event in events:
        coordinate = position[0]/scale if event.get('coordinate') == 'route_x' else acquisition_time
        if event['start'] <= coordinate < event['end']:
            identity = event['identity']
            offsets[identity] = offsets.get(identity, 0.)+event['offset']
    return offsets


def navigate(job, options=None):
    folder, method, spec, seed, table, config, nav_config = job
    options = options or {}
    label = options.get('label', method)
    started = time.perf_counter()
    path = Detour(spec.get('mirror', 1), spec.get('scale', 1.))
    base = Go2WBase(obstacles=path.obstacles); base.set_friction(.8); base.prepare(seed)
    gains = base.model.actuator_gainprm[base.aids[12:], 0].copy()
    contact = ContactObserver(base, [o['name'] for o in path.obstacles])
    localization = Localization(SensorConfig(), seed)
    if method.startswith('registered_'):
        from transient_persistent.registered_mapping import make_registered
        estimator = make_registered(method, config)
    else:
        estimator = make_mapper(method, config)
    sensor = LandmarkBearings(seed)
    points = landmarks(spec.get('landmark_distance', 80.), spec.get('landmark_rotation', 0.))
    rng = np.random.default_rng(seed+390031)
    navigator, pi = CapabilityNavigator(path, **nav_config), LocalModule('pi')
    motion = completion = None
    if options.get('course') is not None:
        from transient_persistent.motion_heading import MotionHeading, CourseParameters
        motion = MotionHeading(CourseParameters(**options['course']))
    if options.get('completion') is not None:
        from common.go2w.completion import ObservedCompletion, CompletionParameters
        completion = ObservedCompletion(CompletionParameters(**options['completion']))
    # Existing nominal calibration only. No current physical gain is read by
    # this planner; response-memory adaptation is not asserted in this stage.
    capability = capability_at(table, 1.)
    keys = ('time', 'pose', 'true_twist', 'heading', 'measured', 'command', 'desired',
            'clearance', 'tilt', 'height', 'true_dwell_s', 'latency_ms', 'heading_error', 'speed_error',
            'visible', 'efficiency', 'planned_speed', 'bias', 'mapping_error', 'activity')
    if method.startswith('registered_'):
        keys += ('mapping_accepted', 'mapping_created', 'mapping_retrieved', 'mapping_rejected', 'heading_variance')
    elif options:
        keys += ('heading_variance',)
    if options:
        keys += ('course_used', 'course_heading', 'observed_dwell_s', 'heading_bound_rad')
    if options.get('recall_diagnostics'):
        keys += ('cue_offsets', 'active_contexts', 'contrast_conflicts', 'familiar_decisions')
    log = {k: [] for k in keys}
    sensor_log = []
    video_qpos, video_time = [], []
    command = np.zeros(2)
    reported = False; dwell = 0.
    for step in range(round(45./DT)):
        t = step*DT
        pose, gyro_true = sensor_reading(base)
        x = pose[0]/spec.get('scale', 1.)
        efficiency = spec.get('drive_gain', 1.) if 2.8 <= x < 5.8 else 1.
        base.model.actuator_gainprm[base.aids[12:], 0] = gains*efficiency
        localized = localization.update(pose, gyro_true, step)
        offsets = cue_offsets(spec.get('cue_events', []), t, pose[:2], spec.get('scale', 1.))
        packets = sensor.sample(pose, step, points, visibility(spec, pose), offsets)
        gyro = gyro_true+spec.get('gyro_bias', .006)+rng.normal(0., .008)
        frame = packets[-1] if packets else None
        bearings = {o['identity']: o['bearing'] for o in frame['observations']} if frame else {}
        sensor_log.append([step, gyro, frame['step'] if frame else -1,
            bearings.get('tag17', np.nan), bearings.get('tag42', np.nan),
            *(localized['pose'][:2] if localized is not None else [np.nan, np.nan]),
            *localization.velocity_world])
        tick = time.perf_counter()
        if method.startswith('registered_'):
            estimate = estimator.update(gyro, packets, step,
                position=localized['pose'][:2] if localized is not None else None,
                velocity=localization.velocity_world)
        else:
            estimate = estimator.update(gyro, packets, step)
        motion_info = dict(course_used=False, course_heading=np.nan)
        if motion is not None:
            motion_info = motion.update(estimator, gyro,
                localized['pose'][:2] if localized is not None else None, command, step)
            estimate.update(heading=estimator.heading, bias=float(estimator.x[1]),
                            yaw_rate=float(gyro-estimator.x[1]))
        if localized is None:
            base.step([0., 0., 0.], step_observer=contact); continue
        # Localization's simulated yaw is deliberately not used. The public
        # pose assumption here supplies external XY only, to every method.
        observed = np.r_[localized['pose'][:2], estimate['heading']]
        forward = np.array([np.cos(estimate['heading']), np.sin(estimate['heading'])])
        measured = np.array([localization.velocity_world@forward, estimate['yaw_rate']])
        desired = navigator.command(observed, measured, capability)
        settled = (completion.update(observed, localization.velocity_world, estimate['yaw_rate'],
                   estimator.covariance[0, 0], path.goal, navigator.terminal)
                   if completion is not None else navigator.tracker.settled)
        command = pi.update(desired, measured)
        latency = 1000*(time.perf_counter()-tick)
        error = float(wrap(estimate['heading']-pose[2]))
        true_v = float((base.data.xmat[base.base_id].reshape(3, 3).T@base.data.qvel[:3])[0])
        # Evaluation-only query of learned mapping; never feeds control.
        errors = []
        bank = estimator.weights if hasattr(estimator, 'weights') else estimator.indices
        for identity in bank:
            delta = points[identity]-pose[:2]
            phase = wrap(pose[2]-np.arctan2(delta[1], delta[0]))
            decoded = (estimator.predict_from_cue(identity, phase, pose[:2])[0]
                       if method.startswith('registered_') else estimator.predict_from_cue(identity, phase)[0])
            errors.append(float(wrap(decoded-pose[2])) if decoded is not None else np.nan)
        base.step([command[0], 0., command[1]], step_observer=contact)
        if options.get('record_video') and (step % 2 == 0 or settled):
            video_qpos.append(base.data.qpos.copy()); video_time.append((step+1)*DT)
        truth = base.measure()
        actual = np.array([truth['x_m'], truth['y_m'], truth['yaw_rad']])
        good = (np.linalg.norm(actual[:2]-path.goal[:2]) < .05 and abs(wrap(actual[2]-path.goal[2])) < .1
                and truth['speed_mps'] < .04 and abs(truth['yaw_rate_rps']) < .08)
        dwell = dwell+DT if good else 0.
        values = dict(time=t, pose=actual, true_twist=[truth['vx_mps'], truth['yaw_rate_rps']],
            heading=estimate['heading'], measured=measured, command=command, desired=desired,
            clearance=path.clearance(actual), tilt=truth['tilt_rad'], height=truth['height_m'],
            true_dwell_s=dwell, latency_ms=latency, heading_error=error, speed_error=measured[0]-true_v,
            visible=estimate['visible'], efficiency=efficiency, planned_speed=navigator.last['planned_speed_mps'],
            bias=estimate['bias'], mapping_error=errors, activity=estimate['activity'])
        # Fixed two-ID evaluation columns, with NaN only inside raw numeric
        # traces before first observation; summary JSON never includes NaN.
        values['mapping_error'] = errors+[float('nan')]*(2-len(errors))
        if method.startswith('registered_'):
            values.update({'mapping_'+key: estimate[key] for key in ('accepted', 'created', 'retrieved', 'rejected')})
            values['heading_variance'] = estimator.covariance[0, 0]
        if options:
            values.update(motion_info, heading_variance=estimator.covariance[0, 0],
                **(completion.last if completion is not None else dict(
                    observed_dwell_s=navigator.tracker.good_duration,
                    heading_bound_rad=abs(wrap(observed[2]-path.goal[2])))))
        if options.get('recall_diagnostics'):
            values.update(cue_offsets=[offsets.get(identity, 0.) for identity in ('tag17', 'tag42')],
                active_contexts=[next((entry['memory_id'] for entry in estimator.memories.get(identity, [])
                    if entry is estimator.last_active.get(identity) and entry.get('last_used_step') == step), -1)
                    for identity in ('tag17', 'tag42')],
                contrast_conflicts=estimator.last.get('contrast_conflicts', 0),
                familiar_decisions=estimator.last.get('familiar_decisions', 0))
        for key in keys: log[key].append(values[key])
        if truth['height_m'] < .22 or truth['tilt_rad'] > .7: break
        if settled:
            reported = True; break
    a = {k: np.asarray(v) for k, v in log.items()}
    source = folder/f'{label}_{spec["name"]}_s{seed}.npz'
    memory = (estimator.snapshot() if hasattr(estimator, 'snapshot') else
              {'map_'+key: value for key, value in estimator.weights.items()} if hasattr(estimator, 'weights')
              else dict(state=estimator.x, covariance=estimator.covariance))
    np.savez_compressed(source, **a, **memory, sensor_replay=np.asarray(sensor_log),
                        video_qpos=np.asarray(video_qpos), video_time=np.asarray(video_time))
    row = dict(method=label, task=spec['name'], spec=spec, seed=seed, config=config, source=str(source),
        **episode_metrics(a, path, contact, reported, (step+1)*DT),
        simulated_seconds=float(base.data.time), wall_seconds=time.perf_counter()-started,
        budget=estimator.budget(), gradient_updates=0, body_memory_implemented=False,
        extra_control_l1=float(np.abs(a['command']-a['desired']).sum()*DT),
        extra_control_interpretation='PI correction includes necessary tracking; not identified erroneous compensation.')
    if method.startswith('registered_'): row['estimator_diagnostics'] = estimator.last
    if options:
        row.update(estimator_family=method, options=options,
            course_budget=motion.budget() if motion is not None else None,
            final_observed_dwell_s=values['observed_dwell_s'],
            final_heading_bound_rad=values['heading_bound_rad'],
            false_completion=bool(reported and not row['completed']),
            video_frames=len(video_qpos))
    save_json(source.with_suffix('.json'), row)
    print(label, spec['name'], seed, 'safe', row['safe_completed'], 'collision', row['collision'],
          'heading', round(row['heading_rmse_rad'], 3), 'time', row['elapsed_s'], flush=True)
    return row


def physics(root, stage, workers):
    selected = json.loads((root/'selected.json').read_text(encoding='utf-8'))
    # Ablations reuse the chosen source-rule parameters; they receive no
    # separate search. This also reads the original three-method pilot plan.
    selected['parameters']['gyro_only'] = {}
    selected['parameters']['ring_static'] = selected['parameters']['plastic_ring'].copy()
    table = json.loads((HERE/'joint_results.json').read_text(encoding='utf-8'))['plan']['table']
    if stage == 'pilot':
        seeds = [16201]
        tasks = [dict(name='clean'), dict(name='revisit'), dict(name='revisit_drive', drive_gain=.3)]
    elif stage == 'validate':
        seeds = [16301, 16302, 16303]
        tasks = [dict(name='new_mirror', mirror=-1, scale=.95, landmark_distance=110., landmark_rotation=.3),
                 dict(name='new_drive', scale=1.05, drive_gain=.4, landmark_distance=70., landmark_rotation=-.4),
                 dict(name='near_cue_boundary', mirror=-1, landmark_distance=15., landmark_rotation=.5)]
    else:
        # After examining validation, change only landmark distance relative
        # to near_cue_boundary. Same seeds are deliberate paired development.
        seeds = [16301, 16302, 16303]
        tasks = [dict(name='parallax_far', mirror=-1, landmark_distance=110., landmark_rotation=.5)]
    folder = root/stage; folder.mkdir(exist_ok=False)
    methods = NAV_METHODS if stage == 'validate' else METHODS
    plan = dict(methods=methods, seeds=seeds, tasks=tasks, selected=selected, table=table,
        stage=stage, information='Known launch heading zero; observed XY, gyro, identity, bearing, packet timestamps. No world landmark coordinates, heading angle measurements, cause labels or body truth in estimator/planner.',
        task='Finite-distance analytic landmarks with spatial visibility A -> A+B -> B -> A+B. No camera rendering, SLAM or full return patrol. Near-cue case tests unmodeled parallax.',
        body='Physical wheel actuator gain .3/.4 within a spatial interval; not a traction/slip label. Shared nominal capability planner. No new body memory.',
        safety='Existing true pose/dwell, 1 kHz physical contact, 50 Hz footprint margin; same 45 s deadline and ordinary controller.',
        fixed='All parameters fixed before stage; online synapse/EKF updates allowed. Every case retained, including near-cue failures.',
        limitations='Mapping EKF is an ordinary same-input baseline, not an exhaustive SLAM/context-inference comparison. Identity banks do not solve ambiguous identity or context inference. Different capacities disclosed.')
    if stage == 'parallax':
        plan['stage'] = 'post-validation paired development diagnostic, not independent validation'
        plan['question'] = 'Does changing only the landmark range remove the failure seen at 15 m? No algorithm tuning.'
    plan['sensor_replay_columns'] = ['step', 'measured_gyro', 'cue_acquisition_step_or_minus_one',
        'bearing_tag17_or_nan', 'bearing_tag42_or_nan', 'observed_x', 'observed_y', 'observed_vx_world', 'observed_vy_world']
    save_json(folder/'protocol.json', plan)
    jobs = [(folder, m, spec, seed, table, selected['parameters'][m], selected['navigator'])
            for m in methods for spec in tasks for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(navigate, jobs))
    save_json(folder/'episodes.json', rows); save_json(folder/'summary.json', mapping_summary(rows))


def mapping_summary(rows):
    summaries = summarize(rows)
    for entry in summaries:
        group = [r for r in rows if r['method'] == entry['method']]
        safe = [r for r in group if r['safe_completed']]
        entry['safe_conditioned_path_efficiency'] = float(np.mean([r['path_efficiency'] for r in safe])) if safe else None
        entry['false_completion_reports'] = sum(r['reported_complete'] and not r['completed'] for r in group)
        entry['path_efficiency_note'] = 'Inherited path_efficiency is success-weighted; safe_conditioned_path_efficiency separates route efficiency from failure rate.'
    return summaries


def report(root):
    stages = {}
    for stage in ('mechanism', 'pilot', 'validate', 'parallax'):
        file = root/stage/'episodes.json'
        if file.exists(): stages[stage] = json.loads(file.read_text(encoding='utf-8'))
    physics_rows = stages.get('pilot', [])+stages.get('validate', [])+stages.get('parallax', [])
    model_rows = stages.get('mechanism', [])
    numerics = root/'numerics'/'results.json'
    numerical_rows = json.loads(numerics.read_text(encoding='utf-8')) if numerics.exists() else []
    validation = stages.get('validate', [])
    result = dict(selected=json.loads((root/'selected.json').read_text(encoding='utf-8')),
        stages=stages, numerical_development=numerical_rows,
        validation_summary=mapping_summary(validation) if validation else [],
        validation_by_task={task: mapping_summary([r for r in validation if r['task'] == task])
                            for task in dict.fromkeys(r['task'] for r in validation)},
        rate_intervals=episode_rate_intervals(validation) if validation else [],
        paired=[paired_safety_efficiency(validation, m, 'mapping_ekf') for m in NAV_METHODS if m != 'mapping_ekf'] if validation else [],
        cost=dict(new_physical_episodes=len(physics_rows),
            physical_simulated_seconds=sum(r['simulated_seconds'] for r in physics_rows),
            physical_control_samples=sum(r['control_samples'] for r in physics_rows),
            episode_wall_seconds=sum(r['wall_seconds'] for r in physics_rows),
            saved_model_only_sequences=len(model_rows)+len(numerical_rows),
            saved_model_seconds=sum(r['model_seconds'] for r in model_rows+numerical_rows),
            saved_model_samples=sum(r['samples'] for r in model_rows+numerical_rows),
            model_wall_seconds=sum(r['wall_seconds'] for r in model_rows+numerical_rows),
            initial_unsaved_sanity_sequences=4, initial_unsaved_model_seconds=200., initial_unsaved_samples=10000,
            initial_unsaved_note='Three noiseless 60 s constant-turn mapping checks and one 20 s dark check, before saved numerical development. Console-only, not validation.',
            new_physical_calibration_episodes=0, reused_calibration_episodes=6, new_gradient_updates=0,
            external_policy_parameters=195984, external_policy_training_cost='unknown', monetary_cost='not measured'),
        scope='Reduced source-based inhibitory plastic ring + explicitly engineered inactive-map retention. No actual MaleCNS synaptic matrix or new body response memory. Simulation only; no novelty/performance superiority asserted.')
    result['exploratory_trace_diagnostics'] = trace_diagnostics(validation+stages.get('parallax', []))
    result['mechanism_metric_boundary'] = ('absent_memory_change is within-method parameter displacement: '
        'Frobenius norm of ring synapses versus radians for an EKF offset. These are not comparable units '
        'or evidence of erroneous learning. EKF cross-covariance can legitimately move an unseen mean. '
        'The 5 s return heading RMSE is comparable. Undefined unlearned map directions are excluded from claims.')
    check = root/'parallax'/'replay_check.json'
    result['input_replay_check'] = json.loads(check.read_text(encoding='utf-8')) if check.exists() else None
    if result['input_replay_check']:
        checks = result['input_replay_check']['checks']
        result['cost']['offline_replayed_samples'] = sum(c['samples'] for c in checks)
        result['cost']['offline_replay_wall_seconds'] = sum(c['wall_seconds'] for c in checks)
    save_json(root/'mapping_results.json', result)
    print(json.dumps(dict(summary=result['validation_summary'], cost=result['cost']), ensure_ascii=False, indent=2))


def trace_diagnostics(rows):
    """Post-hoc explanatory quantities; not retrospective selection metrics."""
    records = []
    for row in rows:
        with np.load(row['source']) as a:
            points = landmarks(row['spec'].get('landmark_distance', 80.), row['spec'].get('landmark_rotation', 0.))
            azimuth_range = {}
            for identity, xy in points.items():
                delta = xy-a['pose'][:, :2]
                angle = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
                azimuth_range[identity] = float(np.ptp(angle))
            # A's spatial return happens at the same declared gate, not at a
            # fixed event duration. This information stays in evaluation.
            returned = np.flatnonzero(a['pose'][:, 0]/row['spec'].get('scale', 1.) >= 5.8)
            post = None
            if len(returned):
                start = a['time'][returned[0]]+.04
                mask = (a['time'] >= start) & (a['time'] < start+3.)
                if mask.any():
                    post = dict(return_time_s=float(start), observed_seconds=float(mask.sum()*DT),
                        heading_rmse_rad=float(np.sqrt(np.mean(a['heading_error'][mask]**2))),
                        pi_correction_l1=float(np.abs(a['command'][mask]-a['desired'][mask]).sum()*DT))
            records.append(dict(method=row['method'], task=row['task'], seed=row['seed'],
                completed=row['completed'], reported_complete=row['reported_complete'],
                final_position_error_m=row['final_position_error_m'], final_heading_error_rad=row['final_heading_error_rad'],
                world_landmark_azimuth_range_rad=azimuth_range, post_return=post))
    return dict(records=records, boundary='Post-hoc, not used to tune or stop the frozen batch. '
        'Azimuth variation measures parallax, not its sole causal contribution. '
        'PI correction includes necessary tracking and is not proven excessive compensation.')


def replay(root):
    """Replay the recorded raw input stream, with no physical-state input."""
    rows = json.loads((root/'parallax'/'episodes.json').read_text(encoding='utf-8'))
    checks = []
    for method in METHODS:
        row = next(r for r in rows if r['method'] == method)
        estimator = make_mapper(method, row['config'])
        started = time.perf_counter()
        estimates = []
        with np.load(row['source']) as a:
            for entry in a['sensor_replay']:
                step, gyro, stamp = int(entry[0]), entry[1], int(entry[2])
                observations = [dict(identity=identity, bearing=float(bearing))
                    for identity, bearing in zip(('tag17', 'tag42'), entry[3:5]) if np.isfinite(bearing)]
                packets = [dict(step=stamp, observations=observations)] if stamp >= 0 else []
                estimate = estimator.update(gyro, packets, step)
                if np.isfinite(entry[5]): estimates.append(estimate['heading'])
            error = float(np.max(abs(wrap(np.asarray(estimates)-a['heading']))))
        if error > 1e-10: raise AssertionError((method, error))
        checks.append(dict(method=method, source=row['source'], samples=len(estimates),
            maximum_heading_difference_rad=error, wall_seconds=time.perf_counter()-started))
    save_json(root/'parallax'/'replay_check.json', dict(checks=checks,
        note='Three deterministic input replay checks, not new interaction, physics, training or independent validation.'))
    print(json.dumps(checks, indent=2))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=['numerics', 'mechanism', 'pilot', 'validate', 'parallax', 'replay', 'report'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.stage == 'numerics': numerics(args.root)
    elif args.stage == 'mechanism': mechanism(args.root)
    elif args.stage == 'report': report(args.root)
    elif args.stage == 'replay': replay(args.root)
    else: physics(args.root, args.stage, args.workers)


if __name__ == '__main__': main()
