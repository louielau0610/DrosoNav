"""Stage 3: ordinary joint estimation; safety and efficiency stay separate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from common.experiment import save_json
from common.go2w.base import Go2WBase
from common.go2w.navigation import DT, Localization, SensorConfig, LocalModule, sensor_reading, wrap
from common.go2w.obstacle_navigation import Detour, CapabilityNavigator, capability_at
from common.go2w.sensory_interface import HeadingCues
from transient_persistent.joint_state import JointMotionFilter, SeparatedMotionFilter, fit_response_models
from channel_competition.fusion_experiment import (
    HERE, ContactObserver, episode_metrics, world_inputs, navigate, calibration_table, protocol,
)
from channel_competition.fusion_validation import fixed_parameters


def designs():
    result = [dict(name='ordinary', family='ordinary')]
    for label, cue_q, gyro_q in (('slow', .003, .00002), ('fast', .03, .0002)):
        parameters = dict(cue_variance_rate=cue_q, gyro_variance_rate=gyro_q, transition_tau=2.)
        for family in ('ekf', 'imm_observe', 'imm_adapt'):
            result.append(dict(name=f'{family}_{label}', family=family, parameters=parameters))
    return result


def run(job):
    folder, item, spec, seed, table, settings, library = job
    if item['family'] == 'ordinary':
        return navigate((folder, 'ordinary', spec, seed, table, settings))
    started = time.perf_counter()
    path = Detour(spec.get('mirror', 1), spec.get('scale', 1.))
    base = Go2WBase(obstacles=path.obstacles); base.set_friction(.8); base.prepare(seed)
    nominal_gain = base.model.actuator_gainprm[base.aids[12:], 0].copy()
    contact = ContactObserver(base, [o['name'] for o in path.obstacles])
    localization = Localization(SensorConfig(), seed); cues = HeadingCues(seed)
    rng = np.random.default_rng(seed+390031)
    if item['family'].startswith('separated'):
        estimator = SeparatedMotionFilter(library, **item['parameters'])
    else:
        estimator = JointMotionFilter(library, multimodel=item['family'] not in ('ekf', 'kinematic'),
            kinematic=item['family'] == 'kinematic', **item['parameters'])
    navigator = CapabilityNavigator(path, **settings); pi = LocalModule('pi')
    keys = ('time', 'pose', 'true_twist', 'heading', 'measured', 'command', 'desired', 'planned_speed',
        'efficiency', 'estimated_efficiency', 'mode_probability', 'sensor_bias', 'true_sensor_bias',
        'capability', 'reference_capability', 'clearance', 'tilt', 'height', 'index', 'terminal',
        'true_dwell_s', 'latency_ms', 'heading_error', 'speed_error', 'entropy', 'weights')
    log = {k: [] for k in keys}
    command = np.zeros(2); dwell = 0.; reported = False; last_stamp = -1
    for step in range(round(45./DT)):
        t = step*DT
        offsets, efficiency, bias = world_inputs(spec, t)
        base.model.actuator_gainprm[base.aids[12:], 0] = nominal_gain*efficiency
        pose, gyro_true = sensor_reading(base)
        localization.update(pose, gyro_true, step)
        packets = cues.sample(pose[2], step, offsets=offsets)
        gyro = gyro_true+bias+rng.normal(0., .008)
        packet = None
        if localization.last is not None and localization.last[0] != last_stamp:
            last_stamp = localization.last[0]
            # Only position is exposed. Localization's independently generated yaw
            # is excluded, as it was from the previous five-group comparison.
            assert packets and packets[0]['step'] == last_stamp
            packet = dict(packets[0], position=localization.last[1][:2].copy())
        tick = time.perf_counter()
        estimated = estimator.update(gyro, packet, command, step)
        if estimated is None:
            base.step([0., 0., 0.], step_observer=contact); continue
        measured = estimated['twist']
        capability = estimator.capability(table) if item['family'].endswith('adapt') else capability_at(table, 1.)
        desired = navigator.command(estimated['pose'], measured, capability)
        command = pi.update(desired, measured)
        latency = 1000*(time.perf_counter()-tick)
        heading_error = float(wrap(estimated['pose'][2]-pose[2]))
        true_v = float((base.data.xmat[base.base_id].reshape(3, 3).T@base.data.qvel[:3])[0])
        speed_error = measured[0]-true_v
        base.step([command[0], 0., command[1]], step_observer=contact)
        truth = base.measure(); actual = np.array([truth['x_m'], truth['y_m'], truth['yaw_rad']])
        good = (np.linalg.norm(actual[:2]-path.goal[:2]) < .05 and abs(wrap(actual[2]-path.goal[2])) < .1
                and truth['speed_mps'] < .04 and abs(truth['yaw_rate_rps']) < .08)
        dwell = dwell+DT if good else 0.
        values = dict(time=t, pose=actual, true_twist=[truth['vx_mps'], truth['yaw_rate_rps']],
            heading=estimated['pose'][2], measured=measured, command=command, desired=desired,
            planned_speed=navigator.last['planned_speed_mps'], efficiency=efficiency,
            estimated_efficiency=estimated['efficiency'], mode_probability=estimated['probabilities'],
            sensor_bias=estimated['bias'], true_sensor_bias=np.r_[bias, offsets], entropy=estimated['entropy'],
            weights=estimated.get('weights', np.ones(2)),
            capability=list(estimator.capability(table).values()),
            reference_capability=list(capability_at(table, efficiency).values()),
            clearance=path.clearance(actual), tilt=truth['tilt_rad'], height=truth['height_m'],
            index=navigator.index, terminal=navigator.terminal, true_dwell_s=dwell, latency_ms=latency,
            heading_error=heading_error, speed_error=speed_error)
        for k, v in values.items(): log[k].append(v)
        if truth['height_m'] < .22 or truth['tilt_rad'] > .7: break
        if navigator.tracker.settled:
            reported = True; break
    a = {k: np.asarray(v) for k, v in log.items()}
    source = folder/f"{item['name']}_{spec['name']}_s{seed}.npz"
    np.savez_compressed(source, **a)
    row = dict(method=item['name'], family=item['family'], task=spec['name'], spec=spec, seed=seed,
        source=str(source), configuration=item, **episode_metrics(a, path, contact, reported, (step+1)*DT),
        simulated_seconds=float(base.data.time), wall_seconds=time.perf_counter()-started,
        motor_gain_proxy_rmse=float(np.sqrt(np.mean((a['estimated_efficiency']-a['efficiency'])**2))),
        sensor_bias_rmse=np.sqrt(np.mean((a['sensor_bias']-a['true_sensor_bias'])**2, axis=0)).tolist(),
        cue_bias_estimated=not item['family'].startswith('separated'),
        calibrated_capability_proxy_rmse=np.sqrt(np.mean((a['capability']-a['reference_capability'])**2, axis=0)).tolist())
    if not row['cue_bias_estimated']:
        row['sensor_bias_rmse'][1:] = [None, None]
    save_json(source.with_suffix('.json'), row)
    print(item['name'], spec['name'], seed, 'safe', row['safe_completed'], 'collision', row['collision'],
          'violation', row['safety_violation'], 'time', round(row['elapsed_s'], 2), flush=True)
    return row


def summarize(rows):
    summaries = []
    for method in dict.fromkeys(r['method'] for r in rows):
        group = [r for r in rows if r['method'] == method]
        safe = [r for r in group if r['safe_completed']]
        summaries.append(dict(method=method, episodes=len(group),
            **{k: sum(r[k] for r in group) for k in ('completed', 'safe_completed', 'collision', 'safety_violation', 'fallen')},
            safe_arrival_mean_s=float(np.mean([r['elapsed_s'] for r in safe])) if safe else None,
            announced_but_not_true=sum(r['reported_complete'] and not r['completed'] for r in group),
            worst_task_safe_success=min(np.mean([r['safe_completed'] for r in group if r['task'] == task])
                                       for task in dict.fromkeys(r['task'] for r in group)),
            **{k: float(np.mean([r[k] for r in group])) for k in ('heading_rmse_rad', 'speed_rmse_mps',
                'state_planner_mean_ms', 'state_planner_p95_ms')},
            motor_gain_proxy_rmse=float(np.mean([r['motor_gain_proxy_rmse'] for r in group]))
                if 'motor_gain_proxy_rmse' in group[0] else None))
    return summaries


def batch(root, items, tasks, seeds, plan, workers):
    root.mkdir(exist_ok=False)
    save_json(root/'protocol.json', dict(items=items, tasks=tasks, seeds=seeds))
    jobs = [(root, item, task, seed, plan['table'], plan['settings'], plan['library'])
            for item in items for task in tasks for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, jobs))
    save_json(root/'episodes.json', rows); save_json(root/'summary.json', summarize(rows))
    return rows


def prepare(root):
    prior = json.loads((HERE/'fusion_results.json').read_text(encoding='utf-8'))
    calibration = prior['stages']['calibrate']['episodes']
    old = protocol()
    tasks = old['development']+[old['validation'][4], old['validation'][5]]
    root.mkdir(exist_ok=False, parents=True)
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        hypothesis='Ordinary joint motion/sensor-bias estimation can use already available position history '
            'to reduce correlated-drift failures; calibrated body-mode inference may add conditional navigation value.',
        purpose='Stage 3 ordinary baseline development, not a new neural computation or independent validation.',
        methods=designs(), tasks=tasks, seeds=[15101], settings=prior['selected']['settings'],
        table=calibration_table(calibration), library=fit_response_models(calibration),
        fairness='Same position/heading/gyro samples, timestamps, previous commands, route, PI, '
            'policy and physical evaluation. New estimators use position history that the legacy filter ignored. '
            'The shared offline truth-assisted six-episode calibration now also fits ARX response models.',
        selection='No weighted score: require all development episodes safely completed before comparing '
            'arrival time. If a family has no feasible configuration, retain its safest diagnostic configuration '
            'but label it infeasible. Selection order then is violations, failures, successful arrival time.',
        independence='Development tasks were already observed in prior studies. No frame-level inference. '
            'Each episode restarts; common seeds pair methods and are resampled as whole blocks.',
        limitations='Body posterior describes three approximate calibrated regimes. Motor gain expectation '
            'and calibrated response-table errors are proxies, not identified friction or instantaneous true capability. '
            'No neural candidate, active probe, new route choice or formal probabilistic safety guarantee.')
    save_json(root/'plan.json', plan)
    return plan


def freeze(root):
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    rows = json.loads((root/'develop/episodes.json').read_text(encoding='utf-8'))
    rows += json.loads((root/'separate/episodes.json').read_text(encoding='utf-8'))
    items = plan['methods']+json.loads((root/'separate_plan.json').read_text(encoding='utf-8'))['items']
    summary = summarize(rows); selected = [plan['methods'][0]]; decisions = []
    for family in ('imm_observe', 'separated_observe', 'separated_adapt'):
        candidates = [s for s in summary if s['method'].startswith(family+'_')]
        feasible = [s for s in candidates if s['safe_completed'] == s['episodes']]
        chosen = min(feasible, key=lambda s: s['safe_arrival_mean_s']) if feasible else min(candidates,
            key=lambda s: (s['collision'], s['safety_violation'], -s['safe_completed'],
                           s['safe_arrival_mean_s'] if s['safe_arrival_mean_s'] is not None else float('inf')))
        if family == 'separated_adapt':
            # Planner attribution inherits the selected observer's estimator.
            name = selected[-1]['name'].replace('separated_observe', 'separated_adapt')
            chosen = next(s for s in candidates if s['method'] == name)
            feasible = [chosen] if chosen['safe_completed'] == chosen['episodes'] else []
        selected.append(next(i for i in items if i['name'] == chosen['method']))
        decisions.append(dict(family=family, feasible=bool(feasible), chosen=chosen))
    def event(kind, onset, duration, value, source=0):
        return dict(kind=kind, onset=onset, duration=duration, value=value, source=source)
    tasks = []
    for label, mirror, scale, onset, length, gain, cue in (
        ('c', 1, 1.08, 3.1, 7.3, .31, .51), ('d', -1, .92, 3.8, 6.7, .17, -.57)):
        ce = event('cue', onset, length, cue, int(mirror < 0)); dr = event('drive', onset, length, gain)
        combinations = [('clean', []), ('cue', [ce]), ('drive', [dr]), ('joint', [ce, dr]),
            ('cross', [event('drive', 2.7, 4.3, gain), event('cue', 4.8, 6.1, cue),
                       event('drive', 10.9, 4.3, .23), event('cue', 12.1, 3.8, -cue, 1)]),
            ('drift', [event('drift', onset, 10.7, .036*mirror), event('drive', onset+1.4, 7.1, gain)])]
        tasks += [dict(name=f'joint_{label}_{kind}', condition=kind, mirror=mirror, scale=scale, events=events)
                  for kind, events in combinations]
    validation = dict(created_utc=datetime.now(timezone.utc).isoformat(), items=selected, decisions=decisions,
        tasks=tasks, seeds=[15201, 15202, 15203, 15204], planned_episodes=len(tasks)*4*len(selected),
        frozen=plan, primary=['safe_completed', 'collision', 'safety_violation', 'paired_safe_arrival_time'],
        primary_comparisons=[[selected[2]['name'], 'ordinary'], [selected[3]['name'], selected[2]['name']]],
        fixed_controls=fixed_parameters(plan['settings'], plan['table']),
        selection_note='After 78 development episodes, advance feasible separated methods with matched '
            'estimator parameters, legacy control, and the safest coupled IMM as a declared failure-boundary '
            'comparator. Nominal ARX and kinematic cue-bias EKFs did not pass development. No validation '
            'data were used for these decisions. The inherited heading settings in fixed_controls refer to legacy only.',
        inference='Report all episodes and each seed. Resample entire paired seed blocks, not control frames. '
            'Time differences on pairs where both arrive safely are conditional, not whole-population effects. '
            'Four seeds and two geometries give limited uncertainty resolution.',
        scope='New data for frozen ordinary baselines; no neural method comparison. Never hide an infeasible development family.')
    save_json(root/'validation_plan.json', validation)
    print(json.dumps(decisions, indent=2), flush=True)


def refine(root, workers):
    """Post-development ordinary control: exclude ARX feedback into sensing."""
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    items = [dict(i, name=i['name'].replace('ekf', 'kinematic'), family='kinematic')
             for i in plan['methods'] if i['family'] == 'ekf']
    save_json(root/'refine_plan.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Diagnostic response to development failures, not independent validation. '
            'Use random-walk velocity/yaw rate instead of calibrated ARX inside the sensor estimator; '
            'retain the same measurements, process variance, bias adaptation and navigation.',
        items=items, tasks=plan['tasks'], seeds=plan['seeds']))
    batch(root/'refine', items, plan['tasks'], plan['seeds'], plan, workers)


def separate(root, workers):
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    items = [dict(name=f'{family}_{label}', family=family, parameters=dict(reliability_tau=tau))
        for label, tau in (('fast', .3), ('slow', 1.5)) for family in ('separated_observe', 'separated_adapt')]
    save_json(root/'separate_plan.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Post-development ordinary alternative. Five-state kinematic EKF plus inherited '
            'source inconsistency rule; separate response-model scores do not correct perception. '
            'No independent cue-bias states. Two existing reliability time scales; development only.',
        items=items, tasks=plan['tasks'], seeds=plan['seeds']))
    batch(root/'separate', items, plan['tasks'], plan['seeds'], plan, workers)


def paired_safety_efficiency(rows, a, b, repetitions=10000):
    seeds = sorted({r['seed'] for r in rows}); tasks = sorted({r['task'] for r in rows})
    lookup = {(r['method'], r['task'], r['seed']): r for r in rows}
    blocks = []
    for seed in seeds:
        differences, times = [], []
        for task in tasks:
            x, y = lookup[a, task, seed], lookup[b, task, seed]
            differences.append([int(x[k])-int(y[k]) for k in ('safe_completed', 'collision', 'safety_violation')])
            if x['safe_completed'] and y['safe_completed']: times.append(x['elapsed_s']-y['elapsed_s'])
        blocks.append([*np.mean(differences, axis=0), sum(times), len(times)])
    blocks = np.asarray(blocks)
    draw = np.random.default_rng(15301).integers(0, len(seeds), (repetitions, len(seeds)))
    boot = blocks[draw].mean(axis=1)
    eligible = boot[:, 4] > 0
    return dict(method=a, reference=b, seed_blocks=len(seeds), pairs=len(tasks)*len(seeds),
        rate_differences=dict(zip(('safe_completed', 'collision', 'safety_violation'), blocks[:, :3].mean(axis=0).tolist())),
        rate_intervals=np.quantile(boot[:, :3], [.025, .975], axis=0).tolist(),
        paired_safe_episodes=int(blocks[:, 4].sum()),
        paired_safe_time_difference_s=float(blocks[:, 3].sum()/blocks[:, 4].sum()) if blocks[:, 4].sum() else None,
        paired_safe_time_interval_s=np.quantile(boot[eligible, 3]/boot[eligible, 4], [.025, .975]).tolist() if eligible.any() else None,
        limitation='Conditional on paired safe arrivals and the fixed tasks. No safety-equivalence claim from zero observed collisions.')


def episode_rate_intervals(rows):
    """Wilson intervals within one fixed task, one episode per independent seed."""
    result = []
    for task in dict.fromkeys(r['task'] for r in rows):
        for method in dict.fromkeys(r['method'] for r in rows):
            group = [r for r in rows if r['task'] == task and r['method'] == method]
            n = len(group); intervals = {}
            for key in ('completed', 'safe_completed', 'collision', 'safety_violation'):
                probability = sum(r[key] for r in group)/n
                denominator = 1+1.96**2/n
                center = (probability+1.96**2/(2*n))/denominator
                half = 1.96*np.sqrt(probability*(1-probability)/n+1.96**2/(4*n*n))/denominator
                intervals[key] = [max(0., center-half), min(1., center+half)]
            result.append(dict(task=task, method=method, independent_episodes=n, wilson_95=intervals))
    return result


def update_diagnostics(rows):
    """Continuous event-level proxies; never used by the deployed controller."""
    clean = {(r['method'], r['seed'], r['spec'].get('mirror', 1), r['spec'].get('scale', 1.)): r
             for r in rows if not r['spec']['events']}
    records = []
    for row in rows:
        events = row['spec']['events']
        if row['method'] == 'ordinary' or len(events) != 1 or events[0]['kind'] not in ('cue', 'drive'): continue
        event = events[0]; a = np.load(row['source'])
        reference = clean[row['method'], row['seed'], row['spec'].get('mirror', 1), row['spec'].get('scale', 1.)]
        b = np.load(reference['source'])
        onset, end = event['onset'], event['onset']+event['duration']
        entry = dict(method=row['method'], task=row['task'], seed=row['seed'], event=event, windows={})
        for name, start, stop in (('during', onset, end), ('after', end, end+3)):
            mask = (a['time'] >= start) & (a['time'] < stop)
            normal = (b['time'] >= start) & (b['time'] < stop)
            covered = a['time'][-1] >= stop-DT and b['time'][-1] >= stop-DT
            values = dict(full_paired_window=bool(covered))
            if not mask.any() or not normal.any():
                entry['windows'][name] = values; continue
            if event['kind'] == 'cue':
                # Physical motor gain is unchanged; mode expectation is only a proxy.
                error = np.abs(a['estimated_efficiency'][mask]-1.)
                baseline = np.abs(b['estimated_efficiency'][normal]-1.)
                values.update(motor_gain_proxy_error_mean=float(error.mean()),
                    paired_excess_motor_gain_error_integral=float(error.sum()-baseline.sum())*DT if covered else None)
            else:
                values['injected_sensor_bias_rmse'] = np.sqrt(np.mean(a['sensor_bias'][mask]**2, axis=0)).tolist()
                if row.get('cue_bias_estimated') is False:
                    values['injected_sensor_bias_rmse'][1:] = [None, None]
                    values['paired_extra_healthy_cue_downweight_integral'] = (
                        ((1-a['weights'][mask]).sum(axis=0)-(1-b['weights'][normal]).sum(axis=0))*DT).tolist() if covered else None
            entry['windows'][name] = values
        records.append(entry)
    return dict(events=records, interpretation='Motor gain expectation and cue downweight are diagnostic proxies, '
        'not calibrated fault probabilities or a causal wrong-write rate. Injected sensor bias errors may also '
        'absorb motion/observation model mismatch. Only full matched windows support paired integrals; '
        'no frame-level confidence interval and no retrospective event threshold.')


def report(root):
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    develop = json.loads((root/'develop/episodes.json').read_text(encoding='utf-8')) if (root/'develop/episodes.json').exists() else []
    refinement = json.loads((root/'refine/episodes.json').read_text(encoding='utf-8')) if (root/'refine/episodes.json').exists() else []
    separated = json.loads((root/'separate/episodes.json').read_text(encoding='utf-8')) if (root/'separate/episodes.json').exists() else []
    validation = json.loads((root/'validate/episodes.json').read_text(encoding='utf-8')) if (root/'validate/episodes.json').exists() else []
    all_rows = develop+refinement+separated+validation
    for row in all_rows:
        if row.get('cue_bias_estimated') is False:
            row['sensor_bias_rmse'][1:] = [None, None]
    result = dict(plan=plan, develop=dict(episodes=develop, summary=summarize(develop)),
        refinement=dict(episodes=refinement, summary=summarize(refinement)),
        separated=dict(episodes=separated, summary=summarize(separated)),
        validation=dict(episodes=validation, summary=summarize(validation)),
        cost=dict(new_episodes=len(all_rows), simulated_seconds=sum(r['simulated_seconds'] for r in all_rows),
            control_samples=sum(r['control_samples'] for r in all_rows), episode_wall_seconds=sum(r['wall_seconds'] for r in all_rows),
            fallen=sum(r['fallen'] for r in all_rows),
            gradient_updates=0, new_calibration_episodes=0, reused_calibration_episodes=6,
            reused_calibration_fit_samples=plan['library']['fit_samples'], external_pretraining_cost=None,
            prior_fusion_episodes=650))
    result['update_diagnostics'] = update_diagnostics(validation or all_rows)
    if validation:
        frozen = json.loads((root/'validation_plan.json').read_text(encoding='utf-8'))
        methods = [i['name'] for i in frozen['items']]
        result['validation'].update(plan=frozen,
            inherited_control_metadata_note='The fixed_controls heading and no-online-body-estimator '
                'scope describe the legacy interface. New estimator parameters and calibrated '
                'models are separately frozen in items and frozen.library.',
            run=json.loads((root/'validation_run.json').read_text(encoding='utf-8')),
            episode_rate_intervals=episode_rate_intervals(validation),
            by_task={t: summarize([r for r in validation if r['task'] == t]) for t in dict.fromkeys(r['task'] for r in validation)},
            by_seed={str(s): summarize([r for r in validation if r['seed'] == s]) for s in frozen['seeds']},
            paired=[paired_safety_efficiency(validation, m, 'ordinary') for m in methods[1:]]+
                [paired_safety_efficiency(validation, methods[3], methods[2])])
    save_json(root/'joint_results.json', result)
    if validation: plot_results(result, root/'joint_comparison.png')
    print(json.dumps(dict(cost=result['cost'], development=summarize(develop), refinement=summarize(refinement), separated=summarize(separated), validation=summarize(validation)), indent=2), flush=True)


def plot_results(result, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    v = result['validation']; labels = ['Legacy', 'Coupled IMM', 'Separate', 'Separate + plan']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, row in enumerate(v['summary']):
        axes[0].bar(i, row['safe_completed']/row['episodes'], color='#427a92')
        axes[0].text(i, .04, f"{row['safe_completed']}/{row['episodes']}", ha='center', color='white')
    axes[0].set(xticks=range(4), xticklabels=labels, ylim=(0, 1.08), ylabel='Safe arrival fraction', title='Four paired seed blocks')
    effects = [v['paired'][1], v['paired'][3]]
    for i, e in enumerate(effects):
        mean = e['paired_safe_time_difference_s']; low, high = e['paired_safe_time_interval_s']
        axes[1].errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt='o', capsize=4, color='#a05036')
        axes[1].text(high+.05, i, f"n={e['paired_safe_episodes']}", va='center', fontsize=9)
    axes[1].axvline(0, color='gray', linestyle=':')
    axes[1].set(yticks=[0, 1], yticklabels=['Separate - legacy', 'Plan - separate'], ylim=(-.6, 1.6),
                xlabel='Paired safe arrival time difference (s)', title='Conditional 95% seed-block intervals')
    matrix = np.array([[r['safe_completed'] for r in rows] for rows in v['by_task'].values()])
    axes[2].imshow(matrix, vmin=0, vmax=4, cmap='RdYlGn', aspect='auto')
    axes[2].set(xticks=range(4), xticklabels=labels, yticks=range(len(matrix)),
                yticklabels=[k.removeprefix('joint_') for k in v['by_task']], title='Safe arrivals / 4 per fixed task')
    for i, row in enumerate(matrix):
        for j, value in enumerate(row): axes[2].text(j, i, str(value), ha='center', va='center')
    for ax in (axes[0], axes[2]): ax.tick_params(axis='x', labelrotation=22)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def validate(root, workers):
    frozen = json.loads((root/'validation_plan.json').read_text(encoding='utf-8'))
    p = frozen['frozen']
    assert fixed_parameters(p['settings'], p['table']) == frozen['fixed_controls']
    started = time.perf_counter()
    rows = batch(root/'validate', frozen['items'], frozen['tasks'], frozen['seeds'], p, workers)
    assert len(rows) == frozen['planned_episodes']
    assert fixed_parameters(p['settings'], p['table']) == frozen['fixed_controls']
    save_json(root/'validation_run.json', dict(episodes=len(rows), elapsed_wall_seconds=time.perf_counter()-started,
        fixed_controls_matched=True, new_calibration_episodes=0, new_parameter_search_episodes=0,
        execution_kind=frozen.get('execution_kind', 'prospective fixed ordinary-baseline validation')))


def reproduce(root, workers):
    saved = json.loads((HERE/'joint_results.json').read_text(encoding='utf-8'))
    frozen = saved['validation']['plan']
    frozen['execution_kind'] = 'Reproduction of already observed cases; not independent validation.'
    root.mkdir(parents=True, exist_ok=False)
    save_json(root/'plan.json', frozen['frozen']); save_json(root/'validation_plan.json', frozen)
    validate(root, workers); report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('develop', 'refine', 'separate', 'freeze', 'validate', 'report', 'reproduce'), required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.stage == 'develop':
        plan = prepare(args.root)
        batch(args.root/'develop', plan['methods'], plan['tasks'], plan['seeds'], plan, args.workers)
    elif args.stage == 'refine': refine(args.root, args.workers)
    elif args.stage == 'separate': separate(args.root, args.workers)
    elif args.stage == 'freeze': freeze(args.root)
    elif args.stage == 'validate': validate(args.root, args.workers)
    elif args.stage == 'reproduce': reproduce(args.root, args.workers)
    else: report(args.root)


if __name__ == '__main__': main()
