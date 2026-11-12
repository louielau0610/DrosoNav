"""Estimation repair on the existing mapping tasks, without scene selection.

Development/replay outputs are never independent validation. Protocols are
written before execution and output folders cannot be reused.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np

from common.experiment import save_json
from common.go2w.navigation import DT, wrap
from common.go2w.landmark_sensing import LandmarkBearings
from transient_persistent.sensory_mapping import make_mapper
from transient_persistent.registered_mapping import RegisteredParameters, make_registered
from channel_competition.mapping_experiment import (
    HERE, landmarks, mechanism_sequence, parameters, navigate, mapping_summary)
from channel_competition.joint_experiment import episode_rate_intervals, paired_safety_efficiency

METHODS = ('mapping_ekf', 'plastic_ring', 'retained_ring',
           'registered_ordinary', 'registered_plastic')


def config(method):
    if method.startswith('registered_'):
        p = asdict(RegisteredParameters())
        if method.endswith('_no_geometry'): p['geometry'] = False
        if method.endswith('_no_bias'): p['estimate_bias'] = False
        if method.endswith('_no_selection'): p['selective'] = False
        if method.endswith('_no_learning'): p['learn'] = False
        if method.endswith('_no_readout'): p['readout'] = False
        if method.endswith('_no_memory'): p['maximum_contexts'] = 1
        return p
    settings = parameters(method, .034)
    if method == 'mapping_ekf': settings['initial_heading_std'] = .01
    return settings


def model(method, settings):
    return make_registered(method, settings) if method.startswith('registered_') else make_mapper(method, settings)


def estimate(estimator, method, gyro, packets, step, position, velocity):
    if method.startswith('registered_'):
        return estimator.update(gyro, packets, step, position, velocity)
    return estimator.update(gyro, packets, step)


def synthetic(task, seed):
    sensor, rng = LandmarkBearings(seed), np.random.default_rng(seed+390031)
    theta, previous_velocity = 0., 0.
    points = landmarks()
    for step in range(round(90./DT)):
        t = step*DT
        theta = float(wrap(theta+previous_velocity*DT))
        velocity = .7*np.sin(.23*t)+.25
        visible, shift = mechanism_sequence(task, t)
        current = {name: xy.copy() for name, xy in points.items()}
        current['tag42'] = 80.*np.array([np.cos(-1.1+shift), np.sin(-1.1+shift)])
        packets = sensor.sample(np.array([0., 0., theta]), step, current, visible)
        gyro = velocity+.006+rng.normal(0., .008)
        yield step, gyro, packets, np.zeros(2), np.zeros(2), theta
        previous_velocity = velocity


def replay_inputs(source):
    with np.load(source) as a:
        # heading_error was logged against pre-action pose. Saved pose is
        # post-action, so reconstruct the correctly aligned evaluation target.
        headings = wrap(a['heading']-a['heading_error'])
        index = 0
        for entry in a['sensor_replay']:
            step, gyro, stamp = int(entry[0]), entry[1], int(entry[2])
            observations = [dict(identity=identity, bearing=float(bearing))
                for identity, bearing in zip(('tag17', 'tag42'), entry[3:5]) if np.isfinite(bearing)]
            packets = [dict(step=stamp, observations=observations)] if stamp >= 0 else []
            position = entry[5:7] if np.isfinite(entry[5]) else None
            theta = headings[index] if position is not None else np.nan
            if position is not None: index += 1
            yield step, gyro, packets, position, entry[7:9], theta


def assay(folder, method, task, seed, settings, inputs, origin=None):
    estimator = model(method, settings)
    trace = []
    started = time.perf_counter()
    for step, gyro, packets, position, velocity, theta in inputs:
        tick = time.perf_counter()
        output = estimate(estimator, method, gyro, packets, step, position, velocity)
        latency = 1000*(time.perf_counter()-tick)
        depth = estimator.depth_estimates() if hasattr(estimator, 'depth_estimates') else []
        values = [step*DT, theta, output['heading'], wrap(output['heading']-theta), output['bias'], latency,
                  output.get('accepted', np.nan), output.get('created', np.nan), output.get('retrieved', np.nan),
                  output.get('rejected', np.nan), *(list(depth)+[np.nan]*2)[:2]]
        trace.append(values)
    a = np.asarray(trace)
    source = folder/f'{method}_{task}_s{seed}.npz'
    np.savez_compressed(source, trace=a, **(estimator.snapshot() if hasattr(estimator, 'snapshot') else {}))
    windows = {}
    for name, start, end in [('initial', 0, 25), ('second_cue', 25, 35), ('single_cue', 35, 45),
                              ('changed', 45, 65), ('return5', 65, 70), ('restored', 75, 90)]:
        mask = (a[:, 0] >= start) & (a[:, 0] < end) & np.isfinite(a[:, 3])
        if mask.any(): windows[name] = float(np.sqrt(np.mean(a[mask, 3]**2)))
    finite = np.isfinite(a[:, 3])
    row = dict(method=method, task=task, seed=seed, config=settings, source=str(source), input_source=origin,
               samples=len(a), model_seconds=len(a)*DT if origin is None else 0.,
               heading_rmse_rad=float(np.sqrt(np.mean(a[finite, 3]**2))),
               final_heading_error_rad=float(a[-1, 3]), bias_rmse_rps=float(np.sqrt(np.mean((a[:, 4]-.006)**2))),
               final_bias_rps=float(a[-1, 4]), window_rmse_rad=windows,
               mean_latency_ms=float(a[:, 5].mean()), p95_latency_ms=float(np.quantile(a[:, 5], .95)),
               wall_seconds=time.perf_counter()-started, budget=estimator.budget(),
               diagnostics=estimator.last if hasattr(estimator, 'last') else {})
    save_json(source.with_suffix('.json'), row)
    print(method, task, seed, 'RMSE', round(row['heading_rmse_rad'], 4),
          'bias', round(row['final_bias_rps'], 4), 'return', windows.get('return5'), flush=True)
    return row


def development(root, name, ablations=False, requested=None):
    folder = root/name; folder.mkdir(parents=True, exist_ok=False)
    methods = METHODS if not ablations else ('registered_plastic', 'registered_plastic_no_geometry',
        'registered_plastic_no_bias', 'registered_plastic_no_selection',
        'registered_plastic_no_learning', 'registered_plastic_no_readout', 'registered_plastic_no_memory')
    if ablations: methods += ('registered_vector',)
    methods = requested or methods
    save_json(folder/'protocol.json', dict(stage='development, previously seen tasks and seed',
        methods={m: config(m) for m in methods}, tasks=['revisit', 'remap'], seeds=[16101],
        question='Stable precision, bias, geometric registration and safe map expression; not a superiority search.',
        trace_columns=['time', 'true_heading_evaluation_only', 'heading', 'heading_error', 'bias',
                       'latency_ms', 'accepted', 'created', 'retrieved', 'rejected', 'inverse_depth_17', 'inverse_depth_42'],
        selection='Algorithm development. Any subsequent change requires a new output directory.'))
    rows = [assay(folder, method, task, 16101, config(method), synthetic(task, 16101))
            for method in methods for task in ('revisit', 'remap')]
    save_json(folder/'episodes.json', rows)


def replay(root, name, requested=None):
    folder = root/name; folder.mkdir(parents=True, exist_ok=False)
    old = json.loads((HERE/'results/mapping_01/parallax/episodes.json').read_text(encoding='utf-8'))
    methods = ('mapping_ekf', 'registered_ordinary', 'registered_plastic',
               'registered_plastic_no_geometry', 'registered_plastic_no_bias')
    methods = requested or methods
    save_json(folder/'protocol.json', dict(stage='offline replay of previously seen physical data',
        methods={m: config(m) for m in methods}, input_sources=[r['source'] for r in old],
        boundary='No interaction and no independent evidence. Identical raw inputs per source; truth only scores estimates.'))
    rows = [assay(folder, method, row['method']+'_'+row['task'], row['seed'], config(method),
                  replay_inputs(row['source']), row['source']) for row in old for method in methods]
    save_json(folder/'episodes.json', rows)


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    file = root/'frozen.json'
    if file.exists(): raise FileExistsError(file)
    methods = ('mapping_ekf', 'registered_ordinary', 'registered_plastic')
    table = json.loads((HERE/'joint_results.json').read_text(encoding='utf-8'))['plan']
    save_json(file, dict(methods={m: config(m) for m in methods},
        model_only_additional_methods={m: config(m) for m in ('registered_vector', 'plastic_ring', 'retained_ring')},
        model_seeds=[17101, 17102, 17103], physics_seeds=[17201, 17202, 17203],
        tasks=[dict(name='new_mirror', mirror=-1, scale=.95, landmark_distance=110., landmark_rotation=.3),
               dict(name='new_drive', scale=1.05, drive_gain=.4, landmark_distance=70., landmark_rotation=-.4),
               dict(name='near_cue_boundary', mirror=-1, landmark_distance=15., landmark_rotation=.5)],
        navigator=table['settings'], table=table['table'],
        scope='Independent new random seeds on the existing seen scene families; no claim of unseen-map transfer.',
        fixed='Configuration frozen prospectively; all cases retained. No parameter edits after opening results.',
        metrics='True safe completion, collision/constraint violations, efficiency, heading/bias, latency and capacity separately.'))


def calibrate(root):
    folder = root/'calibrate'; folder.mkdir(exist_ok=False)
    sources = json.loads((HERE/'results/mapping_01/parallax/episodes.json').read_text(encoding='utf-8'))
    sources = [r for r in sources if r['method'] == 'mapping_ekf']
    near = json.loads((root/'pilot_joint/episodes.json').read_text(encoding='utf-8'))
    sources += [r for r in near if r['method'] == 'mapping_ekf']
    grid = [dict(initial_heading_std=a, inverse_depth_std=d) for a in (.01, .05) for d in (.03, .10)]
    save_json(folder/'protocol.json', dict(stage='bounded ordinary-front-end calibration on seen input streams',
        configurations=grid, sources=[r['source'] for r in sources],
        selection='Minimize the worst per-episode heading RMSE over the four existing streams. Same selected prior for both new backends. No new interaction or test data.',
        motivation='Standing preparation leaves roughly 0.04 rad launch error; do not pass realized yaw to the controller. Check initialization uncertainty and unresolved inverse-depth prior.'))
    rows, scores = [], []
    for i, changes in enumerate(grid):
        group = []
        for row in sources:
            settings = config('registered_ordinary'); settings.update(changes)
            result = assay(folder, 'registered_ordinary', f'prior{i}_'+row['task'], row['seed'], settings,
                           replay_inputs(row['source']), row['source'])
            rows.append(result); group.append(result['heading_rmse_rad'])
        scores.append(max(group))
    selected = int(np.argmin(scores))
    save_json(folder/'episodes.json', rows)
    save_json(folder/'selected.json', dict(selected=grid[selected], worst_rmse_rad=scores,
        note='Applies to registered ordinary and plastic backends equally. Historical baseline retains its bearing model.'))
    print('selected', grid[selected], scores, flush=True)


def pilot(root, name, workers):
    folder = root/name; folder.mkdir(parents=True, exist_ok=False)
    plan = json.loads((HERE/'joint_results.json').read_text(encoding='utf-8'))['plan']
    methods = ('mapping_ekf', 'registered_ordinary', 'registered_plastic', 'registered_plastic_no_geometry')
    task = dict(name='near_cue_boundary', mirror=-1, landmark_distance=15., landmark_rotation=.5)
    save_json(folder/'protocol.json', dict(stage='development physics, existing near-landmark scene',
        task=task, seed=16201, methods={m: config(m) for m in methods},
        navigator=plan['settings'], table=plan['table'],
        question='Does estimated parallax improve the existing near-cue case? No landmark range supplied to methods.'))
    jobs = [(folder, m, task, 16201, plan['table'], config(m), plan['settings']) for m in methods]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(navigate, jobs))
    save_json(folder/'episodes.json', rows)
    save_json(folder/'summary.json', mapping_summary(rows))


def validate(root, stage, workers):
    frozen = json.loads((root/'frozen.json').read_text(encoding='utf-8'))
    folder = root/stage; folder.mkdir(exist_ok=False)
    save_json(folder/'protocol.json', frozen)
    if stage == 'validate_model':
        methods = {**frozen['methods'], **frozen['model_only_additional_methods']}
        rows = [assay(folder, method, task, seed, settings, synthetic(task, seed))
                for method, settings in methods.items()
                for task in ('revisit', 'remap') for seed in frozen['model_seeds']]
    else:
        jobs = [(folder, method, task, seed, frozen['table'], settings, frozen['navigator'])
                for method, settings in frozen['methods'].items()
                for task in frozen['tasks'] for seed in frozen['physics_seeds']]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(navigate, jobs))
        save_json(folder/'summary.json', dict(summary=mapping_summary(rows),
            intervals=episode_rate_intervals(rows),
            paired=[paired_safety_efficiency(rows, method, 'mapping_ekf')
                    for method in frozen['methods'] if method != 'mapping_ekf']))
    save_json(folder/'episodes.json', rows)


def report(root):
    stages = {file.parent.name: json.loads(file.read_text(encoding='utf-8'))
              for file in sorted(root.glob('*/episodes.json'))}
    rows = [row for group in stages.values() for row in group]
    physical = [row for row in rows if 'simulated_seconds' in row]
    assays = [row for row in rows if 'model_seconds' in row and row['input_source'] is None]
    replays = [row for row in rows if row.get('input_source') is not None]
    validation = stages['validate_physics']
    model_rows = stages['validate_model']
    model_summary = []
    for method in dict.fromkeys(r['method'] for r in model_rows):
        for task in ('revisit', 'remap'):
            group = [r for r in model_rows if r['method'] == method and r['task'] == task]
            errors = [r['heading_rmse_rad'] for r in group]
            model_summary.append(dict(method=method, task=task, seeds=[r['seed'] for r in group],
                mean_rmse_rad=float(np.mean(errors)), seed_range_rad=[min(errors), max(errors)],
                return5_mean_rmse_rad=float(np.mean([r['window_rmse_rad']['return5'] for r in group])),
                mean_latency_ms=float(np.mean([r['mean_latency_ms'] for r in group]))))
    equivalents = []
    for row in model_rows:
        if row['method'] != 'registered_plastic': continue
        other = next(r for r in model_rows if r['method'] == 'registered_vector'
                     and r['seed'] == row['seed'] and r['task'] == row['task'])
        a, b = np.load(row['source']), np.load(other['source'])
        equivalents.append(dict(task=row['task'], seed=row['seed'],
            maximum_heading_difference_rad=float(np.max(abs(wrap(a['trace'][:, 2]-b['trace'][:, 2])))),
            maximum_state_difference=float(np.max(abs(a['state']-b['state'])))))
        a.close(); b.close()
    failures = [{key: row[key] for key in ('method', 'task', 'seed', 'reported_complete', 'completed',
                'final_position_error_m', 'final_heading_error_rad', 'heading_rmse_rad', 'elapsed_s', 'source')}
                for row in validation if not row['safe_completed']]
    uncertainty = []
    for row in validation:
        if not row['method'].startswith('registered_'): continue
        with np.load(row['source']) as a:
            record = dict(method=row['method'], task=row['task'], seed=row['seed'],
                empirical_two_sigma_coverage=float(np.mean(abs(a['heading_error']) <= 2*np.sqrt(a['heading_variance']))),
                final_true_dwell_s=float(a['true_dwell_s'][-1]), final_heading_std_rad=float(np.sqrt(a['heading_variance'][-1])))
            uncertainty.append(record)
            for failure in failures:
                if all(failure[key] == row[key] for key in ('method', 'task', 'seed')):
                    failure.update(record)
                    failure['interpretation'] = 'Final pose is within geometric thresholds, but true dwell has not reached the required 0.6 s. Do not change the frozen criterion or count as success.'
    cost = dict(new_physical_episodes=len(physical), development_physical_episodes=len(physical)-len(validation),
        independent_physical_episodes=len(validation), physical_simulated_seconds=sum(r['simulated_seconds'] for r in physical),
        physical_control_samples=sum(r['control_samples'] for r in physical),
        episode_wall_seconds=sum(r['wall_seconds'] for r in physical),
        model_estimator_runs=len(assays), independent_model_estimator_runs=len(model_rows),
        model_seconds=sum(r['model_seconds'] for r in assays), model_samples=sum(r['samples'] for r in assays),
        model_wall_seconds=sum(r['wall_seconds'] for r in assays),
        offline_replay_runs=len(replays), offline_replay_samples=sum(r['samples'] for r in replays),
        offline_replay_wall_seconds=sum(r['wall_seconds'] for r in replays),
        distinct_recorded_input_sources=len(set(r['input_source'] for r in replays)),
        prior_search_configurations=4, new_physical_calibration_episodes=0, reused_body_calibration_episodes=6,
        new_gradient_updates=0, external_policy_parameters=195984, external_policy_training_cost='unknown',
        monetary_cost='not measured',
        counting='Model estimator runs reuse only eight generated observation streams (two tasks by four seeds); 36 frozen runs have three independent seed blocks. Replays are not new interaction. Physical validation has three methods by three existing scenes by three new seeds. Wall times are summed, not batch elapsed time.')
    result = dict(frozen=json.loads((root/'frozen.json').read_text(encoding='utf-8')),
        stages=stages, validation_model_summary=model_summary, vector_replacement=equivalents,
        validation_summary=mapping_summary(validation),
        validation_by_task={task: mapping_summary([r for r in validation if r['task'] == task])
                            for task in dict.fromkeys(r['task'] for r in validation)},
        rate_intervals=episode_rate_intervals(validation),
        paired=[paired_safety_efficiency(validation, method, 'mapping_ekf')
                for method in ('registered_ordinary', 'registered_plastic')], failures=failures, cost=cost,
        development_history=[
            'develop/replay/pilot: conditional heading fusion with disjoint bearing-pair bias/depth identification; biased or noisy nuisance estimates harmed translation.',
            'replay_untruncated: retaining a signed unresolved depth latent did not fix the error; preserved negative result.',
            'develop_blocks/replay_blocks: generalized least-squares observation blocks improved bias but did not align stored references.',
            'replay_transport: sensitivity transport added to that separated approximation; still insufficient. Archived development implementations remain in the local result folder.',
            'develop_joint/replay_joint/pilot_joint: joint heading/bias/azimuth/depth and cross-covariance; selected as final architecture. Prior search then used four existing streams and four configurations.',
            'ablate_joint: final ordinary-front-end priors shared by all ablations; no repeat parameter search. Frozen validation never used for tuning.'],
        uncertainty_diagnostics=uncertainty,
        uncertainty_boundary='Post-hoc per-trajectory coverage, not independent frame samples or a formal risk guarantee. No validation-driven parameter changes.',
        scientific_decision=dict(
            supported='Stable rotational accuracy and response to relation changes improved; same-input ordinary maps reproduce the gains. Joint geometric modeling permits the existing near-cue task, with residual far-cue navigation failures.',
            neural_increment='Not established. For this first-harmonic tied plastic map, an ordinary circular-vector update is analytically equivalent and matches frozen model trajectories up to numerical precision.',
            memory_increment='Two-context retention did not improve the single development-seed assay over one context; safe gating has clearer evidence than a retained-memory advantage.',
            boundary='This is a hybrid engineering repair, not a reproduction of the full source rate circuit and not evidence against richer fly mechanisms. Original implementation and negative data remain.',
            next='Keep the navigation research line; do not enlarge this reduced neural candidate or claim it as a new computation. Remaining work is observable geometry, initialization uncertainty and calibrated goal-completion confidence before broader neural claims.'),
        unmeasured=['Independent body-memory learning', 'sensor/body erroneous-update rates', 'active diagnosis information gain',
                    'hardware transfer', 'unseen-map generalization', 'a biologically unique advantage', 'data-efficiency scaling'])
    save_json(HERE/'mapping_revision_results.json', result)
    failure_plot(result)
    print(json.dumps(dict(summary=result['validation_summary'], models=model_summary, failures=failures, cost=cost), indent=2))


def failure_plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    rows = [r for r in result['stages']['validate_physics'] if r['task'] == 'new_mirror' and r['seed'] == 17201]
    colors = {'mapping_ekf': '#444444', 'registered_ordinary': '#0072B2', 'registered_plastic': '#D55E00'}
    for row in rows:
        with np.load(row['source']) as a:
            label = row['method'].replace('registered_', '')
            color = colors[row['method']]
            axes[0].plot(a['time'], a['heading_error'], label=label, color=color)
            if row['method'] == 'registered_plastic':
                sd = 2*np.sqrt(a['heading_variance'])
                axes[0].fill_between(a['time'], -sd, sd, color=color, alpha=.15, label='plastic +/- 2 SD')
            axes[1].plot(a['time'], abs(a['pose'][:, 2]), color=color)
            axes[2].plot(a['time'], a['true_dwell_s'], color=color)
    axes[0].set(ylabel='Heading estimation error (rad)', title='Same held-out seed, different trajectories')
    axes[1].axhline(.1, color='black', linestyle='--', linewidth=1)
    axes[1].set(ylabel='True goal-heading error (rad)', ylim=(0, .2), title='Final approach: true threshold')
    axes[1].set_xlim(14, 26)
    axes[2].axhline(.6, color='black', linestyle='--', linewidth=1)
    axes[2].set(ylabel='True consecutive settled time (s)', xlim=(14, 26), title='Stop declarations precede 0.6 s dwell')
    for axis in axes:
        axis.set_xlabel('Navigation time (s)'); axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(HERE/'mapping_revision_failure.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=['develop', 'ablate', 'replay', 'pilot', 'calibrate', 'freeze', 'validate_model', 'validate_physics', 'report'])
    parser.add_argument('--root', type=Path, default=HERE/'results/mapping_revision_01')
    parser.add_argument('--name')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--methods', nargs='+')
    args = parser.parse_args()
    if args.stage in ('develop', 'ablate'):
        development(args.root, args.name or args.stage, args.stage == 'ablate', args.methods)
    elif args.stage == 'replay': replay(args.root, args.name or 'replay', args.methods)
    elif args.stage == 'pilot': pilot(args.root, args.name or 'pilot', args.workers)
    elif args.stage == 'calibrate': calibrate(args.root)
    elif args.stage == 'freeze': freeze(args.root)
    elif args.stage == 'report': report(args.root)
    else: validate(args.root, args.stage, args.workers)


if __name__ == '__main__': main()
