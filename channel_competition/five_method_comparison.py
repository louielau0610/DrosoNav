"""Five-controller Go2 capability comparison on fixed, continuously moving scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from common.experiment import save_json
from common.go2.localization import DT
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job as shared_run_job
from channel_competition.evaluation import motion_metrics


METHODS = ('ours_speed08', 'gru_latest', 'astar_dynamic_mppi', 'astar_dwa', 'sea_nav')
LABELS = dict(ours_speed08='功能网络｜速度读出候选', gru_latest='普通 GRU｜最新短课程',
    astar_dynamic_mppi='A*＋动态 MPPI', astar_dwa='A*＋DWA', sea_nav='SEA-Nav｜共享身体适配')
DEFAULT_OUTPUT = Path('channel_competition/results/five_method_01')
MODEL_ROOT = Path('channel_competition/models')
SEA_MODEL = Path('channel_competition/results/sea_nav_trial_01/resources/nav.onnx')
VIDEO_CASE = 'five_mixed_normal_right'


def crossing(name, x, speed, phase, direction, side):
    """Bake a phase-shifted triangular trajectory into the existing motion API."""
    extent = 2.6
    leg = 2*extent/speed
    period = 2*leg
    phase %= period
    times = [0.] + [k*leg-phase for k in range(1, 4) if 0. < k*leg-phase < period] + [period]
    def position(t):
        stamp = (t+phase) % period
        return side*direction*(-extent+speed*(stamp if stamp <= leg else period-stamp))
    initial = position(0.)
    return dict(name=name, center=[x, initial], half_size=[.22, .28],
        motion=dict(times=times, offsets=[[0., position(t)-initial] for t in times], repeat=True))


def cases():
    """Four authored cases, fixed before any controller result is inspected."""
    result = []
    locations = [2.3, 4.9, 6.4, 9.4, 11.2]
    speeds = [.40, .55, .45, .60, .50]
    phases = [1.4, 5.1, 2.8, 7.3, 4.2]
    for shift in (0., 2.):
        for side in (1, -1):
            suffix = 'right' if side == 1 else 'left'
            schedule = 'normal' if shift == 0. else 'phase_plus2'
            objects = [crossing(f'crossing_{j+1}', x, speed, phase+shift,
                1 if j % 2 == 0 else -1, side)
                for j, (x, speed, phase) in enumerate(zip(locations, speeds, phases))]
            objects.extend([dict(name='wall_1', center=[3.6, side*1.1], half_size=[.18, .95]),
                            dict(name='wall_2', center=[8., -side*1.1], half_size=[.18, .95])])
            result.append(dict(seed=98411+int(side < 0), phase_advance_s=shift, mirror=side,
                spec=dict(name=f'five_mixed_{schedule}_{suffix}', family='mixed',
                    pattern='five_continuous_crossers_two_alternating_walls',
                    start=[0., 0., 0.], goal=[13., 0., 0.], length=13.,
                    limits=[-1.3, 14.3, -3.4, 3.4], occlusion=True, objects=objects)))
    return result


def prepare(folder, ours=MODEL_ROOT/'motion_direction_speed08_candidate.pt',
            gru=MODEL_ROOT/'gru_curriculum_02/gru_s97121.pt', sea=SEA_MODEL):
    """Freeze weights/settings; preserve the independently recorded speed probe."""
    folder = Path(folder)
    if (folder/'protocol.json').exists():
        raise FileExistsError('Protocol already exists; run resumes the prepared experiment.')
    sources = dict(ours=Path(ours), gru=Path(gru), sea=Path(sea),
        response=MODEL_ROOT/'response.json', baseline=MODEL_ROOT/'dynamic_mppi_parameters.json')
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    folder.mkdir(parents=True, exist_ok=True)
    resources = folder/'resources'
    resources.mkdir(exist_ok=True)
    for key, name in (('ours', 'ours.pt'), ('gru', 'gru.pt'),
                      ('response', 'response.json'), ('baseline', 'baseline_parameters.json')):
        shutil.copy2(sources[key], resources/name)
    selected = cases()
    save_json(folder/'cases.json', selected)
    save_json(folder/'protocol.json', dict(platform='Go2', deadline_s=60., methods=list(METHODS),
        expected_obstacle_episodes=20, success_mode='obstacle_clearance', new_optimizer_steps=0,
        success='Tail clears the initial obstacle-region exit and all current objects; no prior actual contact, map crossing or excessive tilt. Goal distance and stopping do not count; empty speed probes are excluded.',
        comparison='Complete-controller capability on four fixed development cases; not a matched-training, sample-efficiency, architecture or SOTA claim.',
        scenario='Five persistent triangular crossers and two alternating walls; mirror pair and a 2 s phase advance, not an after-results scene selection.',
        motion=dict(crossing_speeds_mps=[.40, .55, .45, .60, .50],
            initial_phase_s=[1.4, 5.1, 2.8, 7.3, 4.2], lateral_extent_m=2.6,
            phase_plus2='Every dynamic trajectory is advanced by two seconds, including its initial position; the speed and geometry are unchanged.'),
        inputs='Ours, GRU, MPPI and DWA use the same causal localization/tracking interfaces. Same seeds do not imply frame-identical observations: trajectories and visibility-dependent draws differ. No future schedule or evaluation truth reaches controllers.',
        classical='A* uses currently observed boxes only. MPPI uses causal position/velocity/size/yaw with constant-velocity prediction. DWA keeps the same saved route settings and response; no tuning in this batch.',
        neural='Ours is the mature network with one manual raw_advance setting, not new training. GRU is the latest single-seed short-curriculum checkpoint; training histories differ.',
        sea='Published ONNX with inline CBF and lateral action retained; shared frozen Go2 body. Native 41 rays at 10 Hz, ten-frame history and 50 Hz inference differ from tracked-object 2D controllers. Localization-derived velocity replaces the author body estimator; this is an adaptation.',
        computation='Two workers by default. Record computation time; do not inject compute delay into physics. Measured timings can contend and have explicitly different scopes.',
        checkpoint_sources={k: str(p.resolve()) for k, p in sources.items()},
        sea_checkpoint=str(sources['sea'].resolve()),
        speed_probe='speed_probe/speed_calibration.json if present; empty-field interface/speed checks, excluded from obstacle results.',
        video=dict(case=VIDEO_CASE, selection='First normal right-side case, selected before results.',
            playback_speed=1., failure_tail='Retain the full recorded episode until passage, fall or 60 s; no clipping to successful prefixes.',
            completed_panels='Hold final frames at the common simulation clock.'), currency_cost=None))
    snapshot(folder)
    print('Prepared', len(selected), 'fixed cases and', len(METHODS), 'methods', flush=True)


def episode_diagnostics(row):
    """Offline motion/encounter descriptions, never controller inputs or success gates."""
    with np.load(row['source']) as saved:
        a = {key: saved[key] for key in ('time', 'pose', 'command', 'true_twist',
            'true_speed_mps', 'object_centers', 'latency_ms')}
    command = a['command']
    translation_command = np.linalg.norm(command[:, :2], axis=1) if command.shape[1] == 3 else abs(command[:, 0])
    speed = a['true_speed_mps']
    direction = np.asarray(row['spec']['goal'], dtype=float)[:2]-np.asarray(row['spec']['start'], dtype=float)[:2]
    direction /= np.linalg.norm(direction)
    progress = (a['pose'][:, :2]-np.asarray(row['spec']['start'])[:2])@direction
    width = round(1./DT)
    low_displacement = np.linalg.norm(a['pose'][width:, :2]-a['pose'][:-width, :2], axis=1) < .06
    low_forward = progress[width:]-progress[:-width] < .06
    longest = current = 0
    for value in low_displacement:
        current = current+1 if value else 0
        longest = max(longest, current)
    encounters = {}
    for obj in row['spec']['objects']:
        if 'motion' not in obj:
            continue
        position = a['object_centers'][:, row['object_names'].index(obj['name'])]
        distance = np.linalg.norm(position-a['pose'][:, :2], axis=1)
        index = int(distance.argmin())
        # One-sided measured motion avoids cancelling velocity at a turnaround.
        velocities = np.linalg.norm(np.diff(position, axis=0), axis=1)/np.diff(a['time'])
        actor_speed = np.r_[velocities[0], velocities]
        window = abs(a['time']-a['time'][index]) <= 1.
        encounters[obj['name']] = dict(closest_time_s=float(a['time'][index]+DT),
            minimum_center_distance_m=float(distance[index]), within_1_5m=bool(distance[index] <= 1.5),
            actor_speed_at_closest_mps=float(actor_speed[index]),
            actor_moving_at_closest=bool(actor_speed[index] > .05),
            actor_moving_fraction_in_2s_window=float((actor_speed[window] > .05).mean()),
            robot_speed_at_closest_mps=float(speed[index]))
    return dict(mean_actual_translation_mps=float(speed.mean()), p95_actual_translation_mps=float(np.quantile(speed, .95)),
        maximum_actual_translation_mps=float(speed.max()), mean_actual_forward_mps=float(a['true_twist'][:, 0].mean()),
        mean_command_forward_mps=float(command[:, 0].mean()), mean_command_translation_mps=float(translation_command.mean()),
        p95_command_forward_mps=float(np.quantile(command[:, 0], .95)),
        maximum_command_forward_mps=float(command[:, 0].max()),
        actual_at_least_08_fraction=float((speed >= .8).mean()), command_forward_at_least_08_fraction=float((command[:, 0] >= .8).mean()),
        low_displacement_s=float(low_displacement.sum()*DT), longest_low_displacement_s=float(longest*DT),
        low_forward_progress_s=float(low_forward.sum()*DT), maximum_forward_progress_m=float(progress.max()),
        low_progress_scope='Overlapping one-second windows: net XY displacement below 0.06 m, or forward-axis progress below 0.06 m, counted by window-end time. Descriptive only; reversing or lateral avoidance may count.',
        encounters=encounters, encounter_scope='Closest point for every scheduled mover; within_1_5m marks close encounters. Actual recorded object motion is offline evidence only.',
        close_moving_encounters=sum(e['within_1_5m'] and e['actor_moving_at_closest'] for e in encounters.values()))


def run_job(job):
    folder, case, plan, method = job
    import torch
    torch.set_num_threads(2)
    if method == 'sea_nav':
        from channel_competition.sea_nav_trial import run_case
        row = run_case(folder, case['spec'], case['seed'], plan['deadline_s'], plan['sea_checkpoint'],plan.get('align_start_after_warmup',False))
        row['comparison_method'] = method
        row['motion_quality'] = motion_metrics(row)
        row['decision_timing'] = dict(mean_ms=row['state_neural_mean_ms'], p95_ms=row['state_neural_p95_ms'],
            update_period_ms=20., scope='Ray refresh when due, observation assembly and 50 Hz SEA policy including inline CBF; excludes localization. ONNX-only time separately recorded.')
    else:
        row = shared_run_job((folder, case, plan, method))
        if row['controller_kind'] == 'neural':
            trace = json.loads(Path(row['controller']['trace']).read_text(encoding='utf-8'))
            with np.load(row['source']) as a:
                indices = np.searchsorted(a['time'], [item['time_s'] for item in trace]).clip(max=len(a['time'])-1)
                latency = a['latency_ms'][indices]
            row['decision_timing'] = dict(mean_ms=float(latency.mean()), p95_ms=float(np.quantile(latency, .95)),
                maximum_ms=float(latency.max()), exceeds_100ms_fraction=float((latency > 100.).mean()),
                update_period_ms=100., scope='State estimation/tracking plus neural command at 10 Hz update samples; excludes sensor generation, includes trace construction. Not isolated network latency.')
    row['episode_diagnostics'] = episode_diagnostics(row)
    row['encounters'] = row['episode_diagnostics']['encounters']
    row['phase_advance_s'] = case.get('phase_advance_s',0.)
    row['mirror'] = case.get('mirror',case['spec'].get('mirror'))
    save_json(Path(row['source']).with_suffix('.json'), row)
    save_json(Path(folder)/'result.json', row)
    return row


def saved_rows(folder):
    """Recover worker-completed results even if the parent stopped before indexing."""
    folder = Path(folder)
    aggregate = folder/'episodes.json'
    rows = json.loads(aggregate.read_text(encoding='utf-8')) if aggregate.exists() else []
    indexed = {(r['comparison_method'], r['task']): r for r in rows}
    for path in (folder/'episodes').glob('*/*/result.json'):
        row = json.loads(path.read_text(encoding='utf-8'))
        indexed[(row['comparison_method'], row['task'])] = row
    return list(indexed.values())


def run(folder, workers=2, methods=None, selected_cases=None):
    folder = Path(folder)
    experiment = json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    tasks = json.loads((folder/'cases.json').read_text(encoding='utf-8'))
    parameters = json.loads((folder/'resources/baseline_parameters.json').read_text(encoding='utf-8'))
    rows = saved_rows(folder)
    completed = {(r['comparison_method'], r['task']) for r in rows}
    jobs = []
    for method in methods or METHODS:
        for case in tasks:
            if selected_cases and case['spec']['name'] not in selected_cases:
                continue
            if (method, case['spec']['name']) in completed:
                continue
            target = folder/'episodes'/method/case['spec']['name']
            target.mkdir(parents=True, exist_ok=True)
            plan = protocol(experiment.get('heading_cue','landmarks'))
            plan.update(deadline_s=experiment['deadline_s'], success_mode=experiment['success_mode'],
                controller='mppi' if method == 'astar_dynamic_mppi' else 'dwa' if method == 'astar_dwa' else 'neural',
                bio_checkpoint=str((folder/'resources'/('gru.pt' if method == 'gru_latest' else 'ours.pt')).resolve()),
                baseline_parameters=deepcopy(parameters), sampling_mode='deployment',
                response_calibration=str((folder/'resources/response.json').resolve()),
                sea_checkpoint=experiment['sea_checkpoint'])
            plan['align_start_after_warmup']=experiment.get('align_start_after_warmup',False)
            jobs.append((target, case, plan, method))
    save_json(folder/'episodes.json', rows)
    errors = []
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_job, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    row = future.result()
                except Exception as error:
                    errors.append(dict(method=job[3], task=job[1]['spec']['name'], error=repr(error)))
                    save_json(folder/'execution_errors.json', errors)
                    print('Execution error:', errors[-1], flush=True)
                    continue
                rows.append(row)
                save_json(folder/'episodes.json', rows)
                print(row['comparison_method'], row['task'], 'safe', row['safe_completed'],
                    'contact', row['collision_before_completion'], 'passage_s', row['obstacle_passage_s'], flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} executions failed; saved completed episodes are resumable.')
    return rows


def summarize(rows, method, deadline):
    selected = [r for r in rows if r['comparison_method'] == method and r.get('obstacle_task', True)]
    if not selected:
        return dict(method=method, episodes=0)
    safe = [r for r in selected if r['safe_completed']]
    return dict(method=method, episodes=len(selected), safe_obstacle_passage=len(safe),
        collision_free_passage=sum(bool(r['collision_free_completed']) for r in selected),
        actual_contact_before_completion=sum(bool(r['collision_before_completion']) for r in selected),
        whole_episode_actual_contact=sum(bool(r['collision']) for r in selected),
        boundary_violation=sum(bool(r['footprint_boundary_violation']) for r in selected),
        tilt_violation=sum(bool(r['tilt_violation']) for r in selected),
        mean_safe_passage_s=float(np.mean([r['obstacle_passage_s'] for r in safe])) if safe else None,
        mean_deadline_penalized_s=float(np.mean([r['obstacle_passage_s'] if r['safe_completed'] else deadline for r in selected])),
        mean_actual_translation_mps=float(np.mean([r['episode_diagnostics']['mean_actual_translation_mps'] for r in selected])),
        mean_command_forward_mps=float(np.mean([r['episode_diagnostics']['mean_command_forward_mps'] for r in selected])),
        total_low_displacement_s=float(sum(r['episode_diagnostics']['low_displacement_s'] for r in selected)),
        close_moving_encounters=sum(r['episode_diagnostics']['close_moving_encounters'] for r in selected),
        safe_prefix_objects_passed=sum(sum(r['motion_quality']['safe_prefix_object_passages'].values()) for r in selected),
        total_objects=sum(len(r['true_object_passages']) for r in selected),
        mean_episode_decision_ms=float(np.mean([r['decision_timing']['mean_ms'] for r in selected])),
        timing_scope='Unweighted episode mean; inspect each timing scope. SEA operates at 50 Hz, the other navigators at 10 Hz. No runtime-delay injection.')


def report(folder):
    folder = Path(folder)
    plan = json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    rows = saved_rows(folder)
    fresh_rows=[row for row in rows if not row.get('reused_from')]
    renders = {method: json.loads((folder/'video'/f'{method}.json').read_text(encoding='utf-8'))
        for method in (*METHODS, 'comparison') if (folder/'video'/f'{method}.json').exists()}
    speed_file = folder/'speed_probe/speed_calibration.json'
    speed_probe = json.loads(speed_file.read_text(encoding='utf-8')) if speed_file.exists() else None
    speed_rows = speed_probe['episodes'] if speed_probe else []
    result = dict(protocol=plan, cases=json.loads((folder/'cases.json').read_text(encoding='utf-8')),
        completed_obstacle_episodes=len(rows), expected_obstacle_episodes=plan['expected_obstacle_episodes'],
        summary=[summarize(rows, method, plan['deadline_s']) for method in METHODS], episodes=rows,
        speed_calibration=speed_probe, illustration=dict(**plan['video'], renders=renders),
        costs=dict(recorded_obstacle_episodes=len(rows),reused_obstacle_episodes=len(rows)-len(fresh_rows),
            obstacle_physical_episodes=len(fresh_rows), speed_probe_episodes=len(speed_rows),
            total_physical_episodes=len(fresh_rows)+len(speed_rows), new_optimizer_steps=0,
            scope='Physical comparison and rendering only; controller learning costs are reported by their training experiments.',
            obstacle_simulated_seconds=sum(r['simulated_seconds'] for r in fresh_rows),
            speed_probe_simulated_seconds=sum(r['simulated_seconds'] for r in speed_rows),
            obstacle_worker_wall_seconds=sum(r['wall_seconds'] for r in fresh_rows),
            speed_probe_worker_wall_seconds=sum(r['wall_seconds'] for r in speed_rows),
            render_wall_seconds=sum(r['render_wall_seconds'] for r in renders.values()),
            render_physical_reexecutions=0, currency_cost=None))
    save_json(folder/'episodes.json', rows)
    save_json(folder/'comparison.json', result)
    save_json(Path('channel_competition/evidence')/(plan.get('evidence_name',folder.name)+'.json'), result)
    print(json.dumps(result['summary']), flush=True)
    return result


def video(folder, font=Path('C:/Windows/Fonts/msyh.ttc')):
    """Replay the preselected first normal case, retaining full failed episodes."""
    from common.go2.clearance_audit import audit
    from common.go2.simulation_video import render
    from common.go2.comparison_video import compose
    folder = Path(folder)
    target = folder/'video'
    target.mkdir(exist_ok=True)
    plan=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    video_case=plan.get('video',{}).get('case',VIDEO_CASE)
    labels=plan.get('method_labels',LABELS)
    rows = saved_rows(folder)
    selected = [next(r for r in rows if r['comparison_method'] == method and r['task'] == video_case)
        for method in METHODS]
    manifest = []
    for method, row in zip(METHODS, selected):
        prefix = target/method
        source = Path(row['source'])
        audit_prefix = prefix.with_name(method+'_audit')
        if not audit_prefix.with_suffix('.npz').exists():
            audit(source, audit_prefix)
        if not prefix.with_suffix('.mp4').exists() or not prefix.with_suffix('.json').exists():
            render(source, prefix.with_suffix('.mp4'), method, audit_prefix.with_suffix('.npz'))
        manifest.append(dict(source=str(source), video=str(prefix.with_suffix('.mp4')),
            audit=str(audit_prefix.with_suffix('.npz')), label=labels[method]))
    save_json(target/'manifest.json', manifest)
    return compose(target/'manifest.json', target/'comparison.mp4', font,
        title='五个持续横穿障碍＋两道静态墙：足式 Go2 五方法比较',
        subtitle='同场景／身体｜无碰撞通过障碍区，终点不计分｜SEA 保留侧移与 CBF｜1 倍速',
        footer='开发能力比较，训练与观测不等同；SEA 为 50 Hz，其余导航 10 Hz。计算延迟未注入；结束画面保持。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'report', 'video'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--methods', nargs='+', choices=METHODS)
    parser.add_argument('--cases', nargs='+', help='Task names from the prepared cases.json, including custom scenes.')
    parser.add_argument('--ours', type=Path, default=MODEL_ROOT/'motion_direction_speed08_candidate.pt')
    parser.add_argument('--gru', type=Path, default=MODEL_ROOT/'gru_curriculum_02/gru_s97121.pt')
    parser.add_argument('--sea', type=Path, default=SEA_MODEL)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args.output, args.ours, args.gru, args.sea)
    elif args.phase == 'run':
        run(args.output, args.workers, args.methods, args.cases)
    elif args.phase == 'report':
        report(args.output)
    else:
        video(args.output, args.font)


if __name__ == '__main__':
    main()
