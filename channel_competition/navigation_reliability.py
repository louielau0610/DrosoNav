"""Repair and frozen verification on the existing navigation scene families."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time
import numpy as np

from common.experiment import save_json
from common.go2w.navigation import DT, wrap
from common.go2w.completion import CompletionParameters
from transient_persistent.motion_heading import MotionHeading, CourseParameters
from channel_competition.mapping_experiment import navigate, mapping_summary
from channel_competition.mapping_revision import config, model, estimate, replay_inputs
from channel_competition.joint_experiment import episode_rate_intervals, paired_safety_efficiency

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE/'results/mapping_revision_01'


def methods():
    result = {}
    for family in ('mapping_ekf', 'registered_ordinary'):
        result['original_'+family] = dict(family=family, parameters=config(family), options={})
        p = config(family); p['initial_heading_std'] = .08
        result['repaired_'+family] = dict(family=family, parameters=p, options=dict(
            course=asdict(CourseParameters()), completion=asdict(CompletionParameters())))
    return result


def plan():
    previous = json.loads((PREVIOUS/'frozen.json').read_text(encoding='utf8'))
    return dict(methods=methods(), tasks=previous['tasks'], table=previous['table'],
        navigator=previous['navigator'], physics_seeds=[18201, 18202, 18203, 18204, 18205],
        observation_contract='Same delayed XY, identity-bearing packets, gyro and causal past commands. No absolute yaw, landmark coordinates, event labels, or evaluation truth.',
        assumptions='Forward gentle turns have limited lateral slip. Course is an ordinary model constraint, not a new sensor or biological mechanism. Initial mean remains zero with wider .08 rad uncertainty.',
        evaluation='Unchanged true goal: .05 m, .10 rad, speed .04 m/s, yaw .08 rad/s, continuous .6 s; deadline 45 s. Physical contact at 1 kHz, clearance at 50 Hz. Completion margins change only the reported stopping decision.',
        scope='New seeds on three previously seen scene families. No unseen-map, hardware or calibrated safety-probability claim.',
        selection='One engineering course configuration, no grid search. Development reuses viewed previous validation. Freeze before new seeds; retain all outcomes.',
        videos='Save actual qpos every other control step for seed 18201, all methods and tasks; render after execution without another simulation episode.')


def run(job):
    folder, label, item, task, seed, protocol, video = job
    return navigate((folder, item['family'], task, seed, protocol['table'],
        item['parameters'], protocol['navigator']), dict(item['options'], label=label, record_video=video))


def replay(root):
    folder = root/'replay'; folder.mkdir(parents=True, exist_ok=False)
    configurations = methods()
    configurations['prior_only_registered'] = dict(family='registered_ordinary',
        parameters=dict(config('registered_ordinary'), initial_heading_std=.08), options={})
    sources = sorted((PREVIOUS/'validate_physics').glob('registered_ordinary_*.npz'))
    save_json(folder/'protocol.json', dict(methods=configurations, sources=list(map(str, sources)),
        scope='Previously viewed physical recordings; estimator development only, not fresh navigation.'))
    rows = []
    for source in sources:
        with np.load(source) as a:
            commands = np.vstack([np.zeros((2, 2)), a['command']])
        for label, item in configurations.items():
            estimator = model(item['family'], item['parameters'])
            motion = MotionHeading(CourseParameters(**item['options']['course'])) if 'course' in item['options'] else None
            trace = []; start = time.perf_counter()
            for step, gyro, packets, position, velocity, truth in replay_inputs(source):
                estimate(estimator, item['family'], gyro, packets, step, position, velocity)
                if motion is not None:
                    motion.update(estimator, gyro, position, commands[max(0, step-1)], step)
                if position is not None:
                    trace.append([step*DT, wrap(estimator.heading-truth), estimator.covariance[0, 0], estimator.x[1]])
            trace = np.asarray(trace)
            target = folder/f'{label}_{source.stem}.npz'
            np.savez_compressed(target, trace=trace)
            rows.append(dict(method=label, source=str(source), output=str(target), samples=len(trace),
                heading_rmse_rad=float(np.sqrt(np.mean(trace[:, 1]**2))),
                two_sigma_coverage=float(np.mean(abs(trace[:, 1]) <= 2*np.sqrt(trace[:, 2]))),
                final_heading_error_rad=float(trace[-1, 1]), wall_seconds=time.perf_counter()-start,
                course_count=motion.accepted if motion else 0))
    save_json(folder/'episodes.json', rows)
    for label in configurations:
        values = [r for r in rows if r['method'] == label]
        print(label, 'RMSE', np.mean([r['heading_rmse_rad'] for r in values]),
              'coverage', np.mean([r['two_sigma_coverage'] for r in values]))


def physics(root, stage, workers):
    protocol = json.loads((root/'frozen.json').read_text(encoding='utf8')) if stage == 'validate' else plan()
    folder = root/stage; folder.mkdir(parents=True, exist_ok=False)
    labels = list(protocol['methods']) if stage == 'validate' else [m for m in protocol['methods'] if m.startswith('repaired_')]
    seeds = protocol['physics_seeds'] if stage == 'validate' else [17201]
    save_json(folder/'protocol.json', dict(protocol=protocol, labels=labels, seeds=seeds,
        stage='independent fixed parameters' if stage == 'validate' else 'development, known previous failure seed'))
    jobs = [(folder, label, protocol['methods'][label], task, seed, protocol,
             seed == protocol['physics_seeds'][0] if stage == 'validate' else True)
            for seed in seeds for task in protocol['tasks'] for label in labels]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, jobs))
    save_json(folder/'episodes.json', rows)


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    if (root/'frozen.json').exists(): raise FileExistsError(root/'frozen.json')
    save_json(root/'frozen.json', plan())
    target = root/'frozen_code'; target.mkdir()
    for name in ('transient_persistent/registered_mapping.py', 'transient_persistent/sensory_mapping.py',
                 'transient_persistent/motion_heading.py', 'common/go2w/completion.py',
                 'channel_competition/mapping_experiment.py', 'channel_competition/navigation_reliability.py'):
        shutil.copy2(HERE.parent/name, target/Path(name).name)
    print('Frozen protocol and source snapshots:', root)


def report(root):
    stages = {p.parent.name: json.loads(p.read_text(encoding='utf8')) for p in root.glob('*/episodes.json')}
    physical = [r for rows in stages.values() for r in rows if 'simulated_seconds' in r]
    validation = stages['validate']
    uncertainty = []
    for r in physical:
        with np.load(r['source']) as a:
            uncertainty.append(dict(method=r['method'], task=r['task'], seed=r['seed'],
                stage=Path(r['source']).parent.name,
                coverage=float(np.mean(abs(a['heading_error']) <= 2*np.sqrt(a['heading_variance']))),
                final_estimation_error_rad=float(a['heading_error'][-1]), final_true_dwell_s=float(a['true_dwell_s'][-1])))
    failures = [dict(r, **next(u for u in uncertainty if (u['method'], u['task'], u['seed'], u['stage']) ==
                (r['method'], r['task'], r['seed'], Path(r['source']).parent.name))) for r in physical if not r['safe_completed']]
    replay_rows = stages.get('replay', [])
    result = dict(frozen=json.loads((root/'frozen.json').read_text(encoding='utf8')), stages=stages,
        validation=mapping_summary(validation), by_task={task: mapping_summary([r for r in validation if r['task'] == task])
            for task in sorted({r['task'] for r in validation})},
        episode_rate_intervals=episode_rate_intervals(validation),
        paired={family: paired_safety_efficiency(validation, 'repaired_'+family, 'original_'+family)
                for family in ('mapping_ekf', 'registered_ordinary')},
        uncertainty=uncertainty, failures=failures,
        cost=dict(new_physical_episodes=len(physical), validation_episodes=len(validation),
            development_episodes=len(physical)-len(validation),
            physical_simulated_seconds=sum(r['simulated_seconds'] for r in physical),
            physical_control_samples=sum(r['control_samples'] for r in physical),
            episode_wall_seconds=sum(r['wall_seconds'] for r in physical),
            offline_replays=len(replay_rows), replay_samples=sum(r['samples'] for r in replay_rows),
            replay_wall_seconds=sum(r['wall_seconds'] for r in replay_rows),
            new_calibration_episodes=0, reused_body_calibration_episodes=6, gradient_updates=0,
            external_policy_parameters=195984, external_pretraining_cost=None, monetary_cost=None,
            note='Replay uses 9 previously viewed trajectories. Wall seconds sum per episode, including snapshots but excluding later video rendering. Costs unknown are not zero.'),
        videos=[str(p.resolve()) for p in sorted((root/'videos').glob('*.mp4'))],
        video_rendering=[json.loads(p.read_text(encoding='utf8')) for p in sorted((root/'videos').glob('*.json'))],
        analysis_note='The post-run report keeps final estimation error separate from true goal-heading error. Coverage is a per-trajectory diagnostic, not independent frame samples or a calibrated probability.')
    destination = root/'report.json'
    save_json(destination, result)
    print(json.dumps(result['validation'], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('replay', 'pilot', 'pilot_filtered', 'freeze', 'validate', 'report'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.stage in ('pilot', 'pilot_filtered', 'validate'): physics(args.root, args.stage, args.workers)
    else: globals()[args.stage](args.root)


if __name__ == '__main__': main()
