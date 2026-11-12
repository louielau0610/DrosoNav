"""Selective remapping and memory recall on the existing repaired navigation.

Only detector calibration changes are added to existing maps/visibility/body
conditions. Event schedules stay in sensing/evaluation; methods see packets.
"""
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
from transient_persistent.registered_mapping import RegisteredParameters, make_registered
from transient_persistent.cross_cue_mapping import CrossCueParameters
from transient_persistent.motion_heading import MotionHeading, CourseParameters
from channel_competition.mapping_revision import replay_inputs
from channel_competition.mapping_experiment import cue_offsets, mapping_summary
from channel_competition.navigation_reliability import run, methods as reliable_methods
from channel_competition.joint_experiment import episode_rate_intervals, paired_safety_efficiency

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE/'results/navigation_reliability_01'
METHODS = ('single_map', 'context_bank', 'contrast_recall', 'familiar_recall')


def configuration(label, walk=1e-7):
    family = 'registered_ordinary' if label in ('single_map', 'context_bank') else 'registered_cross'
    p = (RegisteredParameters(initial_heading_std=.08, mapping_walk=walk,
                              maximum_contexts=1 if label == 'single_map' else 2)
         if family == 'registered_ordinary' else CrossCueParameters(initial_heading_std=.08,
              mapping_walk=walk, anchor_rule='familiar' if label == 'familiar_recall' else 'innovation'))
    options = reliable_methods()['repaired_registered_ordinary']['options']
    return dict(family=family, parameters=asdict(p), options=dict(options, recall_diagnostics=True))


def tasks():
    old = json.loads((PREVIOUS/'frozen.json').read_text(encoding='utf8'))['tasks']
    def cycle(identity):
        return [dict(identity=identity, start=a, end=b, offset=.35, coordinate='route_x')
                for a, b in ((2.1, 2.7), (6.15, 6.75))]
    return [dict(old[2], name='stable', original_task=old[2]['name']),
            dict(old[0], name='newer_cue_cycle', original_task=old[0]['name'], cue_events=cycle('tag42')),
            dict(old[0], name='familiar_cue_cycle', original_task=old[0]['name'], cue_events=cycle('tag17')),
            dict(old[1], name='coupled_cycle', original_task=old[1]['name'], cue_events=cycle('tag42'))]


def plan(configurations):
    old = json.loads((PREVIOUS/'frozen.json').read_text(encoding='utf8'))
    return dict(methods=configurations, tasks=tasks(), table=old['table'], navigator=old['navigator'],
        physics_seeds=[19201, 19202, 19203, 19204],
        hypothesis='Relative cue contrast can prevent a changed cue from teaching its own heading reference; stored contexts may then be recalled. Familiarity prior is a separate falsifiable engineering abstraction of a physiological principle.',
        biology='Basnak et al. 2025: familiarity-dependent cue influence/remapping. No new measured MaleCNS connections or full-rate plasticity reproduction; ordinary likelihood with the same experience prior is computationally equivalent.',
        selection='Three mapping process noises per method; choose minimum worst-task replay heading RMSE, no weighted navigation score. All methods get the same search budget. No tuning on independent physics.',
        scope='Same known map/visibility families, spatial detector-offset cycles and nominal/gain-reduced drive. Abstract bearing-detector bias, not rendered camera or moving physical landmarks.',
        inputs='Same delayed XY, bearings/IDs, gyro and past commands. No offsets, future events, true pose, or context labels enter estimators.',
        evaluation=old['evaluation'],
        videos='Record full qpos for the first validation seed, all methods/tasks; render a declared informative pair after the complete batch.')


def replay(root):
    folder = root/'replay'; folder.mkdir(parents=True, exist_ok=False)
    jobs = [(label, walk, spec) for label in METHODS for walk in (1e-7, 2e-5, 2e-4) for spec in tasks()]
    save_json(folder/'protocol.json', dict(plan=plan({}), mapping_walks=[1e-7, 2e-5, 2e-4],
        jobs=len(jobs), source_seed=18201, scope='Same viewed physical recordings with detector offsets injected at acquisition. Replay is not closed-loop navigation.'))
    rows = []
    for label, walk, spec in jobs:
        source = PREVIOUS/'validate'/f'repaired_registered_ordinary_{spec["original_task"]}_s18201.npz'
        with np.load(source) as a:
            commands = np.vstack([np.zeros((2, 2)), a['command']])
            truth_positions = a['pose'][:, :2].copy()
        item = configuration(label, walk)
        estimator = make_registered(item['family'], item['parameters'])
        motion = MotionHeading(CourseParameters(**item['options']['course']))
        trace = []; started = time.perf_counter()
        for step, gyro, packets, position, velocity, heading_truth in replay_inputs(source):
            if packets:
                stamp = packets[0]['step']
                acquired = truth_positions[stamp-3] if stamp >= 3 else np.zeros(2)
                offsets = cue_offsets(spec.get('cue_events', []), stamp*DT, acquired, spec.get('scale', 1.))
                for o in packets[0]['observations']:
                    o['bearing'] = float(wrap(o['bearing']+offsets.get(o['identity'], 0.)))
            estimator.update(gyro, packets, step, position, velocity)
            motion.update(estimator, gyro, position, commands[max(0, step-1)], step)
            if position is not None:
                trace.append([step*DT, wrap(estimator.heading-heading_truth), estimator.covariance[0, 0],
                    estimator.creations, estimator.retrievals, estimator.last.get('contrast_conflicts', 0),
                    estimator.last.get('familiar_decisions', 0)])
        trace = np.asarray(trace)
        output = folder/f'{label}_q{walk:g}_{spec["name"]}.npz'
        np.savez_compressed(output, trace=trace)
        rows.append(dict(method=label, walk=walk, task=spec['name'], source=str(source), output=str(output),
            samples=len(trace), heading_rmse_rad=float(np.sqrt(np.mean(trace[:, 1]**2))),
            max_heading_error_rad=float(abs(trace[:, 1]).max()), diagnostics=estimator.last,
            wall_seconds=time.perf_counter()-started))
    save_json(folder/'episodes.json', rows)
    save_json(folder/'equivalence.json', compare_replay(rows))
    scores = {label: {str(walk): max(r['heading_rmse_rad'] for r in rows if r['method']==label and r['walk']==walk)
                     for walk in (1e-7, 2e-5, 2e-4)} for label in METHODS}
    chosen = {label: configuration(label, float(min(scores[label], key=scores[label].get))) for label in METHODS}
    save_json(root/'selected.json', dict(methods=chosen, scores=scores, criterion='Minimum worst-task replay heading RMSE.'))
    print(json.dumps(scores, indent=2))


def physics(root, stage, workers):
    protocol = (json.loads((root/'frozen.json').read_text(encoding='utf8')) if stage=='validate' else
                plan(json.loads((root/'selected.json').read_text(encoding='utf8'))['methods']))
    folder = root/stage; folder.mkdir(parents=True, exist_ok=False)
    seeds = protocol['physics_seeds'] if stage=='validate' else [18201]
    save_json(folder/'protocol.json', dict(plan=protocol, seeds=seeds, stage=stage))
    jobs = [(folder, label, item, task, seed, protocol, seed==seeds[0])
            for seed in seeds for task in protocol['tasks'] for label, item in protocol['methods'].items()]
    with ProcessPoolExecutor(max_workers=workers) as pool: rows = list(pool.map(run, jobs))
    save_json(folder/'episodes.json', rows)


def freeze(root):
    if (root/'frozen.json').exists(): raise FileExistsError(root/'frozen.json')
    selected = json.loads((root/'selected.json').read_text(encoding='utf8'))
    protocol = plan({label:selected['methods'][label] for label in ('single_map','context_bank')})
    protocol['prototype_methods'] = selected['methods']
    protocol['prototype_decision'] = ('All four prototypes completed four development cases safely. The familiarity prior changed zero anchors in all 48 replay runs and its physical trajectories match ordinary contrast selection. Contrast selection had no stable navigation increment over the existing bank. Do not broaden/tune that candidate; independently verify the ordinary overwrite-versus-recall tradeoff only.')
    save_json(root/'frozen.json', protocol)
    folder = root/'frozen_code'; folder.mkdir()
    for name in ('transient_persistent/cross_cue_mapping.py', 'transient_persistent/registered_mapping.py',
                 'transient_persistent/motion_heading.py', 'common/go2w/completion.py',
                 'common/go2w/landmark_sensing.py', 'channel_competition/mapping_experiment.py',
                 'channel_competition/selective_recall.py'):
        shutil.copy2(HERE.parent/name, folder/Path(name).name)
    print('Frozen:', root)


def transitions(row):
    """Evaluation windows only. IDs describe reads, not correctness or biology."""
    with np.load(row['source']) as a:
        errors = a['heading_error']; time_axis = a['time']
        result = []
        for column, identity in enumerate(('tag17', 'tag42')):
            deliveries = []
            delivered_values = np.full(len(time_axis), np.nan)
            for sample in a['sensor_replay']:
                if int(sample[2]) < 0 or not np.isfinite(sample[3+column]): continue
                stamp, step = int(sample[2]), int(sample[0])
                offset = a['cue_offsets'][stamp-2,column] if stamp >= 2 else 0.
                deliveries.append((step*DT,float(offset)))
                k = int(np.searchsorted(time_axis, step*DT-1e-9))
                if step*DT >= time_axis[0]-1e-9 and k < len(time_axis):
                    delivered_values[k] = offset
            changes = [(t,value) for i,(t,value) in enumerate(deliveries)
                       if i and value != deliveries[i-1][1]]
            for number,(t,value) in enumerate(changes):
                stop = changes[number+1][0] if number+1<len(changes) else time_axis[-1]+DT
                window = (time_axis >= t-1e-9)&(time_axis < min(t+2.,stop))
                active = a['active_contexts'][:,column]
                eligible = np.flatnonzero((time_axis>=t-1e-9)&(time_axis<stop)&(active>=0))
                previous_same = np.flatnonzero((time_axis<t-1e-9)&(delivered_values==value)&(active>=0))
                previous_id = int(active[previous_same[-1]]) if len(previous_same) else None
                read_time = float(time_axis[eligible[0]]) if len(eligible) else stop
                received = sum(t-1e-9 <= delivery <= read_time+1e-9 for delivery, _ in deliveries)
                result.append(dict(identity=identity,onset=bool(value!=0),time_s=float(t),
                    heading_rmse_next2s=float(np.sqrt(np.mean(errors[window]**2))) if window.any() else None,
                    next_read_delay_s=float(time_axis[eligible[0]]-t) if len(eligible) else None,
                    previous_context_for_same_offset=previous_id,
                    next_read_context=int(active[eligible[0]]) if len(eligible) else None,
                    observations_until_read=received if len(eligible) else None,
                    observations_without_read=received if not len(eligible) else None,
                    reused_previous_context=bool(len(eligible) and previous_id is not None and int(active[eligible[0]])==previous_id)))
        return result


def report(root):
    stages = {p.parent.name: json.loads(p.read_text(encoding='utf8')) for p in root.glob('*/episodes.json')}
    physical = [r for rows in stages.values() for r in rows if 'simulated_seconds' in r]
    validation = stages.get('validate', [])
    replay_rows = stages.get('replay', [])
    actual_arrivals = []
    for row in physical:
        with np.load(row['source']) as a:
            arrived = np.flatnonzero(a['true_dwell_s'] >= .6-1e-9)
            actual_arrivals.append(dict(method=row['method'],task=row['task'],seed=row['seed'],
                stage=Path(row['source']).parent.name, physically_arrived=bool(len(arrived)),
                first_true_arrival_s=float(a['time'][arrived[0]]+DT) if len(arrived) else None,
                reported_complete=row['reported_complete'], final_true_dwell_s=float(a['true_dwell_s'][-1]),
                final_heading_bound_rad=float(a['heading_bound_rad'][-1]),
                final_heading_std_rad=float(np.sqrt(a['heading_variance'][-1]))))
    paired_actual = None
    if validation:
        lookup = {(r['method'],r['task'],r['seed']):r for r in actual_arrivals if r['stage']=='validate'}
        seeds = sorted({r['seed'] for r in validation})
        differences = [[lookup['context_bank',task,seed]['first_true_arrival_s']-
                        lookup['single_map',task,seed]['first_true_arrival_s']
                        for task in sorted({r['task'] for r in validation})
                        if lookup['context_bank',task,seed]['physically_arrived']
                        and lookup['single_map',task,seed]['physically_arrived']] for seed in seeds]
        blocks = np.array([[sum(values),len(values)] for values in differences])
        boot = blocks[np.random.default_rng(19301).integers(0,len(seeds),(10000,len(seeds)))].sum(axis=1)
        valid = boot[:,1]>0
        paired_actual = dict(pairs=int(blocks[:,1].sum()), seed_blocks=len(seeds),
            mean_difference_s=float(blocks[:,0].sum()/blocks[:,1].sum()) if blocks[:,1].sum() else None,
            interval_95_s=np.quantile(boot[valid,0]/boot[valid,1],[.025,.975]).tolist() if valid.any() else None,
            scope='Retrospective time to first .6 s true goal dwell, separate from the frozen declared-completion endpoint. Seed-block interval conditional on these fixed tasks.')
    result = dict(selected=json.loads((root/'selected.json').read_text(encoding='utf8')), stages=stages,
        frozen=json.loads((root/'frozen.json').read_text(encoding='utf8')) if (root/'frozen.json').exists() else None,
        validation=mapping_summary(validation) if validation else [],
        by_task={task: mapping_summary([r for r in validation if r['task']==task])
                 for task in sorted({r['task'] for r in validation})},
        paired={'context_bank_versus_single_map': paired_safety_efficiency(validation,'context_bank','single_map')} if validation else {},
        episode_intervals=episode_rate_intervals(validation) if validation else [],
        transition_diagnostics=[dict(method=r['method'],task=r['task'],seed=r['seed'],windows=transitions(r)) for r in validation],
        failures=[r for r in physical if not r['safe_completed']],
        actual_arrival_diagnostics=actual_arrivals,
        paired_retrospective_true_dwell=paired_actual,
        compatibility=json.loads((root/'compatibility.json').read_text(encoding='utf8')) if (root/'compatibility.json').exists() else None,
        replay_comparison=compare_replay(replay_rows),
        prototype_comparison=json.loads((root/'prototype_comparison.json').read_text(encoding='utf8')) if (root/'prototype_comparison.json').exists() else None,
        cost=dict(new_physical_episodes=len(physical), development_episodes=len(physical)-len(validation), validation_episodes=len(validation),
            physical_simulated_seconds=sum(r['simulated_seconds'] for r in physical),
            physical_control_samples=sum(r['control_samples'] for r in physical),
            episode_wall_seconds=sum(r['wall_seconds'] for r in physical),
            replay_runs=len(replay_rows), replay_samples=sum(r['samples'] for r in replay_rows),
            replay_wall_seconds=sum(r['wall_seconds'] for r in replay_rows),
            searched_configurations_per_method=3, new_calibration_episodes=0, reused_calibration_episodes=6,
            gradient_updates=0, external_pretraining_cost=None, monetary_cost=None),
        videos=[json.loads(p.read_text(encoding='utf8')) for p in sorted((root/'videos').glob('*.json'))],
        limitations='Inherited completion requires both a controller declaration and true dwell. Separate retrospective physical arrival from failure to declare; two-sigma bounds are not calibrated safety probabilities. Transition windows are conditional on each trajectory, and read latency is not a correctness guarantee. Familiarity-guided anchoring is an engineered prior, not a unique neural computation.')
    target = root/'report.json'
    save_json(target,result)
    print(json.dumps(result['validation'],indent=2))


def compare_replay(rows):
    """Compare saved shared-input traces without another estimator run."""
    lookup = {(r['method'], r['walk'], r['task']): r for r in rows}
    result = []
    for row in rows:
        if row['method'] != 'context_bank': continue
        traces = {}
        for label in ('context_bank', 'contrast_recall', 'familiar_recall'):
            with np.load(lookup[label, row['walk'], row['task']]['output']) as a:
                traces[label] = a['trace']
        result.append(dict(walk=row['walk'], task=row['task'],
            contrast_vs_bank_max_heading_difference=float(np.max(np.abs(wrap(
                traces['contrast_recall'][:, 1]-traces['context_bank'][:, 1])))),
            familiar_vs_contrast_max_heading_difference=float(np.max(np.abs(wrap(
                traces['familiar_recall'][:, 1]-traces['contrast_recall'][:, 1])))),
            familiar_decisions=int(traces['familiar_recall'][-1, 6])))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('replay','pilot','freeze','validate','report'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.stage in ('pilot','validate'): physics(args.root,args.stage,args.workers)
    else: globals()[args.stage](args.root)


if __name__=='__main__': main()
