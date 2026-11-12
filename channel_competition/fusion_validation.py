"""Prospective fixed-parameter validation of the existing information-value gate.

This module only specifies held-out cases and aggregates their results. It calls
the existing physical runner without changing any estimation or control rule.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import mujoco
import numpy as np
import torch

from common.experiment import save_json
from common.go2w.navigation import SensorConfig, LocalModule, COMMAND_LOW, COMMAND_HIGH
from common.go2w.obstacle_navigation import Detour, CapabilityNavigator
from transient_persistent.heading import HeadingParameters
from channel_competition.fusion_experiment import (
    HERE, batch, calibration_table, recovery_diagnostics, summarize,
)


def holdout_tasks():
    """Two new geometries, factorial transfer, repeated changes and drift."""
    def event(kind, onset, duration, value, source=0):
        return dict(kind=kind, onset=onset, duration=duration, value=value, source=source)

    tasks = []
    for label, mirror, scale, onset, duration, offset, source, gain in (
        ('a', 1, .97, 2.8, 6.4, -.48, 1, .28),
        ('b', -1, 1.03, 4.2, 8.6, .58, 0, .19),
    ):
        cue = event('cue', onset, duration, offset, source)
        drive = event('drive', onset, duration, gain)
        for condition, events in (('clean', []), ('cue', [cue]), ('drive', [drive]), ('joint', [cue, drive])):
            tasks.append(dict(name=f'fixed_{label}_{condition}', stratum='factorial_transfer',
                condition=condition, mirror=mirror, scale=scale, events=events))
        if label == 'a':
            changes = [event('drive', 2.6, 4.9, .24), event('cue', 5.3, 8.1, .52, 0),
                       event('drive', 12., 4.9, .18), event('cue', 13.4, 4.9, -.46, 1)]
            boundary = [event('drift', 2.9, 11.1, .032), event('drive', 4.6, 7.7, .24)]
        else:
            changes = [event('cue', 2.6, 4.9, -.52, 1), event('drive', 5.3, 8.1, .24),
                       event('cue', 12., 4.9, .46, 0), event('drive', 13.4, 4.9, .18)]
            boundary = [event('drift', 4.1, 10.3, -.038), event('drive', 5.8, 7.7, .18)]
        for condition, stratum, events in (('interleaved', 'unseen_combinations', changes),
                                            ('correlated', 'correlated_boundary', boundary)):
            tasks.append(dict(name=f'fixed_{label}_{condition}', stratum=stratum,
                condition=condition, mirror=mirror, scale=scale, events=events))
    return tasks


def fixed_parameters(settings, table):
    navigator = CapabilityNavigator(Detour(), **settings)
    return dict(speed=settings, conservative_cruise_mps=.30, capability_table=table,
        heading_method='adaptive', heading=asdict(HeadingParameters(process_variance=1e-6, reliability_tau=.3)),
        localization=asdict(SensorConfig()), landmark=dict(period_steps=2, delay_steps=2, noise_std_rad=.03),
        gyro_std_rps=.008, pi=LocalModule('pi').metadata(), tracker=navigator.tracker.parameters,
        terminal=navigator.tracker.terminal_parameters, command_low=COMMAND_LOW.tolist(),
        command_high=COMMAND_HIGH.tolist(), friction=.8, physics_step_s=.001, control_step_s=.02,
        timeout_s=45., true_settle_s=.6,
        policy='common/go2w/vendor/policy/policy.pt; unchanged pretrained weights; no training',
        scope='Hyperparameters, calibration and controller are fixed. Online filter, PI and navigation states update by the existing rules. No independent online body estimator.')


def prepare(root):
    evidence = json.loads((HERE/'fusion_results.json').read_text(encoding='utf-8'))
    settings = evidence['selected']['settings']
    table = calibration_table(evidence['stages']['calibrate']['episodes'])
    tasks, seeds = holdout_tasks(), list(range(14201, 14209))
    old_seeds = {r['seed'] for stage in evidence['stages'].values() for r in stage['episodes']}
    assert not old_seeds.intersection(seeds)
    clearance = {}
    for mirror, scale in dict.fromkeys((t['mirror'], t['scale']) for t in tasks):
        path = Detour(mirror, scale)
        margin = min(path.clearance(p) for p in path.pose)
        assert margin > .05, 'Reference geometry violates the unchanged safety margin.'
        clearance[f'{mirror}:{scale}'] = float(margin)
    plan = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        purpose='New prospective validation after the prior 170 episodes; no retuning, new calibration or method selection.',
        source_evidence='channel_competition/fusion_results.json', historical_executed_episodes=evidence['cost']['episodes'],
        reused_calibration_episodes=6, methods=evidence['protocol']['methods'], tasks=tasks, seeds=seeds,
        planned_episodes=len(tasks)*len(seeds)*len(evidence['protocol']['methods']),
        fixed=fixed_parameters(settings, table), inherited_measurement_contract=evidence['protocol'],
        reference_clearance_m=clearance,
        primary_comparisons=[['body_truth', 'ordinary'], ['both_truth', 'sense_truth']],
        secondary_comparisons=[['sense_truth', 'ordinary'], ['conservative', 'ordinary']],
        primary_metrics=['safe_completed', 'safe_penalized_time_s'],
        secondary_metrics=['completed', 'collision', 'safety_violation', 'path_efficiency', 'heading_rmse_rad',
                           'speed_rmse_mps', 'worst_task_safe_success', 'recovery', 'runtime'],
        inference=dict(bootstrap_seed=14301, bootstrap_repetitions=10000,
            unit='Resample whole paired seed blocks, preserving all tasks and methods within each seed.',
            interpretation='95% percentile intervals describe noise/initial-state variability on these 12 fixed cases. Eight seed blocks and two map geometries do not establish population-level or hardware generalization. No significance claim from zero-width intervals.'),
        independence='Task numbers, seeds and compound schedules were fixed before this batch. The task families were chosen using prior findings; this is prospective parameter transfer, not a blind external benchmark. No optional stopping or result-based case exclusion.',
        mismatch_rule='If implementation or measurement requires a fix, retain this batch as diagnostic; do not tune on it and call a rerun independent.',
        runtime=dict(python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__, torch=torch.__version__))
    root.mkdir(parents=True, exist_ok=False)
    save_json(root/'plan.json', plan)
    print(json.dumps(dict(planned_episodes=plan['planned_episodes'], seeds=seeds, settings=settings,
                         reference_clearance_m=clearance), indent=2), flush=True)


def paired_effects(rows, comparisons, seeds, repetitions=10000, random_seed=14301):
    """Method-minus-reference effects, with whole paired seeds as blocks."""
    tasks = list(dict.fromkeys(r['task'] for r in rows))
    lookup = {(r['method'], r['task'], r['seed']): r for r in rows}
    draws = np.random.default_rng(random_seed).integers(0, len(seeds), (repetitions, len(seeds)))
    effects = []
    for method, reference in comparisons:
        per_seed = []; wins = losses = 0
        for seed in seeds:
            differences = []
            for task in tasks:
                a, b = lookup[method, task, seed], lookup[reference, task, seed]
                wins += bool(a['safe_completed'] and not b['safe_completed'])
                losses += bool(b['safe_completed'] and not a['safe_completed'])
                cost_a = a['elapsed_s'] if a['safe_completed'] else 45.
                cost_b = b['elapsed_s'] if b['safe_completed'] else 45.
                differences.append([float(a['safe_completed'])-float(b['safe_completed']), cost_a-cost_b])
            per_seed.append(np.mean(differences, axis=0))
        per_seed = np.asarray(per_seed)
        interval = np.quantile(per_seed[draws].mean(axis=1), [.025, .975], axis=0)
        effects.append(dict(method=method, reference=reference, pairs=len(tasks)*len(seeds),
            safe_success_difference=float(per_seed[:, 0].mean()), safe_success_interval=interval[:, 0].tolist(),
            safe_penalized_time_difference_s=float(per_seed[:, 1].mean()), time_interval_s=interval[:, 1].tolist(),
            safe_success_wins=wins, safe_success_losses=losses,
            signs='Positive success difference and negative time difference favor method. Intervals are conditional on the fixed task suite.'))
    return effects


def report(root, output):
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    rows = json.loads((root/'validation'/'episodes.json').read_text(encoding='utf-8'))
    run = json.loads((root/'run.json').read_text(encoding='utf-8'))
    comparisons = plan['primary_comparisons']+plan['secondary_comparisons']
    result = dict(plan=plan, run=run, episodes=rows, summary=summarize(rows),
        by_stratum={s: summarize([r for r in rows if r['spec']['stratum'] == s])
                    for s in dict.fromkeys(t['stratum'] for t in plan['tasks'])},
        by_task={t['name']: summarize([r for r in rows if r['task'] == t['name']]) for t in plan['tasks']},
        paired_comparisons=paired_effects(rows, comparisons, plan['seeds']),
        recovery=recovery_diagnostics(rows),
        cost=dict(episodes=len(rows), simulated_seconds=sum(r['simulated_seconds'] for r in rows),
            episode_wall_seconds=sum(r['wall_seconds'] for r in rows), control_samples=sum(r['control_samples'] for r in rows),
            fallen=sum(r['fallen'] for r in rows), new_calibration_episodes=0, new_parameter_search_episodes=0,
            new_gradient_updates=0, reused_calibration_episodes=plan['reused_calibration_episodes'],
            previous_executed_episodes=plan['historical_executed_episodes'], external_pretraining_cost='unknown'),
        limitations='Five existing diagnostic comparators only. No new neural method, online body estimation, route selection, active identification or hardware validation. PI residual is not necessarily unnecessary control.')
    result['paired_clean_costs'] = []
    clean = {(r['method'], r['seed'], r['spec']['mirror']): r for r in rows if r['spec']['condition'] == 'clean'}
    for row in rows:
        if row['spec']['condition'] == 'clean': continue
        baseline = clean[row['method'], row['seed'], row['spec']['mirror']]
        cost = row['elapsed_s'] if row['safe_completed'] else 45.
        base_cost = baseline['elapsed_s'] if baseline['safe_completed'] else 45.
        result['paired_clean_costs'].append(dict(method=row['method'], task=row['task'], seed=row['seed'],
            added_safe_penalized_time_s=cost-base_cost, added_path_length_m=row['path_length_m']-baseline['path_length_m']))
    result['failures'] = [dict(method=r['method'], task=r['task'], seed=r['seed'], completed=r['completed'],
        collision=r['collision'], safety_violation=r['safety_violation'], reported_complete=r['reported_complete'],
        final_position_error_m=r['final_position_error_m'], final_heading_error_rad=r['final_heading_error_rad'])
        for r in rows if not r['safe_completed']]
    output.mkdir(parents=True, exist_ok=True)
    save_json(output/'fusion_fixed_results.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    methods = plan['methods']; labels = [m.replace('_', '\n') for m in methods]
    strata = list(result['by_stratum'])
    for i, stratum in enumerate(strata):
        values = result['by_stratum'][stratum]
        axes[0].bar(np.arange(len(methods))+(i-1)*.25,
            [r['safe_completed']/r['episodes'] for r in values], width=.25, label=stratum.replace('_', ' '))
    axes[0].set(xticks=np.arange(len(methods)), xticklabels=labels, ylabel='Safe goal success', ylim=(0, 1.05))
    axes[0].legend(fontsize=7, loc='lower center', bbox_to_anchor=(.5, 1.02))
    axes[1].bar(labels, [r['safe_penalized_time_s'] for r in result['summary']])
    axes[1].set(ylabel='Time; unsafe/failure = 45 s')
    matrix = np.array([[r['safe_completed']/r['episodes'] for r in result['by_task'][t['name']]] for t in plan['tasks']])
    axes[2].imshow(matrix, vmin=0, vmax=1, cmap='RdYlGn', aspect='auto')
    axes[2].set(xticks=range(len(methods)), xticklabels=labels, yticks=range(len(plan['tasks'])),
                yticklabels=[t['name'].removeprefix('fixed_') for t in plan['tasks']], title='Safe successes / 8 seeds')
    for i, row in enumerate(matrix):
        for j, value in enumerate(row): axes[2].text(j, i, str(round(value*len(plan['seeds']))), ha='center', va='center', fontsize=8)
    for ax in axes[:2]: ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(output/'fusion_fixed_comparison.png', dpi=150); plt.close(fig)
    print(json.dumps(dict(cost=result['cost'], summary=result['summary'], paired_comparisons=result['paired_comparisons']), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'run', 'report'), required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare': prepare(args.root); return
    if args.stage == 'run':
        plan = json.loads((args.root/'plan.json').read_text(encoding='utf-8'))
        frozen = plan['fixed']; settings, table = frozen['speed'], frozen['capability_table']
        assert fixed_parameters(settings, table) == frozen, 'Parameters changed after preparation.'
        run = dict(started_at_utc=datetime.now(timezone.utc).isoformat(), parameters_match_before=True)
        save_json(args.root/'run.json', run)
        start = time.perf_counter()
        rows = batch(args.root/'validation', plan['methods'], plan['tasks'], plan['seeds'], table, settings, args.workers)
        run.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), batch_wall_seconds=time.perf_counter()-start,
            executed_episodes=len(rows), parameters_match_after=fixed_parameters(settings, table) == frozen)
        save_json(args.root/'run.json', run)
        assert run['parameters_match_after'], 'Parameters changed during validation.'
    report(args.root, args.output or args.root)


if __name__ == '__main__': main()
