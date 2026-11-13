"""Recompute episode metrics and causal diagnostics from saved data only."""
import argparse
import json
from pathlib import Path
import numpy as np
from .experiment import metrics, write_json
from .models import RateMemory


def interaction_details(row):
    a = np.load(row['source'])
    from common.go2w.coordination_task import FOOTPRINT
    from common.go2w.dynamic_navigation import DynamicCourse
    objects = DynamicCourse(row['spec']).actors
    front = a['pose'][:, 0]+FOOTPRINT[0]*abs(np.cos(a['pose'][:, 2]))+FOOTPRINT[1]*abs(np.sin(a['pose'][:, 2]))
    result = {}
    for j, name in enumerate(('crossing', 'occupying')):
        approach = np.flatnonzero(front >= a['actor_centers'][:, j, 0]-objects[j]['half_size'][0]-1.2)
        if not len(approach):
            result[name] = dict(approach_s=None, window_observed=False)
            continue
        start = int(approach[0])
        clear = row['true_object_passages'][name]['first_tail_clear_s']
        end = len(front) if clear is None else int(np.searchsorted(a['time'], clear))
        selection = slice(start, end)
        result[name] = dict(approach_s=float(a['time'][start]), window_observed=True,
            tail_clear_s=clear, censored=clear is None,
            planned_wait_s=float(np.sum(a['mode'][selection] == 0)*.02),
            actual_stationary_s=float(np.sum(abs(a['true_twist'][selection, 0]) < .04)*.02),
            actual_reverse_s=float(np.sum(a['true_twist'][selection, 0] < -.04)*.02))
    recovering = a['recovery'].astype(bool)
    starts = np.flatnonzero(np.diff(np.r_[False, recovering].astype(int)) == 1)
    advance = (~recovering)&(a['true_twist'][:, 0] > .04)
    recovered = np.convolve(advance.astype(int), np.ones(25, dtype=int), mode='valid') == 25
    bouts = []
    for start in starts:
        candidates = np.flatnonzero(recovered & (np.arange(len(recovered)) > start))
        end = int(candidates[0]) if len(candidates) else None
        bouts.append(dict(start_s=float(a['time'][start]),
                          sustained_advance_s=float(a['time'][end]) if end is not None else None,
                          duration_s=float((end-start)*.02) if end is not None else None))
    return dict(objects=result, recovery_entries=bouts,
                definition='approach is 1.2 m before object x slab; recovery ends at start of .5 s observed advance without recovery. Object windows may overlap.')


def analyze(root):
    raw = json.loads((root/'results.json').read_text(encoding='utf-8'))
    data = dict(np.load(root/'probe_inputs.npz'))
    data['metadata'] = json.loads((root/'probe_events.json').read_text(encoding='utf-8'))
    comparisons = {}
    for name, original in raw.items():
        saved = np.load(root/f'{name}_probe.npz')
        corrected, _ = metrics(saved['logits'], data)
        scores = np.sort(saved['logits'], axis=-1)
        margin = scores[:, :, -1]-scores[:, :, -2]
        unknown = data['features'][..., 1].max(-1) == 0
        corrected['missing_readout_margin'] = dict(minimum=float(margin[unknown].min()),
                                                    median=float(np.median(margin[unknown])))
        corrected['training_wall_s'] = original['training']['training_wall_s']
        corrected['latency'] = {k: v for k, v in original['latency'].items() if k != 'samples_ms'}
        corrected['budget'] = RateMemory(name).budget() if name not in ('gru', 'gru_geometry', 'ordinary', 'legacy') else original['training']['budget']
        comparisons[name] = corrected
    stages = {}
    unique_rows = {}
    for directory in [root/'closed_loop', root/'closed_loop/causal_memory_swap', root/'closed_loop/association_revision']:
        rows_path = directory/'episodes.json'
        if not rows_path.exists():
            continue
        rows = json.loads(rows_path.read_text(encoding='utf-8'))
        from .closed_loop import summarize
        summary_rows = rows
        if directory.name == 'causal_memory_swap':
            reference = next(r for r in unique_rows.values() if r['method'] == 'split')
            summary_rows = [reference]+rows
        summary = summarize(summary_rows)
        stages[directory.name] = summary
        for row in rows:
            unique_rows[row['source']] = row
    rows = list(unique_rows.values())
    report = dict(mechanism=comparisons, physical_stages=stages,
        interaction_details={r['source']: interaction_details(r) for r in rows},
        reporting_correction='Necessary-change delays exclude blocked-pair episodes already committed to the still-valid alternative. Original results.json is preserved. Rates use episodes, not frames.',
        cost=dict(physical_episodes=len(rows), physical_simulated_s=sum(r['elapsed_s'] for r in rows),
                  physical_seconds_including_prepare=sum(r['simulated_seconds'] for r in rows),
                  physical_wall_s=sum(r['wall_seconds'] for r in rows),
                  gradient_updates=sum(r['training']['gradient_updates'] for r in raw.values()),
                  training_wall_s=sum(r['training']['training_wall_s'] for r in raw.values()),
                  unique_synthetic_sequences=96+24+48, unique_synthetic_seconds=(96+24+48)*8,
                  author_mechanism_runs=2, author_mechanism_seconds_total=48.,
                  task_counterexample_seconds_total=120.,
                  diagnostic_and_rendering_wall_s=None,
                  new_body_training=0, external_body_training_cost=None, currency_cost=None),
        conclusion='No split-population advantage established. Preserve negative integration results; do not promote to default navigation.')
    write_json(root/'analysis.json', report)
    plots(root, rows)
    return report


def plots(root, rows):
    if not rows:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for row in rows:
        if 'association_revision' in row['source'] or row['method'] == 'split_swap':
            continue
        a = np.load(row['source'])
        axes[0].plot(a['pose'][:, 0], a['pose'][:, 1], label=row['method'])
        axes[1].plot(a['time'], a['departure_remaining'], label=row['method'], alpha=.8)
    axes[0].set(xlabel='x (m)', ylabel='y (m)', title='Actual MuJoCo body trajectories')
    axes[0].axis('equal'); axes[0].legend(fontsize=8)
    axes[1].set(xlabel='time (s)', ylabel='remaining departure delay (s)', title='Shared scheduling + intent ranking')
    fig.tight_layout(); fig.savefig(root/'closed_loop_comparison.png', dpi=150); plt.close(fig)
    folder = root/'closed_loop/association_revision'
    row = next(r for r in reversed(rows) if r['method'] == 'split')
    records = json.loads(Path(row['intent']['trace']).read_text(encoding='utf-8'))
    a = np.load(row['source'])
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    for ax, name in zip(axes[:3], ('H', 'P', 'release')):
        activity = np.asarray([r['internal'][name] for r in records])
        ax.imshow(activity.T, aspect='auto', origin='lower', extent=[0, 20, 0, 12], vmin=0, vmax=1)
        ax.set_ylabel(name+' [0..1]')
    axes[3].step([r['time_s'] for r in records], [r['memory'] for r in records], label='memory identity')
    axes[3].step([r['time_s'] for r in records], [r['identities'][r['selected']] for r in records], label='executed identity (-1 recovery/unrepresented)')
    axes[3].legend(fontsize=8)
    axes[4].plot(a['time'], a['pose'][:, 0], label='actual x')
    axes[4].plot(a['time'], a['pose'][:, 1], label='actual y')
    axes[4].plot(a['time'], a['departure_remaining'], label='departure delay')
    axes[4].legend(fontsize=8); axes[4].set_xlabel('time (s)')
    fig.tight_layout(); fig.savefig(root/'aligned_neural_navigation.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='channel_competition/results/intent_memory_01')
    result = analyze(Path(parser.parse_args().root))
    print(result['cost'])
    for name, row in result['mechanism'].items():
        print(name, 'revocation', row['unnecessary_revocation_rate'],
              'necessary delay', row['necessary_delay_mean_s'], 'episodes', row['necessary_change_episodes'],
              'missing margin', row['missing_readout_margin'])
