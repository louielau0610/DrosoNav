"""Sequential leg-role conflicts with common allocation and matched calibration."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from active_disturbance.sp_allocation_experiment import candidate, batch, summarize
from active_disturbance.sp_coordination import nondominated
from active_disturbance.sp_experiment import save_json
from active_disturbance.sp_role_feedback import CommandPredictor
from common.sp.sensory import SensingParameters

HERE = Path(__file__).parent
ORDINARY = ('fixed', 'predictive', 'error_filtered', 'scheduled', 'filtered', 'dynamic')
CHANNELS = ('channels_static', 'channels_filtered', 'channels')
METHODS = ORDINARY+CHANNELS


def sequence_task(spacing, cycles, pairs, signs, speed=.14, phase=.84, adjustment=.25):
    return dict(duration=6., speed=speed, action_cycles=cycles, push_phase=phase,
        sequence=[dict(action_after=1.5+i*spacing, action_leg=a, support_leg=b,
                       adjustment=adjustment*(-1 if i%2 else 1), push_force=12.*signs[i])
                  for i, (a, b) in enumerate(pairs)])


def protocol():
    pairs = [(0, 2), (3, 1), (1, 0), (2, 3), (0, 1), (3, 2)]
    return dict(development_tasks=[sequence_task(.60, .60, pairs, [-1, 1, -1, 1, 1, -1]),
                                  sequence_task(.30, .35, pairs, [-1, 1, -1, 1, 1, -1])],
        development_seeds=[11],
        validation_tasks=[sequence_task(.25, .30, [(2, 0), (1, 3), (3, 2), (0, 1), (2, 3), (1, 0)],
                            [1, -1, 1, -1, -1, 1], speed=.13, phase=.78, adjustment=.20),
                          sequence_task(.40, .45, [(3, 2), (0, 1), (2, 3), (1, 0), (3, 1), (0, 2)],
                            [-1, -1, 1, 1, -1, 1], speed=.17, phase=.90, adjustment=.28)],
        validation_seeds=[101, 102, 103],
        shared_controller=dict(body_gain=.08, allocation_gain=4., support_blend=0.),
        selection='Per family, development 3D Pareto extremes for local error, body disturbance area and tilt; no weighted score or validation tuning',
        evaluation='C00/C10/C01/C11; equal-event local RMSE; paired body integral from first force to episode end; recovery after final slip; full maximum tilt retained',
        hypothesis='Separate signed fore-aft velocity channels; command-aligned channel suppression with position retained. Identical encoding of reference and measured velocity.',
        provenance='Selective movement/position feedback is biologically motivated. Signed robot projection, command-direction selection, contexts, gains, time constants and allocation are engineering hypotheses, not an extracted MaleCNS subgraph.',
        fairness='Same correct reference, delayed sensors, shared allocator and bounded S/P actions. Static and ordinary low-pass implementations receive the identical signed channels.',
        sensors=asdict(SensingParameters()),
        observation='No future event, disturbance or true contact passed to local modules. Common S/P plant retains previously declared simulation-state support.',
        prior_cost='Shared allocator development: 1976 episodes / 10472.8 simulated seconds; prior S/P studies are additional sunk development, not zero-shot system construction.',
        training='No neural gradient training or external pretrained policy; closed-loop calibration and clean command-response identification explicitly counted')


def baseline():
    return candidate('base', 'shared', body=.08, allocation=4.)


def candidates(methods):
    # Six readout anchors plus twelve shared random designs. All families receive
    # eighteen four-condition evaluations on each development task.
    rng = np.random.default_rng(20261112)
    settings = [dict(kp=kp, kv=kv, strength=.85, context=4., effective=.025, direction=.05)
                for kp in (0., .2) for kv in (.005, .02, .06)]
    for _ in range(12):
        settings.append(dict(kp=float(rng.choice([0., .1, .2, .4])),
            kv=float(rng.choice([.0025, .01, .03, .04, .08])),
            strength=float(rng.choice([.5, .85, 1.])), context=float(rng.choice([1., 4., 10.])),
            effective=float(rng.choice([.005, .025, .10])), direction=float(rng.choice([.02, .05, .10]))))
    result = []
    for method in methods:
        for i, values in enumerate(settings):
            v = dict(values); effective = v.pop('effective'); direction = v.pop('direction')
            tau = effective*(1+v['context']) if method in ('dynamic', 'channels') else effective
            item = candidate(method, f's{i:02}', body=.08, allocation=4., tau=tau, **v)
            item['parameters']['direction_speed'] = direction
            result.append(item)
    return result


def fit_sequence_predictor(rows):
    features, targets, sources = [], [], []
    for row in rows:
        if row['method'] != 'base' or row['disturbed']:
            continue
        with np.load(Path(row['source'])/(row['name']+'.npz')) as data:
            keep = data['time'] >= 1.
            features.append(data['predictor_features'][keep]); targets.append(data['encoder_dq'][keep])
        sources.append(dict(task_index=row['task_index'], seed=row['seed'], active=row['active']))
    started = time.perf_counter()
    model = CommandPredictor.fit(np.concatenate(features), np.concatenate(targets))
    model.update(fit_seconds=time.perf_counter()-started, sources=sources,
        source_episodes=len(sources), source_simulated_seconds=sum(r['simulated_seconds'] for r in rows
            if r['method'] == 'base' and not r['disturbed']))
    return model


def select(points, designs):
    selected = []
    for method in dict.fromkeys(p['method'] for p in points):
        group = [p for p in points if p['method'] == method and not p['fallen']]
        front = [group[i] for i in nondominated([[p[k] for k in ('action_mm', 'body_area_m', 'tilt_rad')] for p in group])]
        choices = [min(front, key=lambda p:p[k]) for k in ('action_mm', 'body_area_m', 'tilt_rad')]
        for label in dict.fromkeys(p['label'] for p in choices):
            selected.append(next(c for c in designs if c['method'] == method and c['label'] == label))
    return selected


def task_points(rows):
    return [dict(task_index=i, points=summarize([r for r in rows if r['task_index'] == i]))
            for i in sorted(set(r['task_index'] for r in rows))]


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result = dict(protocol=json.loads((root/'protocol.json').read_text()), stages={},
                  selected=json.loads((root/'selected.json').read_text()),
                  predictor=json.loads((root/'predictor.json').read_text()))
    for stage in ('probe', 'ordinary', 'channels', 'validate'):
        rows = json.loads((root/stage/'episodes.json').read_text())
        result['stages'][stage] = dict(cost=json.loads((root/stage/'cost.json').read_text()),
            points=summarize(rows), by_task=task_points(rows))
        if stage in ('ordinary', 'channels'):
            result['stages'][stage]['candidates'] = json.loads((root/stage/'protocol.json').read_text())['candidates']
        if stage == 'probe':
            result['task_diagnostic'] = [dict(task_index=r['task_index'], active=r['active'], disturbed=r['disturbed'],
                scheduled_events=r['events']['items'],
                scheduled_support_contact=[e['scheduled_contact_fraction'] for e in r['event_metrics']],
                action_response=r.get('event_action_response')) for r in rows if r['method'] == 'base']
    rows = json.loads((root/'validate/episodes.json').read_text())
    result['validation_cases'] = [dict(task_index=i, seed=s, points=summarize([r for r in rows
        if r['task_index'] == i and r['seed'] == s])) for i, s in dict.fromkeys((r['task_index'], r['seed']) for r in rows)]
    result['conditions'] = []
    for method, label, active, disturbed in dict.fromkeys((r['method'], r['parameter_set'], r['active'], r['disturbed']) for r in rows):
        group = [r for r in rows if (r['method'], r['parameter_set'], r['active'], r['disturbed']) == (method, label, active, disturbed)]
        result['conditions'].append(dict(method=method, label=label, active=active, disturbed=disturbed,
            action_mm=1000*float(np.mean([r['action_foot_rmse_m'] for r in group])),
            body_area_m=float(np.mean([r['paired_speed_area_m'] for r in group])) if disturbed else None,
            recovery_s=[r['recovery_s'] for r in group] if disturbed else [],
            max_tilt_rad=max(r['max_tilt_rad'] for r in group)))
    result['cost'] = {key:sum(s['cost'][key] for s in result['stages'].values())
        for key in ('episodes', 'simulated_seconds', 'episode_wall_seconds', 'fallen')}
    # Functional states only: unused generic buffers are not part of the model.
    result['capacity'] = {m:dict(states=0 if m in ('fixed', 'scheduled', 'channels_static') else
        144 if m == 'predictive' else 8 if m.startswith('channels') else 4,
        tuned_scalars=2 if m in ('fixed', 'predictive') else 3 if m == 'error_filtered' else
        4 if m == 'scheduled' else 5 if m in ('filtered', 'dynamic', 'channels_static') else 6,
        fitted_coefficients=123 if m == 'predictive' else 0,
        evaluated_configurations=18, calibration_episodes=144) for m in METHODS}
    points = result['stages']['validate']['points']
    ids = nondominated([[p[k] for k in ('action_mm', 'body_area_m', 'tilt_rad')] for p in points if not p['fallen']])
    upright = [p for p in points if not p['fallen']]
    result['pareto_3d'] = [dict(method=upright[i]['method'], label=upright[i]['label']) for i in ids]
    ordinary = [p for p in upright if p['method'] in ('fixed', 'predictive', 'error_filtered', 'scheduled', 'filtered')]
    result['ordinary_comparison'] = []
    for point in upright:
        if point['method'] not in ('dynamic',)+CHANNELS:
            continue
        feasible = [p for p in ordinary if p['body_area_m'] <= point['body_area_m'] and p['tilt_rad'] <= point['tilt_rad']]
        best = min(feasible, key=lambda p:p['action_mm']) if feasible else None
        result['ordinary_comparison'].append(dict(method=point['method'], label=point['label'],
            best_ordinary_at_no_worse_body_and_tilt=best,
            action_advantage_percent=100*(1-point['action_mm']/best['action_mm']) if best else None))
    result['matched_comparisons'] = []
    for reference, changed in (('scheduled', 'channels_static'), ('filtered', 'channels_filtered'),
                               ('filtered', 'dynamic'), ('channels_filtered', 'channels')):
        labels = {p['label'] for p in points if p['method'] == reference} & {p['label'] for p in points if p['method'] == changed}
        for label in sorted(labels):
            before = next(p for p in points if (p['method'], p['label']) == (reference, label))
            after = next(p for p in points if (p['method'], p['label']) == (changed, label))
            metrics = ('action_mm', 'body_area_m', 'tilt_rad', 'response_mm')
            differences = []
            for case in result['validation_cases']:
                a = next(p for p in case['points'] if (p['method'], p['label']) == (reference, label))
                b = next(p for p in case['points'] if (p['method'], p['label']) == (changed, label))
                differences.append(dict(task_index=case['task_index'], seed=case['seed'],
                    change_percent={k:100*(b[k]/a[k]-1) for k in metrics}))
            result['matched_comparisons'].append(dict(reference=reference, changed=changed, label=label,
                change_percent={k:100*(after[k]/before[k]-1) for k in metrics}, cases=differences))
    result['capacity']['predictive']['additional_identification_episodes'] = result['predictor']['source_episodes']
    result['capacity']['predictive']['identification_cost_included_in_probe'] = True
    functional_keys = dict(fixed=('position_gain', 'movement_gain'), predictive=('position_gain', 'movement_gain'),
        error_filtered=('position_gain', 'movement_gain', 'tau'),
        scheduled=('position_gain', 'movement_gain', 'strength', 'context_gain'))
    for method in METHODS:
        keys = functional_keys.get(method, ('position_gain', 'movement_gain', 'strength', 'context_gain', 'tau'))
        if method.startswith('channels'):
            keys = tuple(k for k in keys if k != 'tau' or method != 'channels_static')+('direction_speed',)
        stage = 'channels' if method in CHANNELS else 'ordinary'
        designs = [c for c in result['stages'][stage]['candidates'] if c['method'] == method]
        result['capacity'][method]['unique_functional_configurations'] = len({tuple(c['parameters'][k] for k in keys) for c in designs})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    tilt_cap = next(p['tilt_rad'] for p in points if p['method'] == 'base')
    result['plot_tilt_cap_rad'] = tilt_cap
    result['plot_tilt_cap_basis'] = 'shared baseline maximum tilt; plot constraint only, full 3D values retained'
    for method in ('base',)+METHODS:
        group = [p for p in points if p['method'] == method]
        for axis, key, ykey, xlabel, ylabel in zip(axes, ('body_area_m', 'tilt_rad', 'body_area_m'),
                ('action_mm', 'action_mm', 'response_mm'),
                ('Paired body disturbance integral (m)', 'Maximum body tilt (rad)', 'Paired body disturbance integral (m)'),
                ('Active-leg tracking RMSE (mm)', 'Active-leg tracking RMSE (mm)', 'Paired action-response RMSE (mm)')):
            mark = axis.scatter([p[key] for p in group], [p[ykey] for p in group], label=method)
            eligible = [p for p in group if not p['fallen'] and p['tilt_rad'] <= tilt_cap]
            if key == 'body_area_m' and eligible:
                front = sorted([eligible[i] for i in nondominated([[p[key], p[ykey]] for p in eligible])], key=lambda p:p[key])
                axis.plot([p[key] for p in front], [p[ykey] for p in front], color=mark.get_facecolor()[0], alpha=.6)
            axis.set_xlabel(xlabel); axis.set_ylabel(ylabel); axis.grid(alpha=.2)
    axes[1].legend(fontsize=7, loc='best')
    eligible = [p for p in points if not p['fallen'] and p['tilt_rad'] <= tilt_cap]
    for axis, ykey in ((axes[0], 'action_mm'), (axes[2], 'response_mm')):
        front = sorted([eligible[i] for i in nondominated([[p['body_area_m'], p[ykey]] for p in eligible])],
                       key=lambda p:p['body_area_m'])
        axis.plot([p['body_area_m'] for p in front], [p[ykey] for p in front],
                  color='black', linestyle='--', linewidth=1., label='Pooled Pareto')
        axis.legend(fontsize=7, handles=[axis.lines[-1]], loc='lower left')
    # Keep a poor predictive candidate visible without flattening the trade-offs.
    ordered_body = sorted(p['body_area_m'] for p in points)
    if ordered_body[-1] > 3*ordered_body[-2]:
        for axis, ykey in ((axes[0], 'action_mm'), (axes[2], 'response_mm')):
            inset = axis.inset_axes([.52, .50, .44, .44])
            for method in ('base',)+METHODS:
                group = [p for p in points if p['method'] == method]
                inset.scatter([p['body_area_m'] for p in group], [p[ykey] for p in group], s=12)
            inset.set_title('Full range', fontsize=8); inset.tick_params(labelsize=7); inset.grid(alpha=.2)
            axis.set_xlim(.97*ordered_body[0], 1.03*ordered_body[-2])
    fig.suptitle('Six unseen sequence cases; lines: Pareto fronts within shared-baseline tilt envelope')
    fig.tight_layout(); fig.savefig(HERE/'sp_sequence_pareto.png', dpi=160); plt.close(fig)
    save_json(HERE/'sp_sequence_results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('probe', 'ordinary', 'channels', 'validate', 'report'), required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(); root = args.root
    if args.stage == 'probe':
        root.mkdir(parents=True, exist_ok=False); p = protocol(); save_json(root/'protocol.json', p)
        items = [baseline(), candidate('fixed', 'anchor', kv=.04, body=.08, allocation=4.),
                 candidate('scheduled', 'anchor', kv=.04, body=.08, allocation=4.)]
        points = batch(root/'probe', items, p['development_tasks'], p['development_seeds'], ['B'], args.workers)
        save_json(root/'predictor.json', fit_sequence_predictor(json.loads((root/'probe/episodes.json').read_text())))
    elif args.stage in ('ordinary', 'channels'):
        p = json.loads((root/'protocol.json').read_text())
        items = candidates(ORDINARY if args.stage == 'ordinary' else CHANNELS)
        model = json.loads((root/'predictor.json').read_text())
        points = batch(root/args.stage, items, p['development_tasks'], p['development_seeds'], ['B'], args.workers, model)
        save_json(root/(args.stage+'_selected.json'), select(points, items))
    elif args.stage == 'validate':
        p = json.loads((root/'protocol.json').read_text())
        p['selection'] = protocol()['selection']
        p['selection_note'] = 'Before any validation, retain the tilt extreme as well as action/recovery extremes to cover all three metrics.'
        save_json(root/'protocol.json', p)
        items = [baseline()]
        for stage in ('ordinary', 'channels'):
            choices = select(json.loads((root/stage/'summary.json').read_text()),
                             json.loads((root/stage/'protocol.json').read_text())['candidates'])
            save_json(root/(stage+'_selected.json'), choices)
            items.extend(choices)
        save_json(root/'selected.json', items)
        points = batch(root/'validate', items, p['validation_tasks'], p['validation_seeds'], ['B'], args.workers,
                       json.loads((root/'predictor.json').read_text()))
    else:
        result = report(root); print(json.dumps(result['cost'], indent=2)); return
    for p in points:
        print(p['method'], p['label'], round(p['action_mm'], 3), round(p['body_area_m'], 6),
              round(p['tilt_rad'], 5), 'fallen', p['fallen'])


if __name__ == '__main__':
    main()
