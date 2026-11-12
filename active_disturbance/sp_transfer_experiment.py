"""Factor diagnosis and shared multi-condition calibration of leg feedback."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from active_disturbance.sp_allocation_experiment import batch, candidate, summarize
from active_disturbance.sp_coordination import nondominated
from active_disturbance.sp_experiment import save_json
from active_disturbance.sp_sequence_experiment import baseline, sequence_task, fit_sequence_predictor, METHODS

HERE = Path(__file__).parent
METRICS = ('action_mm', 'body_area_m', 'tilt_rad')


def prior():
    return json.loads((HERE/'sp_sequence_results.json').read_text(encoding='utf-8'))


def experiment_protocol():
    old = prior()
    reference = deepcopy(old['protocol']['development_tasks'][1])
    reference['phase0'] = float(np.random.default_rng(11).uniform())
    mapping = [3, 2, 1, 0]  # Preserve the planned gait phase of each mapped leg.
    changes = {}
    roles = deepcopy(reference['sequence'])
    for event in roles:
        for key in ('action_leg', 'support_leg'):
            event[key] = mapping[event[key]]
    changes['leg_assignment'] = dict(sequence=roles)
    forces = deepcopy(reference['sequence'])
    for event, sign in zip(forces, [-1, -1, 1, 1, -1, 1]):
        event['push_force'] = 12.*sign
    changes['force_order'] = dict(sequence=forces)
    changes['push_phase'] = dict(push_phase=.90)
    changes['speed'] = dict(speed=.17)
    amplitude = deepcopy(reference['sequence'])
    for event in amplitude:
        event['adjustment'] *= .28/.25
    changes['amplitude'] = dict(sequence=amplitude)
    cadence = deepcopy(reference['sequence'])
    for i, event in enumerate(cadence):
        event['action_after'] = 1.5+i*.40
    changes['cadence'] = dict(sequence=cadence)
    changes['action_duration'] = dict(action_cycles=.45)
    changes['initial_phase'] = dict(phase0=.61)
    tasks = [reference]+[dict(deepcopy(reference), **values) for values in changes.values()]
    combined = deepcopy(tasks[1])
    combined.update(push_phase=.90, speed=.17, action_cycles=.45, phase0=.61)
    for i, event in enumerate(combined['sequence']):
        event.update(action_after=1.5+i*.40, adjustment=amplitude[i]['adjustment'], push_force=forces[i]['push_force'])
    tasks.append(combined)
    # Engineering coverage of the same task class, recorded before diagnosis.
    training = [reference, dict(deepcopy(tasks[1]), phase0=.34, push_phase=.76, speed=.12),
        dict(deepcopy(tasks[2]), phase0=.57, action_cycles=.45, speed=.17),
        dict(deepcopy(combined), phase0=.82, push_phase=.86)]
    validation = [
        sequence_task(.35, .40, [(1, 0), (0, 2), (3, 1), (2, 3), (1, 3), (0, 1)],
                      [1, -1, -1, 1, 1, -1], speed=.15, phase=.80, adjustment=.22),
        sequence_task(.45, .50, [(2, 0), (3, 2), (0, 1), (1, 3), (2, 3), (3, 1)],
                      [-1, 1, 1, -1, 1, -1], speed=.16, phase=.88, adjustment=.27),
        sequence_task(.28, .32, [(0, 1), (2, 3), (1, 0), (3, 2), (0, 2), (2, 0)],
                      [1, 1, -1, -1, 1, -1], speed=.135, phase=.82, adjustment=.24)]
    return dict(diagnostic_tasks=tasks, diagnostic_names=['reference']+list(changes)+['combined'],
        diagnostic_seeds=[211, 212], development_tasks=training, development_seeds=[211],
        validation_tasks=validation, validation_seeds=[301, 302],
        selection='Per-family development Pareto extremes of tracking, recovery and tilt plus best tracking within shared-baseline recovery/tilt; no test selection',
        diagnosis='One-factor changes at a reference operating point; leg assignment preserves gait phase/timing; initial phase independent of sensor-noise seed. Combined changes test interactions.',
        interaction='Integral norm of (C11-C10)-(C01-C00) in horizontal body velocity; reported separately from passive and mixed recovery, not a weighted score.',
        calibration='12 unique effective parameter configurations per family on the same four tasks/initial phases; old anchors plus shared stratified designs; common body gain .08 and allocation gain 4 unchanged',
        information=old['protocol']['observation'], sensors=old['protocol']['sensors'],
        provenance=old['protocol']['provenance'],
        prior_cost='Sequence study: 1944 episodes / 13219.2 simulated seconds; allocator and earlier research additional. New identification is counted in reference runs.',
        training='No external policy or neural gradient training; local readout/gate parameter search and clean causal FIR identification')


def old_candidate(method, label):
    item = next(c for c in prior()['selected'] if (c['method'], c['label']) == (method, label))
    return deepcopy(item)


def diagnostic_candidates():
    return [baseline(), old_candidate('filtered', 's05'), old_candidate('channels_filtered', 's13'),
            old_candidate('channels', 's02')]


def effective_keys(method):
    keys = ['position_gain', 'movement_gain']
    if method not in ('fixed', 'predictive', 'error_filtered'):
        keys += ['strength', 'context_gain']
    if method in ('error_filtered', 'filtered', 'dynamic', 'channels_filtered', 'channels', 'channels_asymmetric'):
        keys += ['tau']
    if method.startswith('channels'):
        keys += ['direction_speed']
    if method == 'channels_asymmetric':
        keys += ['release_tau']
    return keys


def designs():
    old = prior(); rng = np.random.default_rng(20261113)
    design = np.column_stack([(rng.permutation(12)+rng.random(12))/12 for _ in range(6)])
    result = []
    for method in METHODS:
        stage = old['stages']['channels' if method.startswith('channels') else 'ordinary']
        points = [p for p in stage['points'] if p['method'] == method]
        anchors = [min(points, key=lambda p:p[k])['label'] for k in ('action_mm', 'body_area_m')]
        pool = [deepcopy(next(c for c in stage['candidates'] if c['method'] == method and c['label'] == label))
                for label in dict.fromkeys(anchors)]
        for i, (a, b, c, d, e, f) in enumerate(design):
            gain = float(10**(-3.3+2.2*b)); context = float(1+9*d)
            effective = float(.005*20**e)
            item = candidate(method, f'm{i:02}', kp=0. if i%2 == 0 else float(.3*a), kv=gain,
                strength=float(.5+.5*c), context=context,
                tau=effective*(1+context) if method in ('dynamic', 'channels') else effective,
                body=.08, allocation=4.)
            item['parameters']['direction_speed'] = float(.02*5**f)
            pool.append(item)
        seen = set(); selected = []
        for item in pool:
            key = tuple(item['parameters'][k] for k in effective_keys(method))
            if key not in seen:
                selected.append(item); seen.add(key)
            if len(selected) == 12:
                break
        result.extend(selected)
    return result


def extended_summary(rows):
    points = summarize(rows)
    for point in points:
        group = [r for r in rows if (r['method'], r['parameter_set']) == (point['method'], point['label'])]
        for active, name in ((0, 'passive_body_m'), (1, 'mixed_body_m')):
            point[name] = float(np.mean([r['paired_speed_area_m'] for r in group if r['disturbed'] and r['active'] == active]))
        point['interaction_m'] = float(np.mean([r['body_interaction_area_m'] for r in group if r['active'] and r['disturbed']]))
    return points


def select_points(points, candidates, reference):
    selected = [baseline()]
    for method in METHODS:
        group = [p for p in points if p['method'] == method and not p['fallen']]
        front = [group[i] for i in nondominated([[p[k] for k in METRICS] for p in group])]
        chosen = [min(front, key=lambda p:p[k]) for k in METRICS]
        feasible = [p for p in group if p['body_area_m'] <= reference['body_area_m'] and p['tilt_rad'] <= reference['tilt_rad']]
        if feasible:
            chosen.append(min(feasible, key=lambda p:p['action_mm']))
        for label in dict.fromkeys(p['label'] for p in chosen):
            selected.append(next(c for c in candidates if (c['method'], c['label']) == (method, label)))
    return selected


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result = dict(protocol=json.loads((root/'protocol.json').read_text()), stages={},
        selected=json.loads((root/'selected.json').read_text()),
        validated=json.loads((root/'validated.json').read_text()),
        predictor=json.loads((root/'predictor.json').read_text()))
    stage_rows = {}
    stages = ['diagnose', 'reference', 'calibrate', 'validate']
    if (root/'followup_protocol.json').exists():
        result['followup_protocol'] = json.loads((root/'followup_protocol.json').read_text())
        stages += ['asymmetric', 'confirm']
        result['confirmation_candidates'] = json.loads((root/'confirmation_candidates.json').read_text())
    for stage in stages:
        rows = json.loads((root/stage/'episodes.json').read_text()); stage_rows[stage] = rows
        result['stages'][stage] = dict(cost=json.loads((root/stage/'cost.json').read_text()),
            points=extended_summary(rows),
            by_task=[dict(task_index=i, points=extended_summary([r for r in rows if r['task_index'] == i]))
                     for i in sorted(set(r['task_index'] for r in rows))])
    result['stages']['calibrate']['candidates'] = json.loads((root/'calibrate/protocol.json').read_text())['candidates']
    if 'asymmetric' in stages:
        result['stages']['asymmetric']['candidates'] = json.loads((root/'asymmetric/protocol.json').read_text())['candidates']
    result['cost'] = {k:sum(stage['cost'][k] for stage in result['stages'].values())
                      for k in ('episodes', 'simulated_seconds', 'episode_wall_seconds', 'fallen')}
    rows = stage_rows['validate']
    result['validation_cases'] = [dict(task_index=i, seed=s, points=extended_summary([r for r in rows
        if r['task_index'] == i and r['seed'] == s])) for i, s in dict.fromkeys((r['task_index'], r['seed']) for r in rows)]
    if 'confirm' in stages:
        rows = stage_rows['confirm']
        result['confirmation_cases'] = [dict(task_index=i, seed=s, points=extended_summary([r for r in rows
            if r['task_index'] == i and r['seed'] == s])) for i, s in dict.fromkeys((r['task_index'], r['seed']) for r in rows)]
    result['matched_comparisons'] = []
    for stage, cases in [('validate', result['validation_cases'])]+([('confirm', result['confirmation_cases'])] if 'confirm' in stages else []):
        comparisons = [(m, 'm06') for m in ('filtered', 'channels_filtered', 'dynamic')]
        if stage == 'confirm':
            comparisons.append(('channels_asymmetric', 'a00'))
        for method, label in comparisons:
            changes = []
            for case in cases:
                a = next((p for p in case['points'] if (p['method'], p['label']) == (method, label)), None)
                b = next((p for p in case['points'] if (p['method'], p['label']) == ('channels', 'm06')), None)
                if a is not None and b is not None:
                    changes.append(dict(task_index=case['task_index'], seed=case['seed'],
                        change_percent={k:100*(b[k]/a[k]-1) for k in METRICS+('response_mm', 'interaction_m')}))
            if changes:
                a = next(p for p in result['stages'][stage]['points'] if (p['method'], p['label']) == (method, label))
                b = next(p for p in result['stages'][stage]['points'] if (p['method'], p['label']) == ('channels', 'm06'))
                result['matched_comparisons'].append(dict(stage=stage, reference=method,
                    reference_label=label, changed='channels', label='m06', cases=changes,
                    change_percent={k:100*(b[k]/a[k]-1) for k in METRICS+('response_mm', 'interaction_m')}))
    result['factor_effects'] = []
    ratios = {}
    for case, name in zip(result['stages']['diagnose']['by_task'], result['protocol']['diagnostic_names']):
        base = next(p for p in case['points'] if p['method'] == 'base')
        for point in case['points']:
            if point['method'] == 'base':
                continue
            values = {k:100*(point[k]/base[k]-1) for k in METRICS+('passive_body_m', 'mixed_body_m', 'interaction_m')}
            if name == 'reference':
                ratios[point['method']] = values
            result['factor_effects'].append(dict(factor=name, method=point['method'], label=point['label'],
                relative_to_base_percent=values,
                change_from_reference_percentage_points={k:values[k]-ratios[point['method']][k] for k in values}))
    result['passive_components'] = []
    for row in stage_rows['diagnose']:
        if row['active'] or not row['disturbed']:
            continue
        folder = Path(row['source'])
        with np.load(folder/'C01.npz') as disturbed, np.load(folder/'C00.npz') as clean:
            keep = disturbed['time'] >= row['events']['push_start']
            delta = disturbed['body']-clean['body']
            result['passive_components'].append(dict(method=row['method'], label=row['parameter_set'],
                task_index=row['task_index'], seed=row['seed'],
                forward_area_m=float(np.abs(delta[keep, 0]).sum()*.01),
                lateral_area_m=float(np.abs(delta[keep, 1]).sum()*.01),
                peak_yaw_difference_rad=float(np.abs(delta[keep, 4]).max())))
    points = result['stages']['validate']['points']; base = next(p for p in points if p['method'] == 'base')
    valid = [p for p in points if not p['fallen']]
    result['pareto_3d'] = [dict(method=valid[i]['method'], label=valid[i]['label'])
        for i in nondominated([[p[k] for k in METRICS] for p in valid])]
    result['relative_to_base'] = []
    for point in points:
        cases = []
        for case in result['validation_cases']:
            a = next(p for p in case['points'] if p['method'] == 'base')
            b = next(p for p in case['points'] if (p['method'], p['label']) == (point['method'], point['label']))
            cases.append(dict(task_index=case['task_index'], seed=case['seed'],
                change_percent={k:100*(b[k]/a[k]-1) for k in METRICS+('response_mm',)},
                joint_improvement=all(b[k] < a[k] for k in METRICS)))
        result['relative_to_base'].append(dict(method=point['method'], label=point['label'],
            change_percent={k:100*(point[k]/base[k]-1) for k in METRICS+('response_mm',)}, cases=cases))
    result['capacity'] = {}
    result['calibration_path'] = []
    development = result['stages']['calibrate']['points']; reference = result['stages']['reference']['points'][0]
    old_capacity = prior()['capacity']
    for method in METHODS:
        capacity = dict(old_capacity[method])
        capacity.update(evaluated_configurations=12, unique_functional_configurations=12,
                        calibration_episodes=12*4*4, tuned_scalars=len(effective_keys(method)))
        if method == 'predictive':
            capacity['additional_identification_episodes'] = result['predictor']['source_episodes']
            capacity.pop('identification_cost_included_in_probe', None)
            capacity['identification_cost_included_in_reference'] = True
        result['capacity'][method] = capacity
        candidates = [p for p in development if p['method'] == method]
        for count in range(1, len(candidates)+1):
            feasible = [p for p in candidates[:count] if not p['fallen'] and
                p['body_area_m'] <= reference['body_area_m'] and p['tilt_rad'] <= reference['tilt_rad']]
            result['calibration_path'].append(dict(method=method, configurations=count, episodes=count*16,
                best_action_mm=min([reference['action_mm']]+[p['action_mm'] for p in feasible])))
    if 'asymmetric' in stages:
        result['capacity']['channels_asymmetric'] = dict(states=8, tuned_scalars=7,
            evaluated_configurations=12, unique_functional_configurations=12, calibration_episodes=192,
            fitted_coefficients=0, design='Independent attack/release constants; mapped and independently varied release settings')
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    names = result['protocol']['diagnostic_names']; methods = ('filtered', 'channels_filtered', 'channels')
    matrix = np.array([[next(p['relative_to_base_percent']['body_area_m'] for p in result['factor_effects']
        if p['method'] == method and p['factor'] == name) for name in names] for method in methods])
    bound = float(np.max(np.abs(matrix)))
    mesh = axes[0].imshow(matrix, cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
    for i in range(3):
        for j in range(len(names)):
            axes[0].text(j, i, f'{matrix[i,j]:.0f}', ha='center', va='center', fontsize=8)
    axes[0].set_xticks(range(len(names)), names, rotation=65, ha='right', fontsize=8)
    axes[0].set_yticks(range(3), methods, fontsize=8)
    axes[0].set_title('Fixed-parameter diagnosis: body change vs base (%)')
    fig.colorbar(mesh, ax=axes[0], shrink=.7)
    for index, method in enumerate(('base',)+METHODS):
        color = plt.get_cmap('tab10')(index)
        group = [p for p in points if p['method'] == method]
        axes[1].scatter([p['body_area_m'] for p in group], [p['action_mm'] for p in group], label=method, s=23, color=color)
        if method != 'base':
            path = [p for p in result['calibration_path'] if p['method'] == method]
            axes[2].plot([p['episodes'] for p in path], [p['best_action_mm'] for p in path], label=method, color=color)
    feasible = [p for p in valid if p['tilt_rad'] <= base['tilt_rad']]
    front = sorted([feasible[i] for i in nondominated([[p['body_area_m'], p['action_mm']] for p in feasible])], key=lambda p:p['body_area_m'])
    axes[1].plot([p['body_area_m'] for p in front], [p['action_mm'] for p in front], 'k--', linewidth=1)
    axes[1].set(xlabel='Paired body disturbance integral (m)', ylabel='Active-leg RMSE (mm)',
                title='Held-out cases; Pareto within baseline tilt')
    axes[1].legend(fontsize=7)
    axes[2].set(xlabel='Calibration episodes per family', ylabel='Best feasible active-leg RMSE (mm)',
                title='Development only: baseline recovery/tilt bounds')
    if 'confirm' in stages:
        axes[2].clear()
        points = result['stages']['confirm']['points']
        for index, method in enumerate(('base', 'filtered', 'channels_filtered', 'channels', 'channels_asymmetric')):
            group = [p for p in points if p['method'] == method]
            color = 'black' if method == 'channels_asymmetric' else plt.get_cmap('tab10')((('base',)+METHODS).index(method))
            axes[2].scatter([p['body_area_m'] for p in group], [p['action_mm'] for p in group],
                label=method, s=25, color=color)
            for point in group:
                if method == 'channels_asymmetric':
                    axes[2].annotate(point['label'], (point['body_area_m'], point['action_mm']), fontsize=7, xytext=(3, 3), textcoords='offset points')
        axes[2].set(xlabel='Paired body disturbance integral (m)', ylabel='Active-leg RMSE (mm)',
                    title='Follow-up: new phases, attack/release control')
        axes[2].legend(fontsize=7)
    for axis in axes[1:]:
        axis.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(HERE/'sp_transfer_comparison.png', dpi=160); plt.close(fig)
    save_json(HERE/'sp_transfer_results.json', result)
    print(json.dumps(result['cost'], indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--stage', required=True, choices=('diagnose', 'reference', 'calibrate', 'validate', 'asymmetric', 'confirm', 'report'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(); root = args.root
    if args.stage == 'diagnose':
        root.mkdir(parents=True, exist_ok=False); p = experiment_protocol(); save_json(root/'protocol.json', p)
        batch(root/'diagnose', diagnostic_candidates(), p['diagnostic_tasks'], p['diagnostic_seeds'], ['B'], args.workers)
    else:
        p = json.loads((root/'protocol.json').read_text())
        if args.stage == 'reference':
            batch(root/'reference', [baseline()], p['development_tasks'], p['development_seeds'], ['B'], args.workers)
            rows = json.loads((root/'reference/episodes.json').read_text())
            save_json(root/'predictor.json', fit_sequence_predictor(rows))
        elif args.stage == 'calibrate':
            candidates = designs()
            points = batch(root/'calibrate', candidates, p['development_tasks'], p['development_seeds'], ['B'], args.workers,
                           json.loads((root/'predictor.json').read_text()))
            reference = json.loads((root/'reference/summary.json').read_text())[0]
            save_json(root/'selected.json', select_points(points, candidates, reference))
        elif args.stage == 'validate':
            candidates = json.loads((root/'selected.json').read_text())
            # Preserve earlier fixed parameters for a paired calibration comparison.
            for old in diagnostic_candidates()[1:]:
                if not any((c['method'], c['label']) == (old['method'], old['label']) for c in candidates):
                    candidates.append(old)
            save_json(root/'validated.json', candidates)
            batch(root/'validate', candidates, p['validation_tasks'], p['validation_seeds'], ['B'], args.workers,
                  json.loads((root/'predictor.json').read_text()))
        elif args.stage == 'asymmetric':
            save_json(root/'followup_protocol.json', dict(tasks=p['validation_tasks'], seeds=[401, 402, 403, 404],
                purpose='Post-discovery confirmation in the same three sequence classes with new initial phases/noise; not a new task-class test',
                comparison='Ordinary attack/release filter tests whether two time scales explain the dynamic-channel increment; same sensors, channel encoding, eight states and local authority',
                calibration='12 configurations on the original four development tasks only; seven tunable scalars versus six for dynamic channels; all follow-up cost counted'))
            source = json.loads((root/'calibrate/protocol.json').read_text())['candidates']
            channel_candidates = [deepcopy(c) for c in source if c['method'] == 'channels']
            points = json.loads((root/'calibrate/summary.json').read_text())
            label = min((q for q in points if q['method'] == 'channels'), key=lambda q:q['action_mm'])['label']
            channel_candidates.sort(key=lambda c:c['label'] != label)
            candidates = []
            for i, item in enumerate(channel_candidates):
                item['method'] = 'channels_asymmetric'; item['label'] = f'a{i:02}'
                parameters = item['parameters']; nominal_release = parameters['tau']
                parameters['tau'] = nominal_release/(1+parameters['context_gain'])
                parameters['release_tau'] = nominal_release*(1. if i < 6 else [.5, 2.][i%2])
                candidates.append(item)
            points = batch(root/'asymmetric', candidates, p['development_tasks'], p['development_seeds'], ['B'], args.workers)
            front = [points[i] for i in nondominated([[q[k] for k in METRICS] for q in points])]
            labels = list(dict.fromkeys(min(front, key=lambda q:q[k])['label'] for k in METRICS))
            # Include the nominal attack/release match even if it is not a frontier extreme.
            labels = list(dict.fromkeys(['a00']+labels))
            common = [baseline()]+[c for c in json.loads((root/'selected.json').read_text())
                if c['method'] in ('filtered', 'channels_filtered', 'channels') and c['label'] == label]
            save_json(root/'confirmation_candidates.json', common+[c for c in candidates if c['label'] in labels])
        elif args.stage == 'confirm':
            followup = json.loads((root/'followup_protocol.json').read_text())
            batch(root/'confirm', json.loads((root/'confirmation_candidates.json').read_text()),
                followup['tasks'], followup['seeds'], ['B'], args.workers)
        else:
            report(root)


if __name__ == '__main__':
    main()
