"""Support-role readout: gain, contact and intent controls in four conditions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from active_disturbance.sp_allocation_experiment import batch
from active_disturbance.sp_coordination import nondominated
from active_disturbance.sp_experiment import save_json
from active_disturbance.sp_sequence_experiment import baseline, sequence_task
from active_disturbance.sp_transfer_experiment import extended_summary, METRICS

HERE = Path(__file__).parent
METHODS = ('channels_asymmetric', 'channels')
RULES = ('uniform', 'contact', 'role')


def previous():
    return json.loads((HERE/'sp_transfer_results.json').read_text(encoding='utf-8'))


def anchor(method):
    source = previous()['confirmation_candidates']
    label = 'a00' if method == 'channels_asymmetric' else 'm06'
    item = deepcopy(next(c for c in source if (c['method'], c['label']) == (method, label)))
    item['label'] = 'anchor'
    return item


def protocol():
    old = previous()['protocol']
    task = sequence_task(.37, .40, [(1, 3), (0, 2), (2, 0), (3, 1), (1, 0), (2, 3)],
        [-1, 1, 1, -1, -1, 1], speed=.155, phase=.83, adjustment=.26)
    mapping = [3, 2, 1, 0]
    tasks = []
    for swap_roles, swap_forces in ((0, 0), (1, 0), (0, 1), (1, 1)):
        changed = deepcopy(task)
        for event, sign in zip(changed['sequence'], [1, 1, -1, -1, 1, -1]):
            if swap_roles:
                for key in ('action_leg', 'support_leg'):
                    event[key] = mapping[event[key]]
            if swap_forces:
                event['push_force'] = 12.*sign
        tasks.append(changed)
    return dict(
        hypothesis='Attenuate local tracking corrections on estimated supporting, non-acting legs; preserve common body feedback and S/P authority. Test whether role selection improves the tracking/recovery/tilt tradeoff beyond uniform gain reduction.',
        probe_tasks=old['diagnostic_tasks'][:3], probe_names=old['diagnostic_names'][:3], probe_seeds=[511],
        development_tasks=old['development_tasks'], development_seeds=[512],
        validation_tasks=tasks, validation_names=['new_sequence', 'roles', 'forces', 'roles_and_forces'],
        validation_seeds=[601, 602, 603],
        validation_scope='New combinations within the existing six-event task class, specified before probe; paired role mapping preserves phase and event times. Not a new robot/task-class test.',
        readout='u_local=(1-b*w)*u_previous; uniform w=1, contact w=estimated contact, support w=contact*planned stance, role w=contact*planned stance*(1-intent). support is an intent-removal intervention.',
        calibration='Shared strong anchor plus Cartesian local-gain multipliers [.3,1,2] and blend [.25,.6,.9] per rule/filter. Internal temporal parameters held at previously studied a00/m06; no claim of globally optimal filters.',
        selection='Per rule/filter: development 3D Pareto extrema plus best tracking within baseline recovery/tilt. Shared anchor eligible for every rule. Validate matched temporal counterparts; add support-only counterpart of selected role points to remove intent retention.',
        fairness='Same delayed encoders/IMU, contact estimate, current planned phase/intent, body gain .08, allocation gain 4 and activity limit .15. Uniform gain reduction and contact scheduling are ordinary controls. No force/event/contact truth enters readout.',
        provenance='Role readout, phase/intent mapping and numeric gains are engineering hypotheses. Existing direction-selective feedback has biological motivation; this experiment does not extract or establish a new biological circuit.',
        sensors=old['sensors'], information=old['information'],
        prior_cost='Transfer study 3312 episodes / 22521.6 simulated seconds, plus earlier studies; anchors already developed. Current costs include probe, all search points and validation.',
        training='No external policy, gradient training or new model identification; closed-loop readout calibration only.')


def modified(method, rule, label, gain, blend):
    item = anchor(method)
    item['label'] = label
    for key in ('position_gain', 'movement_gain'):
        item['parameters'][key] *= gain
    item['coordination'].update(support_rule=rule, support_blend=blend)
    return item


def stance_protocol(p):
    tasks = [dict(deepcopy(task), action_phase=.05, action_cycles=.60, push_phase=.15)
        for task in p['validation_tasks'][:2]]
    return dict(tasks=tasks, seeds=[701, 702],
        purpose='Post-discovery fixed-parameter probe: move extra action into planned stance, with an early push while both gait-phase groups support. Test the small intent-retention effect outside the original stance-to-swing action window.',
        selection='Existing anchor and strong uniform/contact/role/support readouts, plus matched dynamic anchor/role; no new calibration or outcome-based parameter selection.',
        scope='Two role assignments, two new initial phases/noise seeds, same force magnitude, slip and S/P limits. This is a follow-up task variant, separate from the original pre-specified validation.')


def probes():
    result = [baseline()]+[anchor(m) for m in METHODS]
    for method in METHODS:
        for rule in RULES:
            for i, blend in enumerate((.5, 1.)):
                result.append(modified(method, rule, f'{rule}_p{i}', 1., blend))
    return result


def designs():
    result = [baseline()]+[anchor(m) for m in METHODS]
    for label, name in (('a07', 'weak'), ('a08', 'posture')):
        item = deepcopy(next(c for c in previous()['confirmation_candidates']
            if (c['method'], c['label']) == ('channels_asymmetric', label)))
        item['label'] = name
        result.append(item)
    for method in METHODS:
        for rule in RULES:
            for i, gain in enumerate((.3, 1., 2.)):
                for j, blend in enumerate((.25, .6, .9)):
                    result.append(modified(method, rule, f'{rule}_{i}{j}', gain, blend))
    return result


def select(points, candidates):
    lookup = {(c['method'], c['label']): c for c in candidates}
    reference = next(p for p in points if p['method'] == 'base')
    keys = [('base', 'shared')]+[(m, 'anchor') for m in METHODS]
    keys += [('channels_asymmetric', name) for name in ('weak', 'posture')]
    for method in METHODS:
        for rule in RULES:
            group = [p for p in points if p['method'] == method and not p['fallen']
                and (p['label'] == 'anchor' or p['label'].startswith(rule+'_'))]
            front = [group[i] for i in nondominated([[p[k] for k in METRICS] for p in group])]
            chosen = [min(front, key=lambda p:p[k]) for k in METRICS]
            feasible = [p for p in group if p['body_area_m'] <= reference['body_area_m']
                and p['tilt_rad'] <= reference['tilt_rad']]
            if feasible:
                chosen.append(min(feasible, key=lambda p:p['action_mm']))
            keys += [(m, p['label']) for p in chosen for m in METHODS]
    selected = [deepcopy(lookup[k]) for k in dict.fromkeys(keys)]
    for item in selected.copy():
        if item['coordination'].get('support_rule') == 'role':
            control = deepcopy(item)
            control['label'] = item['label'].replace('role_', 'support_')
            control['coordination']['support_rule'] = 'support'
            selected.append(control)
    return selected


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = json.loads((root/'protocol.json').read_text())
    result = dict(protocol=p, stages={})
    diagnostic_rows = []; stage_rows = {}
    stages = ['probe', 'calibrate', 'validate']
    if (root/'stance/cost.json').exists():
        stages.append('stance')
        result['stance_protocol'] = json.loads((root/'stance_protocol.json').read_text())
    for stage in stages:
        folder = root/stage
        rows = json.loads((folder/'episodes.json').read_text())
        stage_rows[stage] = rows
        if stage != 'calibrate':
            diagnostic_rows.extend(dict(row, stage=stage) for row in rows)
        result['stages'][stage] = dict(cost=json.loads((folder/'cost.json').read_text()),
            candidates=json.loads((folder/'protocol.json').read_text())['candidates'], points=extended_summary(rows),
            by_task=[dict(task_index=i, points=extended_summary([r for r in rows if r['task_index'] == i]))
                for i in sorted(set(r['task_index'] for r in rows))])
    result['cost'] = {k:sum(s['cost'][k] for s in result['stages'].values())
        for k in ('episodes', 'simulated_seconds', 'episode_wall_seconds', 'fallen')}
    rows = stage_rows['validate']
    result['cases'] = [dict(task_index=i, seed=s, points=extended_summary([r for r in rows
        if r['task_index'] == i and r['seed'] == s]))
        for i, s in dict.fromkeys((r['task_index'], r['seed']) for r in rows)]
    if 'stance' in stage_rows:
        followup = stage_rows['stance']
        result['stance_cases'] = [dict(task_index=i, seed=s, points=extended_summary([r for r in followup
            if r['task_index'] == i and r['seed'] == s]))
            for i, s in dict.fromkeys((r['task_index'], r['seed']) for r in followup)]
    keys = METRICS+('response_mm', 'passive_body_m', 'mixed_body_m', 'interaction_m')
    points = result['stages']['validate']['points']
    lookup = {(q['method'], q['label']): q for q in points}
    result['comparisons'] = []
    for point in points:
        method, label = point['method'], point['label']
        if method == 'base':
            continue
        references = [('base', 'shared'), (method, 'anchor')]
        if method == 'channels' and ('channels_asymmetric', label) in lookup:
            references.append(('channels_asymmetric', label))
        if label.startswith('role_'):
            references.append((method, label.replace('role_', 'support_')))
            references += [(method, label.replace('role_', rule+'_')) for rule in ('uniform', 'contact')
                if (method, label.replace('role_', rule+'_')) in lookup]
        for ref in references:
            if ref == (method, label):
                continue
            cases = []
            for case in result['cases']:
                indexed = {(q['method'], q['label']): q for q in case['points']}
                a, b = indexed[ref], indexed[(method, label)]
                cases.append(dict(task_index=case['task_index'], seed=case['seed'],
                    change_percent={k:100*(b[k]/a[k]-1) for k in keys}))
            result['comparisons'].append(dict(method=method, label=label,
                reference=dict(method=ref[0], label=ref[1]),
                change_percent={k:100*(point[k]/lookup[ref][k]-1) for k in keys},
                improved_cases={k:sum(c['change_percent'][k] < 0 for c in cases) for k in keys}, cases=cases))
    valid = [q for q in points if not q['fallen']]
    result['pareto_3d'] = [dict(method=valid[i]['method'], label=valid[i]['label'])
        for i in nondominated([[q[k] for k in METRICS] for q in valid])]
    # Evaluate readout activity using existing logs; true contact is evaluation only.
    diagnostics = []
    for row in diagnostic_rows:
        with np.load(Path(row['source'])/(row['name']+'.npz')) as data:
            keep = data['time'] >= 1.5
            gains = data['readout_gain'][keep]
            support = data['estimated_contact'][keep]*(data['phase'][keep] < .7)
            diagnostics.append(dict(stage=row['stage'], method=row['method'], label=row['parameter_set'],
                active=row['active'], disturbed=row['disturbed'], task_index=row['task_index'], seed=row['seed'],
                attenuation_mean=float((1-gains).mean()),
                support_intent_fraction=float(np.sum(support*data['intent'][keep])/np.sum(support)),
                intent_on_support_fraction=float(np.sum(support*data['intent'][keep])/np.sum(data['intent'][keep])) if row['active'] else None,
                weighted_support_local_mm=float(1000*np.mean(np.sum(support*gains*data['local_shift'][keep], axis=1))),
                support_residual_rms_mm=float(1000*np.sqrt(np.mean(data['support_residual'][keep]**2)))))
    result['readout_diagnostics'] = diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = dict(anchor='0.45', uniform='tab:blue', contact='tab:orange', role='tab:green', support='tab:red')
    for axis, method in zip(axes[:2], METHODS):
        for rule, color in colors.items():
            group = [q for q in points if q['method'] == method and
                (q['label'] == 'anchor' if rule == 'anchor' else q['label'].startswith(rule+'_'))]
            style = dict(facecolors='none', edgecolors=color, s=75) if rule == 'role' else dict(color=color, marker='x' if rule == 'support' else 'o')
            axis.scatter([q['body_area_m'] for q in group], [q['action_mm'] for q in group], label=rule, **style)
            for q in group:
                if rule != 'support':
                    axis.annotate(q['label'].replace(rule+'_', ''), (q['body_area_m'], q['action_mm']),
                        fontsize=7, xytext=(3, 3), textcoords='offset points')
        base = lookup[('base', 'shared')]
        axis.scatter(base['body_area_m'], base['action_mm'], marker='*', color='black', s=90, label='base')
        if method == 'channels_asymmetric':
            for name in ('weak', 'posture'):
                q = lookup[(method, name)]
                axis.scatter(q['body_area_m'], q['action_mm'], marker='x', color='black')
                axis.annotate(name, (q['body_area_m'], q['action_mm']), fontsize=7, xytext=(3, 3), textcoords='offset points')
        axis.set(title=method, xlabel='Paired body disturbance integral (m)', ylabel='Active-leg RMSE (mm)')
        axis.legend(fontsize=7); axis.grid(alpha=.2)
    for rule, color in colors.items():
        group = [q for q in points if q['method'] == 'channels_asymmetric' and
            (q['label'] == 'anchor' if rule == 'anchor' else q['label'].startswith(rule+'_'))]
        style = dict(facecolors='none', edgecolors=color, s=75) if rule == 'role' else dict(color=color, marker='x' if rule == 'support' else 'o')
        axes[2].scatter([q['body_area_m'] for q in group], [q['tilt_rad'] for q in group], label=rule, **style)
    axes[2].scatter(base['body_area_m'], base['tilt_rad'], marker='*', color='black', s=90)
    axes[2].set(title='Ordinary filter: recovery / posture', xlabel='Paired body disturbance integral (m)', ylabel='Maximum tilt (rad)')
    axes[2].grid(alpha=.2)
    fig.suptitle('Support-role readout: new role / force combinations; all shown points measured')
    fig.tight_layout(); fig.savefig(HERE/'sp_support_comparison.png', dpi=160); plt.close(fig)
    save_json(HERE/'sp_support_results.json', result)
    print(json.dumps(result['cost'], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', required=True, choices=('probe', 'calibrate', 'validate', 'stance', 'report'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(); root = args.root
    if args.stage == 'probe':
        root.mkdir(parents=True, exist_ok=False)
        p = protocol(); save_json(root/'protocol.json', p)
        candidates, tasks, seeds = probes(), p['probe_tasks'], p['probe_seeds']
    else:
        p = json.loads((root/'protocol.json').read_text())
        if args.stage == 'calibrate':
            candidates, tasks, seeds = designs(), p['development_tasks'], p['development_seeds']
        elif args.stage == 'validate':
            candidates = json.loads((root/'selected.json').read_text())
            tasks, seeds = p['validation_tasks'], p['validation_seeds']
        elif args.stage == 'stance':
            followup = stance_protocol(p); save_json(root/'stance_protocol.json', followup)
            source = json.loads((root/'selected.json').read_text())
            keys = [('base', 'shared')]+[('channels_asymmetric', label)
                for label in ('anchor', 'uniform_20', 'contact_20', 'role_20', 'support_20')]
            keys += [('channels', label) for label in ('anchor', 'role_20')]
            candidates = [c for c in source if (c['method'], c['label']) in keys]
            tasks, seeds = followup['tasks'], followup['seeds']
        else:
            report(root); return
    points = batch(root/args.stage, candidates, tasks, seeds, ['B'], args.workers)
    cost_file = root/args.stage/'cost.json'
    cost = json.loads(cost_file.read_text())
    cost['calibration'] = 'readout parameter search' if args.stage == 'calibrate' else 'fixed-parameter '+args.stage+'; no fitting'
    save_json(cost_file, cost)
    if args.stage == 'calibrate':
        save_json(root/'selected.json', select(points, candidates))
    for q in points:
        print(q['method'], q['label'], *(round(q[k], 6) for k in METRICS), 'fallen', q['fallen'])


if __name__ == '__main__':
    main()
