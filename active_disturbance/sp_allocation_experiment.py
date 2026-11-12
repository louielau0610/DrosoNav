"""Allocation probe, matched calibration and fixed-parameter A/B evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from active_disturbance.sp_experiment import save_json
from active_disturbance.sp_roles import RoleTask, run_episode, paired_metrics
from active_disturbance.sp_role_feedback import RoleParameters, CoordinationParameters
from active_disturbance.sp_coordination import nondominated

HERE = Path(__file__).parent
METHODS = ('fixed', 'predictive', 'scheduled', 'filtered', 'dynamic')


def candidate(method, label, kp=0., kv=.04, body=.2, allocation=0., allocator=True,
              strength=.85, tau=.025, context=4.):
    return dict(method=method, label=label,
        parameters=asdict(RoleParameters(position_gain=kp, movement_gain=kv,
            strength=strength, tau=tau, context_gain=context)),
        coordination=asdict(CoordinationParameters(mode='estimated', body_gain=body,
            allocator=allocator, allocation_gain=allocation)))


def baseline_candidates():
    return [candidate('base', 'base', body=0.), candidate('base', 'body', body=.08)]


def probe_candidates():
    result = baseline_candidates()
    for method in ('fixed', 'scheduled'):
        for label, enabled, gain in [('legacy', False, 0.), ('box', True, 0.),
                                     ('a4', True, 4.), ('a16', True, 16.)]:
            result.append(candidate(method, label, allocator=enabled, allocation=gain))
    return result


def search_candidates():
    # Common readout/allocation combinations; each family gets 24 evaluations.
    rng = np.random.default_rng(20261111)
    common = [dict(kp=0., kv=.04, body=b, allocation=a) for b in (0., .2) for a in (0., 4., 16.)]
    common += [dict(kp=float(rng.choice([0., 0., .15, .3])),
                    kv=float(rng.choice([.01, .02, .04, .06])),
                    body=float(rng.choice([0., .08, .2])),
                    allocation=float(rng.choice([0., 4., 16., 64.]))) for _ in range(18)]
    result = baseline_candidates()
    for method in METHODS:
        for i, values in enumerate(common):
            values = dict(values)
            if method == 'predictive':
                values['kv'] /= 4
                if i < 6:
                    values.update(kp=.3, kv=.0025)
            if i >= 6 and method in ('scheduled', 'filtered', 'dynamic'):
                values.update(strength=float([.5, .85, 1.][(i-6)%3]),
                              context=float([1., 4., 10.][((i-6)//3)%3]))
            if method in ('filtered', 'dynamic'):
                # Match activated time scales at the nominal context=1.
                effective = [.005, .025, .1][i%3]
                values['tau'] = effective*(1+values.get('context', 4.)) if method == 'dynamic' else effective
            result.append(candidate(method, f's{i:02}', **values))
    return result


def run_group(job):
    folder, item, task_values, task_index, seed, scenario, model = job
    folder.mkdir(parents=True, exist_ok=False)
    task = RoleTask(**task_values)
    rows = []
    for active, disturbed in ((0, 0), (1, 0), (0, 1), (1, 1)):
        row, arrays = run_episode(item['method'], RoleParameters(**item['parameters']),
            task, seed, active, disturbed, scenario, model,
            CoordinationParameters(**item['coordination']))
        name = f'C{active}{disturbed}'
        row.update(name=name, parameter_set=item['label'], parameters=item['parameters'],
                   coordination=item['coordination'], task_index=task_index, source=str(folder))
        np.savez_compressed(folder/(name+'.npz'), **arrays)
        rows.append(row)
    paired_metrics(rows, folder)
    save_json(folder/'episodes.json', rows)
    return rows


def summarize(rows, scenario=None):
    points = []
    for method, label in dict.fromkeys((r['method'], r['parameter_set']) for r in rows):
        group = [r for r in rows if (r['method'], r['parameter_set']) == (method, label)
                 and (scenario is None or r['scenario'] == scenario)]
        active = [r for r in group if r['active']]
        pushed = [r for r in group if r['disturbed']]
        points.append(dict(method=method, label=label, episodes=len(group),
            fallen=sum(not r['upright'] for r in group),
            action_mm=1000*float(np.mean([r['action_foot_rmse_m'] for r in active])),
            body_area_m=float(np.mean([r['paired_speed_area_m'] for r in pushed])),
            tilt_rad=float(max(r['max_tilt_rad'] for r in group)),
            response_mm=1000*float(np.mean([r['action_response_rmse_m'] for r in group if 'action_response_rmse_m' in r])),
            speed_mae=float(np.mean([r['speed_mae'] for r in group])),
            correction_rms=float(np.mean([r['correction_rms'] for r in group])),
            feedback_us=float(np.mean([r['feedback_us'] for r in group])),
            predictor_us=float(np.mean([r['predictor_us'] for r in group]))))
    return points


def batch(folder, candidates, tasks, seeds, scenarios, workers, model=None):
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder/'protocol.json', dict(candidates=candidates, tasks=tasks, seeds=seeds, scenarios=scenarios))
    if model is None:
        model = json.loads((HERE/'sp_role_results.json').read_text(encoding='utf-8'))['predictor']
    jobs = [(folder/f'{c["method"]}_{c["label"]}_t{i}_s{seed}_{scenario}', c, task, i, seed, scenario,
             model if c['method'] == 'predictive' else None)
            for c in candidates for i, task in enumerate(tasks) for seed in seeds for scenario in scenarios]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, group in enumerate(executor.map(run_group, jobs), 1):
            rows.extend(group)
            save_json(folder/'episodes.json', rows)
            if i%8 == 0 or i == len(jobs):
                print(f'{folder.name}: {i}/{len(jobs)} groups, {len(rows)} episodes', flush=True)
    points = summarize(rows)
    save_json(folder/'summary.json', points)
    save_json(folder/'cost.json', dict(episodes=len(rows), simulated_seconds=sum(r['simulated_seconds'] for r in rows),
        episode_wall_seconds=sum(r['wall_seconds'] for r in rows), fallen=sum(not r['upright'] for r in rows),
        neural_gradient_training=0, calibration='closed-loop parameter search; all evaluations counted'))
    return points


def select_candidates(points, candidates):
    selected = baseline_candidates()
    for method in METHODS:
        group = [p for p in points if p['method'] == method and not p['fallen']]
        ids = nondominated([[p['action_mm'], p['body_area_m'], p['tilt_rad']] for p in group])
        front = [group[i] for i in ids]
        # Keep action/recovery extremes and a middle recovery point, no weighted score.
        choices = [min(front, key=lambda p:p['action_mm']), min(front, key=lambda p:p['body_area_m']),
                   sorted(front, key=lambda p:p['body_area_m'])[len(front)//2]]
        for label in dict.fromkeys(p['label'] for p in choices):
            selected.append(next(c for c in candidates if c['method'] == method and c['label'] == label))
    return selected


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    validation = json.loads((root/'validate/episodes.json').read_text(encoding='utf-8'))
    result = dict(protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8')),
                  predictor_from='sp_role_results.json',
                  candidates=json.loads((root/'selected.json').read_text(encoding='utf-8')),
                  stages={}, validation={s:summarize(validation, s) for s in ('A', 'B')})
    result['task'] = result['protocol']['validation_tasks'][0]
    result['validation_tasks'] = result['protocol']['validation_tasks']
    for stage in ('probe', 'search', 'validate', 'diagnose'):
        result['stages'][stage] = dict(cost=json.loads((root/stage/'cost.json').read_text()),
            protocol=json.loads((root/stage/'protocol.json').read_text()),
            points=json.loads((root/stage/'summary.json').read_text()))
    diagnostic = json.loads((root/'diagnose/episodes.json').read_text())
    result['allocation_diagnostic'] = {s:summarize(diagnostic, s) for s in ('A', 'B')}
    result['validation_cases'] = [dict(task_index=i, seed=seed, scenario=scenario,
        points=summarize([r for r in validation if r['task_index'] == i and r['seed'] == seed
                         and r['scenario'] == scenario]))
        for i, seed, scenario in dict.fromkeys((r['task_index'], r['seed'], r['scenario']) for r in validation)]
    result['cost'] = {key:sum(result['stages'][s]['cost'][key] for s in result['stages'])
                      for key in ('episodes', 'simulated_seconds', 'episode_wall_seconds', 'fallen')}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, scenario in zip(axes, ('A', 'B')):
        for method in ('base',)+METHODS:
            points = [p for p in result['validation'][scenario] if p['method'] == method]
            line = axis.scatter([p['body_area_m'] for p in points], [p['action_mm'] for p in points], label=method)
            feasible = [p for p in points if not p['fallen'] and p['tilt_rad'] <= .10]
            if feasible:
                ids = nondominated([[p['body_area_m'], p['action_mm']] for p in feasible])
                front = sorted((feasible[i] for i in ids), key=lambda p:p['body_area_m'])
                axis.plot([p['body_area_m'] for p in front], [p['action_mm'] for p in front],
                          color=line.get_facecolor()[0], alpha=.65)
        axis.set_title(f'{scenario}: '+('same-leg action + force' if scenario == 'A' else 'cross-leg action + slip'))
        axis.set_xlabel('Paired body disturbance integral (m)'); axis.set_ylabel('Active-leg RMSE (mm)')
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    fig.suptitle('Held-out cases; lines: Pareto points with tilt <= 0.10 rad (engineering threshold)')
    fig.tight_layout(); fig.savefig(HERE/'sp_allocation_pareto.png', dpi=160); plt.close(fig)
    save_json(HERE/'sp_allocation_results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('probe', 'search', 'validate', 'diagnose', 'report'), required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(); root = args.root
    if args.stage == 'probe':
        root.mkdir(parents=True, exist_ok=False)
        protocol = dict(development_tasks=[{}], development_seeds=[11],
            validation_tasks=[dict(action_leg=1, support_leg=3, speed=.12, adjustment=.20,
                push_phase=.78, push_force=9., support_friction=.12),
                dict(action_leg=2, support_leg=0, speed=.16, adjustment=.30,
                push_phase=.90, push_force=-14., support_friction=.06)],
            validation_seeds=[71, 72, 73], scenarios=['A', 'B'],
            tilt_display_cap_rad=.10, threshold_basis='engineering posture envelope, not a hardware acceptance limit; full 3D metrics retained',
            allocation='box-constrained weighted least squares on leg shifts plus contact-stiffness resultant/yaw proxies; same S/P authority',
            selection='development 3D nondominated: min action, min recovery, median recovery; no validation tuning',
            prior='movement channel gating and leg context inspired by selective sensory inhibition; allocation and numerical dynamics are engineering choices',
            sensors='unchanged delayed noisy joint/IMU and kinematic contact estimates; shared plant retains its declared simulation-state support',
            predictor='existing clean-data FIR reused without refit; original 4 episodes / 21.2 simulated seconds are prior cost')
        save_json(root/'protocol.json', protocol)
        points = batch(root/'probe', probe_candidates(), [{}], [11], ['B'], args.workers)
    elif args.stage == 'search':
        protocol = json.loads((root/'protocol.json').read_text())
        candidates = search_candidates()
        points = batch(root/'search', candidates, protocol['development_tasks'],
                       protocol['development_seeds'], ['A', 'B'], args.workers)
        save_json(root/'selected.json', select_candidates(points, candidates))
    elif args.stage == 'validate':
        protocol = json.loads((root/'protocol.json').read_text())
        candidates = json.loads((root/'selected.json').read_text())
        # Previously selected ordinary controllers remain independent references.
        candidates += [candidate('fixed', 'legacy', body=0., allocator=False),
                       candidate('scheduled', 'legacy', body=.2, allocator=False)]
        points = batch(root/'validate', candidates, protocol['validation_tasks'],
                       protocol['validation_seeds'], ['A', 'B'], args.workers)
        save_json(root/'selected.json', candidates)
    elif args.stage == 'diagnose':
        protocol = json.loads((root/'protocol.json').read_text())
        development = json.loads((root/'search/summary.json').read_text())
        best = min((p for p in development if p['method'] == 'fixed'), key=lambda p:p['body_area_m'])
        selected = json.loads((root/'selected.json').read_text())
        item = next(c for c in selected if c['method'] == 'fixed' and c['label'] == best['label'])
        item['label'] += '_no_allocation'
        item['coordination']['allocation_gain'] = 0.
        points = batch(root/'diagnose', [item], protocol['validation_tasks'],
                       protocol['validation_seeds'], ['A', 'B'], args.workers)
    else:
        result = report(root); print(json.dumps(result['cost'], indent=2)); return
    for p in points:
        print(p['method'], p['label'], round(p['action_mm'], 3), round(p['body_area_m'], 6),
              round(p['tilt_rad'], 5), 'fallen', p['fallen'])


if __name__ == '__main__':
    main()
