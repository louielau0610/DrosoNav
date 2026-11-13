"""Small, synchronous MuJoCo development window, NOT full task acceptance.

All runs share the existing ContinuationNavigator, estimator, risk prediction,
PFL readout and pretrained Go2-W body policy. The swap run changes neural state
once; the resulting rollout is recomputed physically, not replayed commands.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from channel_competition.dynamic_experiment import navigate
from common.go2w.coordination_task import FOOTPRINT
from .experiment import write_json


def summarize(rows):
    results = []
    for row in rows:
        data = np.load(row['source'])
        from common.go2w.dynamic_navigation import DynamicCourse
        objects = DynamicCourse(row['spec']).actors
        front = data['pose'][:, 0]+FOOTPRINT[0]*abs(np.cos(data['pose'][:, 2]))+FOOTPRINT[1]*abs(np.sin(data['pose'][:, 2]))
        interactions = {}
        for j, name in enumerate(('crossing', 'occupying')):
            entry = np.flatnonzero(front >= data['actor_centers'][:, j, 0]-objects[j]['half_size'][0])
            start = int(entry[0]) if len(entry) else None
            interactions[name] = dict(first_entry_s=float(data['time'][start]) if start is not None else None,
                                      **row['true_object_passages'][name])
        ms = data['latency_ms']
        results.append(dict(method=row['method'], collision=row['collision'],
                            safe_completed=row['safe_completed'], physically_arrived=row['physically_arrived'],
                            reported_complete=row['reported_complete'],
                            wait_s=row['wait_seconds'], retreat_s=row['mode_seconds'].get('retreat', 0.),
                            no_feasible_s=float(np.sum(data['feasible_candidates'] == 0)*.02),
                            safety_clearance_violations_s=float(np.sum(data['clearance'] < 0)*.02),
                            interactions=interactions, intent=row.get('intent'),
                            latency=dict(mean_ms=float(ms.mean()), p95_ms=float(np.quantile(ms, .95)),
                                         worst_ms=float(ms.max()), over_20ms=int((ms > 20).sum()),
                                         over_100ms=int((ms > 100).sum())),
                            coverage="development window; unfinished endpoints are censored"))
    by_name = {r['method']: r for r in rows}
    causal = None
    intervention_name = 'split_memory_swap' if 'split_memory_swap' in by_name else 'split_swap'
    if all(k in by_name for k in ('split', intervention_name)):
        normal, swapped = [np.load(by_name[k]['source']) for k in ('split', intervention_name)]
        n = min(len(normal['time']), len(swapped['time']))
        command = np.linalg.norm(normal['command'][:n]-swapped['command'][:n], axis=1)
        position = np.linalg.norm(normal['pose'][:n, :2]-swapped['pose'][:n, :2], axis=1)
        a, b = [json.loads(Path(by_name[k]['intent']['trace']).read_text(encoding='utf-8')) for k in ('split', intervention_name)]
        differing = [(x['time_s'], x['selected'], y['selected']) for x, y in zip(a, b) if x['selected'] != y['selected']]
        first = np.flatnonzero(command > 1e-6)
        causal = dict(state_intervention_applied=by_name[intervention_name]['intent']['intervention_applied'],
                      intervention_detail=next((r.get('intervention_detail') for r in b if r.get('intervention_detail')), None),
                      first_candidate_difference=differing[0] if differing else None,
                      first_command_difference_s=float(normal['time'][first[0]]) if len(first) else None,
                      maximum_command_difference=float(command.max()),
                      maximum_position_difference_m=float(position.max()),
                      limitation="only first divergence shares identical sensory history; later differences are closed-loop consequences")
    return dict(episodes=results, causal=causal,
                timing="synchronous offline physics; command held for .02 s and replan every .1 s. Overruns measured, not a real-time experiment.",
                costs=dict(physical_episodes=len(rows), simulated_seconds=sum(r['elapsed_s'] for r in rows),
                           wall_seconds_sum=sum(r['wall_seconds'] for r in rows),
                           new_gradient_updates=0, shared_body_policy_parameters=195984,
                           external_body_training_cost=None, currency_cost=None))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', default='channel_competition/results/intent_memory_01')
    parser.add_argument('--output', default='channel_competition/results/intent_memory_01/closed_loop')
    parser.add_argument('--methods', default='current,ordinary,split,split_swap')
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--seed', type=int, default=21301)
    parser.add_argument('--phase', type=float, default=0.)
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path('channel_competition/repair_results.json').read_text(encoding='utf-8'))['protocol']
    plan.update(deadline_s=args.seconds, intent_model_folder=str(Path(args.models).resolve()))
    # Known reviewed condition. No new navigation validation seeds or tuning.
    spec = dict(name='first_crossing_window', dynamic=True, occlusion=True, length=8., phase=args.phase, mirror=1)
    base = dict(backend='ordinary', contexts=2, steering='pfl', navigator='continuation')
    methods = {name: dict(base, intent=name) for name in args.methods.split(',')}
    if 'split_swap' in methods:
        methods['split_swap'] = dict(base, intent='split', intent_intervention='swap')
    write_json(output/'protocol.json', dict(plan=plan, spec=spec, seed=args.seed, methods=methods,
               purpose='state-to-action causal integration; known development world',
               complete_navigation_acceptance=False, train_during_rollout=False))
    rows = []
    for label, item in methods.items():
        rows.append(navigate((output, label, item, spec, args.seed, plan, True)))
        write_json(output/'episodes.json', rows)
    write_json(output/'summary.json', summarize(rows))


if __name__ == '__main__':
    main()
