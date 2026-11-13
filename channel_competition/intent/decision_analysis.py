"""Audit candidate contracts and pair actual physics outcomes by condition."""
import argparse
import json
from pathlib import Path
import numpy as np
from .experiment import write_json


def audit(records):
    mixed = omitted = retained = renewal = 0
    regret, changed = [], []
    last = None
    for row in records:
        ids = np.asarray(row['identities'])
        feasible = np.asarray(row['checks']) == 1
        costs = np.asarray([np.inf if v is None else v for v in row['candidate_cost']])
        selected, default = row['selected'], row['default']
        for slot in range(row['valid_count']):
            ix = np.flatnonzero(ids == slot)
            if len(ix) and feasible[ix].any() and not feasible[ix[np.argmin(costs[ix])]]:
                mixed += 1
        omitted += int(selected != default and ids[default] < 0 and feasible[default])
        retained += int(selected != default and default == len(ids)-2 and feasible[default])
        if feasible[selected]:
            regret.append(float(costs[selected]-costs[feasible].min()))
        wait = row['candidate_wait_s'][selected]
        deadline = row['time_s']+wait
        if last is not None and wait > 0 and last['wait'] > 0 and row['time_s'] < last['deadline']-1e-8 and ids[selected] == last['id'] and deadline > last['deadline']+.01:
            renewal += 1
        last = dict(wait=wait, deadline=deadline, id=int(ids[selected]))
        if selected != default:
            changed.append(dict(time_s=row['time_s'], selected=selected, default=default,
                retained=len(ids)-2, selected_cost=float(costs[selected]),
                default_cost=float(costs[default]), selected_wait_s=wait,
                default_wait_s=row['candidate_wait_s'][default]))
    return dict(plans=len(records), ambiguous_aggregation_opportunities=mixed,
        # Ambiguity is a property of the candidate set, not evidence the repaired
        # contract mixed fields. It was mixed only in the legacy implementation.
        unrepresented_defaults_overridden=omitted, retained_defaults_overridden=retained,
        pending_deadline_renewals=renewal, changed_candidates=len(changed),
        maximum_selected_cost_regret=max(regret, default=0.), changes=changed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='channel_competition/results/intent_decision_02')
    args = parser.parse_args(); root = Path(args.root)
    stages = ['interface', 'interface_fixed', 'learned', 'handoff', 'validation']
    rows, audits = [], {}
    for stage in stages:
        path = root/stage/'episodes.json'
        if not path.exists(): continue
        for row in json.loads(path.read_text(encoding='utf-8')):
            key = f"{stage}/{row['method']}/{row['task']}/{row['seed']}"
            trace = json.loads(Path(row['intent']['trace']).read_text(encoding='utf-8'))
            audits[key] = audit(trace)
            with np.load(row['source']) as data:
                violation = np.flatnonzero(data['clearance'] < 0)
                records = dict(final_distance_m=float(data['goal_distance_m'][-1]),
                    first_true_footprint_negative_s=float(data['time'][violation[0]]) if len(violation) else None,
                    no_feasible_s=float(np.sum(data['feasible_candidates'] == 0)*.02),
                    latency_p95_ms=float(np.quantile(data['latency_ms'], .95)),
                    latency_max_ms=float(data['latency_ms'].max()))
            rows.append(dict(key=key, stage=stage, method=row['method'], seed=row['seed'],
                task=row['task'], source=row['source'], collision=row['collision'],
                collision_contact_s=row['collision_contact_seconds'],
                safety_violation=row['safety_violation'], safe_completed=row['safe_completed'],
                physically_arrived=row['physically_arrived'], reported_complete=row['reported_complete'],
                elapsed_s=row['elapsed_s'], wait_s=row['wait_seconds'],
                retreat_s=row['mode_seconds'].get('retreat', 0.), switches=row['decision_switches'],
                passages=row['true_object_passages'], simulated_s=row['simulated_seconds'],
                wall_s=row['wall_seconds'], **records))
    training = json.loads((root/'training/results.json').read_text(encoding='utf-8'))
    # Exact trajectory equivalence is only claimed for same-condition runs.
    reference = next(r for r in rows if r['stage']=='interface' and r['method']=='current')
    comparisons = []
    for row in rows:
        if row['stage'] not in ('interface_fixed', 'handoff'): continue
        with np.load(reference['source']) as a, np.load(row['source']) as b:
            n = min(len(a['time']), len(b['time']))
            commands = np.linalg.norm(a['command'][:n]-b['command'][:n], axis=1)
            divergence = np.flatnonzero(commands > 1e-6)
            comparisons.append(dict(key=row['key'], command_max_difference=float(commands.max()),
                position_max_difference_m=float(np.linalg.norm(a['pose'][:n,:2]-b['pose'][:n,:2], axis=1).max()),
                first_command_difference_s=float(a['time'][divergence[0]]) if len(divergence) else None))
    summary = dict(episodes=rows, candidate_audits=audits, known_case_comparisons=comparisons,
        training=training,
        costs=dict(physical_episodes=len(rows), task_simulated_s=sum(r['elapsed_s'] for r in rows),
            simulated_including_preparation_s=sum(r['simulated_s'] for r in rows),
            physical_wall_s=sum(r['wall_s'] for r in rows), gradient_updates=sum(r['gradient_updates'] for r in training.values()),
            training_wall_s=sum(r['wall_seconds'] for r in training.values()),
            body_training_updates=0, external_body_training_cost=None, currency_cost=None),
        limitations=['Future labels are observed candidate availability under recorded behavior, not counterfactual passage value.',
            'The two recorded training/development rollouts share a known condition and are not independent validation.',
            'Synthetic event kind and active-slot count are coupled in this initial bounded training batch; no crossed-size generalization claim.',
            'Independent navigation uses two predeclared conditions, insufficient for a reliability or biological superiority claim.',
            'Synchronous physics and measured overruns are not a real-time deployment test.'])
    write_json(root/'analysis.json', summary)
    plot(root, rows)
    print(json.dumps(dict(episodes=[{k:r[k] for k in ('stage','method','task','safe_completed','collision','elapsed_s','wait_s','retreat_s','final_distance_m')} for r in rows], costs=summary['costs']), indent=2), flush=True)


def plot(root, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen = [r for r in rows if (r['stage']=='interface') or (r['stage']=='handoff')]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for row in chosen:
        label = row['stage']+'/'+row['method']
        with np.load(row['source']) as data:
            axes[0].plot(data['time'], data['pose'][:, 0], label=label)
            axes[1].plot(data['time'], data['departure_remaining'], alpha=.8)
            axes[2].plot(data['time'], np.cumsum(data['mode']==5)*.02)
    axes[0].set_ylabel('True forward position (m)')
    axes[1].set_ylabel('Planned departure delay (s)')
    axes[2].set_ylabel('Cumulative retreat mode (s)'); axes[2].set_xlabel('Simulation time (s)')
    axes[0].legend(fontsize=8, loc='upper left')
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle('Known condition: interface attribution and final handoff contract\n20-second windows; no full-task success implied')
    fig.tight_layout(); fig.savefig(root/'interface_comparison.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
