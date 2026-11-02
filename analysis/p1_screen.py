"""Collect the planned P1 records, preserving exclusions and source batches."""
import csv
import json
import math
from pathlib import Path
import platform
import statistics

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ['ours_neural_v9', 'dwa_local', 'simple']
BATCHES = ['p1_20261026', 'p1_clock_bridge_20261026', 'p1_missing_readout_20261026']

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def collect():
    manifest = json.loads((ROOT/'profiles/experiments/nav_structure_v1/p1.json').read_text())
    correction = json.loads((ROOT/'logs/environment_20261026/p1_input_correction_record.json').read_text())
    excluded = {(Path(r['source_results'].replace('\\','/')).name, r['task_id'], r['profile']) for r in correction['excluded_protocol_records']}
    chosen = {}; infrastructure = []
    for name in BATCHES:
        folder = ROOT/'results/nav_structure_v1'/name
        for row in json.loads((folder/'summary.json').read_text()):
            key = row['task_id'], row['profile']
            if not row['trial_valid']:
                infrastructure.append(dict(source_results=name, task_id=key[0], profile=key[1], status=row['status']))
                continue
            if (name, *key) in excluded:
                continue
            if key in chosen:
                raise ValueError('Duplicate retained P1 task/model: '+str(key))
            trial = next(p for p in folder.glob('*_'+key[0]+'_'+key[1]+'_balanced') if p.is_dir())
            chosen[key] = dict(row, source_results=name, trial_directory=str(trial.relative_to(ROOT)))
    expected = [(r['task_id'], r['profile']) for r in manifest['trials']]
    if set(chosen) != set(expected):
        raise ValueError('P1 collection is incomplete')
    return manifest, [chosen[key] for key in expected], dict(source_batches=BATCHES,
            excluded_protocol_records=correction['excluded_protocol_records'], infrastructure_attempts=infrastructure,
            interrupted_task=correction['interrupted_task'], retained_trials=len(chosen),
            note='Derived collection; original raw records and failures remain in their source folders. Clock bridge and missing-readout corrections are recorded separately.')

def screen(rows, task_ids):
    result = {}
    for profile in PROFILES:
        group = [r for r in rows if r['task_id'] in task_ids and r['profile']==profile]
        result[profile] = dict(n=len(group), successes=sum(r['success'] for r in group),
                              collision_tasks=sum(r['collision'] for r in group),
                              mean_time_cost_s=statistics.mean(r['time_cost'] for r in group))
    ours, dwa = result[PROFILES[0]], result['dwa_local']
    safe = ours['collision_tasks'] <= dwa['collision_tasks']
    result['navigation_gain_cue'] = safe and (ours['successes'] >= dwa['successes']+2 or
        (ours['successes']==dwa['successes'] and ours['mean_time_cost_s']<=.9*dwa['mean_time_cost_s']))
    result['discordant_tasks'] = [task for task in sorted(task_ids) if
        next(r['success'] for r in rows if r['task_id']==task and r['profile']==PROFILES[0]) !=
        next(r['success'] for r in rows if r['task_id']==task and r['profile']=='dwa_local')]
    return result

def plot_traces(rows, tasks, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    colors = dict(zip(PROFILES, ['#2166ac', '#d6604d', '#666666']))
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), constrained_layout=True)
    review = []
    for q in range(3):
        task_id = f'M3_Q{q}_normal'; task = tasks[task_id]
        for obstacle in task['obstacles']:
            x,y = obstacle['xy']; sx,sy = obstacle['size']
            axes[q,0].add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='.75'))
        axes[q,0].add_patch(Circle(task['goal_xy'], .25, fill=False, linestyle=':', color='black'))
        axes[q,0].plot(*task['spawn_xy_yaw'][:2], marker='x',color='black')
        axes[q,0].plot(*task['goal_xy'], marker='*',color='black')
        for profile in PROFILES:
            row = next(r for r in rows if r['task_id']==task_id and r['profile']==profile)
            with (ROOT/row['trial_directory']/'trajectory.csv').open() as stream:
                trace = [{k:float(v) for k,v in r.items() if k in ('elapsed','x','y','v','distance')} for r in csv.DictReader(stream)]
            trace = [r for r in trace if r['elapsed']>=0 and (row['arrival_time'] is None or r['elapsed']<=row['arrival_time'])]
            axes[q,0].plot([r['x'] for r in trace],[r['y'] for r in trace],color=colors[profile],label=profile)
            axes[q,1].plot([r['elapsed'] for r in trace],[r['distance'] for r in trace],color=colors[profile])
            reverse = sum(b['elapsed']-a['elapsed'] for a,b in zip(trace,trace[1:]) if a['v']<-.01)
            path = sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(trace,trace[1:]))
            best = math.inf; retreat = 0.
            for r in trace:
                best=min(best,r['distance']); retreat=max(retreat,r['distance']-best)
            review.append(dict(task_id=task_id,profile=profile,success=row['success'],arrival_time=row['arrival_time'],
                               measured_reverse_s=reverse,maximum_goal_distance_backtrack_m=retreat,
                               observed_path_length_m=path,trajectory=row['trial_directory']+'/trajectory.csv'))
        axes[q,0].set(title=f'M3 Q{q}: observed trajectories',xlabel='x (m)',ylabel='y (m)',aspect='equal')
        axes[q,0].autoscale_view(); axes[q,0].grid(alpha=.2)
        axes[q,1].set(title=f'M3 Q{q}: goal distance',xlabel='simulation elapsed (s)',ylabel='distance (m)',xlim=(0,60))
        axes[q,1].grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(out/'m3_trajectories.png',dpi=160)
    plt.close(fig)
    write_json(out/'m3_path_review.json',review)
    write_json(out/'analysis_environment.json',dict(python=platform.python_version(),matplotlib=matplotlib.__version__,
               scope='Separate analysis environment; research runtime dependencies unchanged'))

def main():
    manifest, rows, provenance = collect()
    out = ROOT/'results/nav_structure_v1/p1_complete_20261026'; out.mkdir(exist_ok=False)
    tasks = {t['task_id']:t for t in manifest['tasks']}
    write_json(out/'summary.json',rows); write_json(out/'collection_record.json',provenance)
    write_json(out/'reference_schedule.json',manifest)
    maps = {t for t in tasks if t.startswith(('M1_','M2_','M3_'))}
    degradation = {t for t in tasks if t.rsplit('_',1)[1] in ('D1','D2','D3','D4')}
    results = dict(maps=screen(rows,maps),degradation=screen(rows,degradation))
    write_json(out/'screen_summary.json',results)
    with (out/'condition_matrix.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=['task_id']+[p+'_'+name for p in PROFILES for name in ['success','status','time_cost_s']]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for task_id in tasks:
            record=dict(task_id=task_id)
            for profile in PROFILES:
                r=next(r for r in rows if r['task_id']==task_id and r['profile']==profile)
                record.update({profile+'_success':r['success'],profile+'_status':r['status'],profile+'_time_cost_s':r['time_cost']})
            writer.writerow(record)
    plot_traces(rows,tasks,out)
    print(json.dumps(results,indent=2))
    print('Collected P1 records and trajectory review:',out)

if __name__=='__main__':main()
