"""Four-condition paired metrics and development-only parameter selection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from active_disturbance.sp_experiment import save_json


def read_batch(folder):
    protocol = json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    rows = json.loads((folder/'episodes.json').read_text(encoding='utf-8'))
    for row in rows:
        row['folder'] = str(folder)
        row['task'] = protocol['task']
    lookup = {(r['parameter_set'], r['method'], r['seed'], r['active'], r['disturbed']): r for r in rows}
    for row in rows:
        if not row['disturbed']:
            continue
        control = lookup[(row['parameter_set'], row['method'], row['seed'], row['active'], 0)]
        with np.load(folder/(row['name']+'.npz')) as z:
            trace = z['trace']
        with np.load(folder/(control['name']+'.npz')) as z:
            clean = z['trace']
        n = min(len(trace), len(clean))
        t = trace[:n, 0]
        delta = np.abs(trace[:n, 2]-clean[:n, 2])
        task = protocol['task']
        after = t >= task['push_start']-1e-9
        row['push_excess_area_m'] = float(np.sum(delta[after])*.01)
        end = task['push_start']+task['push_duration']
        row['paired_recovery_s'] = None
        for i in np.flatnonzero(t >= end-1e-9):
            if i+30 <= n and np.all(delta[i:i+30] <= .03):
                row['paired_recovery_s'] = max(0., float(t[i]-end))
                break
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['method'], row['parameter_set'])].append(row)
    output = []
    for (method, label), group in groups.items():
        valid = all(r['upright'] and r['speed_mae'] is not None for r in group)
        item = dict(method=method, parameter_set=label, episodes=len(group), upright=sum(r['upright'] for r in group),
                    parameters=group[0]['parameters'])
        for key in ('speed_mae', 'joint_rmse', 'activity_rms', 'effort_nm2_s', 'max_tilt'):
            values = [r[key] for r in group if r[key] is not None]
            item[key] = float(np.mean(values)) if values else None
        item['eligible'] = valid and len(group) % 4 == 0
        item['conditions'] = {f'C{a}{d}': float(np.mean([r['speed_mae'] for r in group if r['active'] == a and r['disturbed'] == d and r['speed_mae'] is not None]))
                              for a, d in ((0,0), (1,0), (0,1), (1,1))} if valid else {}
        disturbed = [r for r in group if r['disturbed']]
        item['push_excess_area_m'] = float(np.mean([r['push_excess_area_m'] for r in disturbed]))
        item['paired_recovery_s'] = [r['paired_recovery_s'] for r in disturbed]
        output.append(item)
    return output


def plot_selected(rows, selected, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
    seed = rows[0]['seed']
    for ax, (a, d) in zip(axes.flat, ((0,0), (1,0), (0,1), (1,1))):
        reference_drawn = False
        for method, entry in selected.items():
            candidates = [r for r in rows if r['method'] == method and r['parameter_set'] == entry['parameter_set']
                          and r['seed'] == seed and r['active'] == a and r['disturbed'] == d]
            if not candidates:
                continue
            row = candidates[0]
            with np.load(Path(row['folder'])/(row['name']+'.npz')) as z:
                trace = z['trace']
            if not reference_drawn:
                ax.plot(trace[:,0], trace[:,1], 'k--', label='reference', lw=1.5)
                reference_drawn = True
            # A 0.1-s display average only; all metrics use unfiltered logs.
            ax.plot(trace[5:-4,0], np.convolve(trace[:,2], np.ones(10)/10, mode='valid'), label=method, lw=1)
        ax.set_title(f'C{a}{d}: adjustment={a}, push={d}')
        ax.set_xlabel('Task time (s)'); ax.set_ylabel('Forward velocity (m/s)')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'velocity.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--select', action='store_true', help='Development data only; emit per-method parameters')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    rows = [row for folder in args.folders for row in read_batch(folder)]
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    selected = {}
    for item in summary:
        method = item['method']
        if item['eligible'] and (method not in selected or item['speed_mae'] < selected[method]['speed_mae']):
            selected[method] = item
    save_json(args.out/'summary.json', summary)
    save_json(args.out/'paired.json', [dict(name=r['name'], method=r['method'], seed=r['seed'],
              active=r['active'], area_m=r['push_excess_area_m'], recovery_s=r['paired_recovery_s']) for r in rows if r['disturbed']])
    if args.select:
        save_json(args.out/'selected.json', dict(method_parameters={k: v['parameters'] for k,v in selected.items() if k != 'base'},
                  selected_on='development four-condition mean speed MAE, upright required'))
    if args.plot:
        plot_selected(rows, selected, args.out)
    for method, item in selected.items():
        print(f'{method}: {item["parameter_set"]}, MAE={item["speed_mae"]:.6f}, joint={item["joint_rmse"]:.6f}, push_area={item["push_excess_area_m"]:.6f}, conditions={item["conditions"]}')


if __name__ == '__main__':
    main()
