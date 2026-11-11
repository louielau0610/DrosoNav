"""Select shared development gains and plot leg-role closed-loop evidence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from active_disturbance.sp_experiment import save_json
from active_disturbance.sp_roles import summarize
from common.sp.control import LEGS


def read_rows(folders):
    rows = []
    for folder in folders:
        for row in json.loads((folder/'episodes.json').read_text(encoding='utf-8')):
            row['folder'] = str(folder)
            rows.append(row)
    return rows


def select_parameters(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['method'], row['parameter_set']].append(row)
    selected = {}
    for (method, label), group in groups.items():
        factors = {(r['scenario'], r['active'], r['disturbed']) for r in group}
        if len(factors) != 8 or not all(r['upright'] for r in group):
            continue
        score = float(np.mean([r['task_foot_rmse_m'] for r in group]))
        if method not in selected or score < selected[method]['score_m']:
            selected[method] = dict(parameter_set=label, parameters=group[0]['parameters'], score_m=score)
    return selected


def plot_episode(rows, selected, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seed = rows[0]['seed']
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    representative = None
    for method, selection in selected.items():
        matches = [r for r in rows if r['method'] == method and r['parameter_set'] == selection['parameter_set']
                   and r['scenario'] == 'B' and r['seed'] == seed and r['active'] and r['disturbed']]
        if not matches:
            continue
        row = matches[0]
        representative = row
        paired = next(r for r in rows if r['method'] == method and r['parameter_set'] == row['parameter_set']
                      and r['scenario'] == 'B' and r['seed'] == seed and r['active'] and not r['disturbed'])
        with np.load(Path(row['folder'])/(row['name']+'.npz')) as z, np.load(Path(paired['folder'])/(paired['name']+'.npz')) as clean:
            t = z['time']-row['events']['push_start']; leg, other = row['action_leg'], row['disturbed_leg']
            window = (t >= -.15) & (t <= .55)
            line, = axes[0, 0].plot(t[window], 1000*(z['feet'][window, leg, 0]-z['nominal_feet'][window, leg, 0]), label=method)
            color = line.get_color()
            axes[0, 1].plot(t[window], 1000*(z['feet'][window, other, 0]-clean['feet'][window, other, 0]), color=color)
            axes[1, 0].plot(t[window], z['body'][window, 0]-clean['body'][window, 0], color=color)
            if method in ('dynamic', 'global', 'scheduled'):
                axes[1, 1].plot(t[window], z['gate'][window, leg], color=color, label=method+' action')
                axes[1, 1].plot(t[window], z['gate'][window, other], '--', color=color, label=method+' support')
    titles = ['Action leg reference error (mm)', 'Support leg paired displacement (mm)',
              'Paired body forward velocity (m/s)', 'Movement feedback gain multiplier']
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title); ax.set_xlabel('Time relative to force onset (s)'); ax.grid(alpha=.2)
        events = representative['events']
        ax.axvspan(0., events['slip_end']-events['push_start'], alpha=.08, color='orange')
        ax.axvspan(0., events['push_end']-events['push_start'], alpha=.1, color='black')
    axes[0, 0].legend(fontsize=8); axes[1, 1].legend(fontsize=8)
    fig.suptitle(f'B: {LEGS[representative["action_leg"]]} action / {LEGS[representative["disturbed_leg"]]} support, seed {seed}; orange: low friction, grey: toe force')
    fig.tight_layout(); fig.savefig(out/'leg_roles.png', dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--select', action='store_true', help='Development-only gain selection')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    rows = read_rows(args.folders)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows); selected = select_parameters(rows)
    save_json(args.out/'summary.json', summary)
    if args.select:
        protocol = json.loads((args.folders[0]/'protocol.json').read_text(encoding='utf-8'))
        save_json(args.out/'selected.json', dict(
            method_parameters={k:v['parameters'] for k,v in selected.items() if k != 'base'},
            predictor=protocol['predictor'], selection=selected,
            selected_on='development mean A/B four-condition task-leg fore/aft RMSE, all upright'))
    if args.plot:
        plot_episode(rows, selected, args.out)
    for method, entry in selected.items():
        print(f'{method}: {entry["parameter_set"]}, task RMSE={1000*entry["score_m"]:.3f} mm')


if __name__ == '__main__':
    main()
