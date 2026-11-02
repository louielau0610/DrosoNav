"""Concrete P0/P1 task manifests. Static feasibility never enters controllers."""
import argparse
from collections import deque
import json
from pathlib import Path
import random
import numpy as np

INSTANCES = [([0., -.08, -.10], [2.5, .08], 1),
             ([0., 0., 0.], [2.5, 0.], -1),
             ([0., .08, .10], [2.5, -.08], 1)]
PROFILES = ['ours_neural_v9', 'dwa_local', 'simple']

def geometry(scene):
    def cylinder(x, y, radius):
        return dict(kind='cylinder', xy=[x, y], radius=radius)
    def box(x, y, sx, sy):
        return dict(kind='box', xy=[x, y], size=[sx, sy])
    if scene == 'empty':
        return []
    if scene == 'M0':
        return [cylinder(1.2, .4, .25)]
    if scene == 'M1':
        return [cylinder(1.2, y, .15) for y in [-.5, .5]]
    if scene == 'M2':
        items = [box(1.4, y, 3.8, .1) for y in [-1.15, 1.15]]
        for x, centre in zip([.6, 1.3, 2.], [.45, -.45, .45]):
            for lo, hi in [(-1.1, centre-.4), (centre+.4, 1.1)]:
                items.append(box(x, (lo+hi)/2, .1, hi-lo))
        return items
    if scene == 'M3':
        return [box(1.5, 0., .1, 1.2)]+[box(1.075, y, .85, .1) for y in [-.6, .6]]
    raise ValueError('Unknown research scene: '+scene)

def perturbation(condition, side):
    if condition == 'normal':
        return dict(kind='none')
    common = dict(trigger_goal_distance_reduction_m=.40)
    if condition in ('D1', 'D2'):
        return dict(common, kind='sector_missing', center_deg=75.*side,
                    width_deg=40. if condition == 'D1' else 80., duration_s=3.)
    if condition in ('D3', 'D4'):
        return dict(common, kind='scan_interruption', duration_s=.20 if condition == 'D3' else 1.)
    raise ValueError('Unknown degradation condition: '+condition)

def task(scene, index, condition='normal'):
    spawn, goal, side = INSTANCES[index]
    item = dict(task_id=f'{scene}_Q{index}_{condition}', scene=scene, instance=f'Q{index}',
                spawn_xy_yaw=list(spawn), goal_xy=list(goal), horizon_s=60., arrival_hold_s=2.,
                perturbation=perturbation(condition, side), obstacles=geometry(scene),
                sim_seed=51001+3*(['M0', 'M1', 'M2', 'M3'].index(scene) if scene != 'empty' else 4)+index)
    if scene == 'M2':
        item['route_openings'] = [dict(x=x, center_y=y, width=.8) for x,y in zip([.6,1.3,2.],[.45,-.45,.45])]
    return item

def verify_geometry(item):
    """One 2.5 cm grid connectivity check with the documented .235+.03 m envelope."""
    resolution, radius = .025, .265
    origin = np.array([-.8, -2.5])
    yy, xx = np.mgrid[0:200, 0:184]
    x, y = origin[0]+(xx+.5)*resolution, origin[1]+(yy+.5)*resolution
    # Include a half-cell diagonal so four-connected edges bound a swept disk.
    inflated = radius+resolution/np.sqrt(2)
    blocked = np.zeros(xx.shape, bool)
    def distance(px, py, obstacle):
        ox, oy = obstacle['xy']
        if obstacle['kind'] == 'cylinder':
            return np.hypot(px-ox, py-oy)-obstacle['radius']
        sx, sy = obstacle['size']
        return np.hypot(np.maximum(abs(px-ox)-sx/2, 0), np.maximum(abs(py-oy)-sy/2, 0))
    for obstacle in item['obstacles']:
        blocked |= distance(x, y, obstacle) <= inflated
        for point in (item['spawn_xy_yaw'][:2], item['goal_xy']):
            if distance(*point, obstacle) <= radius:
                raise ValueError(item['task_id']+': endpoint overlaps inflated obstacle')
    def cell(point):
        return tuple(np.floor((np.asarray(point)-origin)/resolution).astype(int)[::-1])
    start, end = cell(item['spawn_xy_yaw'][:2]), cell(item['goal_xy'])
    pending, seen = deque([start]), {start}
    while pending:
        row, col = pending.popleft()
        if (row, col) == end:
            return dict(method='four_connected_inflated_grid', resolution_m=resolution,
                        body_radius_m=.235, margin_m=.03, feasible=True)
        for rr, cc in [(row-1, col), (row+1, col), (row, col-1), (row, col+1)]:
            if 0 <= rr < blocked.shape[0] and 0 <= cc < blocked.shape[1] and not blocked[rr, cc] and (rr, cc) not in seen:
                seen.add((rr, cc)); pending.append((rr, cc))
    raise ValueError(item['task_id']+': no static path with the documented envelope')

def build(stage, generation_seed=51000):
    rng = random.Random(generation_seed)
    if stage == 'p1':
        tasks = [task(scene, q) for scene in ['M0', 'M1', 'M2', 'M3'] for q in range(3)]
        tasks += [task('M0', q, d) for d in ['D1', 'D2', 'D3', 'D4'] for q in range(3)]
    elif stage == 'p0_connect':
        tasks = [task('empty', 1), task('M0', 1)]
        for item, profile in zip(tasks, ['ours_neural_v9', 'dwa_local']):
            item['profiles'] = [profile]
            item['task_id'] = 'connect_'+item['task_id']
    elif stage == 'p0_dwa':
        tasks = [task('M0', 1), task('M1', 1), task('M2', 1), task('M0', 0, 'D2')]
        # The plan calls for a wider development gap and disjoint development tasks.
        for item in tasks:
            item['task_id'] = 'dev_'+item['task_id']
            item['instance'] = 'development'
            item['spawn_xy_yaw'] = [0., -.04, -.05]
            item['goal_xy'] = [2.5, .04]
            item['sim_seed'] += 100
        tasks[1]['obstacles'] = [dict(kind='cylinder', xy=[1.2, y], radius=.15) for y in [-.6, .6]]
    else:
        raise ValueError('Only P0 and P1 are implemented; later stages require observed gains')
    checked = {}
    for item in tasks:
        key = json.dumps([item['obstacles'], item['spawn_xy_yaw'], item['goal_xy']])
        if key not in checked:
            checked[key] = verify_geometry(item)
        item['geometry_check'] = checked[key]
        item['profiles'] = item.get('profiles', PROFILES.copy() if stage == 'p1' else ['dwa_local'])
        rng.shuffle(item['profiles'])
    trials = []
    for item in tasks:
        presets = ['balanced', 'clearance', 'progress'] if stage == 'p0_dwa' else [None]
        for preset in presets:
            for profile in item['profiles']:
                trials.append(dict(task_id=item['task_id'], profile=profile,
                                   graph_seed=0 if profile == 'ours_neural_v9' else None,
                                   dwa_preset=preset))
    return dict(schema=1, batch_id='nav_structure_v1_'+stage, stage=stage,
                task_generation_seed=generation_seed, tasks=tasks, trials=trials,
                notes=['Generated tasks, not observed runs.',
                       'Generation seed 51000 and development offsets are implementation choices; no measured results.',
                       'P0 wider gap: surface width .90 m; development endpoints differ from Q0-Q2.'] if stage=='p0_dwa' else
                      ['Generated tasks, not observed runs.', 'Generation seed is a fixed implementation choice.'])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['p0_connect', 'p0_dwa', 'p1'], required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--generation-seed', type=int, default=51000)
    args = parser.parse_args()
    manifest = build(args.stage, args.generation_seed)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    print(f'{len(manifest["tasks"])} conditions, {len(manifest["trials"])} planned trials: {path}')

if __name__ == '__main__':
    main()
