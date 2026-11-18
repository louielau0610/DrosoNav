"""Focused joint learning of the existing biological navigation pathways.

Authored short encounters precede the existing five-mover development cases.
The policy retains all action authority; no teacher, path or action override.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time

import torch

from common.experiment import save_json
from common.go2.response import load_response
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.five_method_comparison import cases, crossing, episode_diagnostics
from channel_competition.gru_curriculum import short_cases, AvoidanceCurriculum
from channel_competition.spatial_training import collect, ppo_update, random_streams


DEFAULT = Path('channel_competition/results/coordinated_learning_01')
INITIAL = Path('channel_competition/models/motion_direction_speed08_candidate.pt')
SEED = 98510


def transfer_cases():
    """Six authored extensions; these later became physical-training cases."""
    result = []
    phases = [1.4, 5.1, 2.8, 7.3, 4.2]
    for variant, shift in (('phase_one', 1.), ('closer_walls', .7), ('changed_speeds', .4)):
        locations = [2.2, 4.6, 6.2, 9.1, 10.7] if variant == 'closer_walls' else [2.3, 4.9, 6.4, 9.4, 11.2]
        speeds = [.5, .65, .4, .5, .6] if variant == 'changed_speeds' else [.4, .55, .45, .6, .5]
        for case in deepcopy(cases()[:2]):
            side = case['mirror']
            spec = case['spec']
            spec['name'] = f"transfer_{variant}_{'right' if side == 1 else 'left'}"
            spec['objects'][:5] = [crossing(f'crossing_{j+1}', x, speed, phase+shift,
                1 if j % 2 == 0 else -1, side)
                for j, (x, speed, phase) in enumerate(zip(locations, speeds, phases))]
            if variant == 'closer_walls':
                for wall, x in zip(spec['objects'][5:], (3.4, 7.6)):
                    wall['center'][0] = x
                    wall['half_size'][1] = 1.05
            case.update(seed=98711+int(side < 0), phase_advance_s=shift, variant=variant)
            result.append(case)
    return result


def prepare(folder):
    """Fix encounter geometry and retain all variants and their costs."""
    folder.mkdir(parents=True, exist_ok=True)
    short = short_cases()
    for case in short:
        spec = case['spec']
        if spec['family'] == 'mixed':
            side = 1 if spec['name'].endswith('right') else -1
            spec['objects'][1] = crossing('crossing', 1.8, .5, 2.8, -1, side)
    full = cases()
    for case in deepcopy(full[:2]):
        spec = case['spec']
        spec['objects'] = [o for o in spec['objects'] if 'motion' not in o]
        spec['name'] = 'two_static_' + ('right' if case['mirror'] == 1 else 'left')
        spec['family'] = 'static'
        full.append(case)
    save_json(folder/'conflict_cases.json', short)
    save_json(folder/'full_cases.json', full)
    save_json(folder/'transfer_cases.json', transfer_cases())
    shutil.copy2('channel_competition/models/response.json', folder/'response.json')
    save_json(folder/'protocol.json', dict(platform='legged Go2', seed=SEED,
        initial=str(INITIAL), success_mode='obstacle_clearance', batch=64,
        short_steps=320, full_steps=640, probe_every=8,
        curriculum='25% static retention, 75% mixed; conflict is timed near the crossing. Fresh current-policy episodes only.',
        learning='First test joint learning without architecture or reward changes. Further variants and stages are recorded separately.',
        biological_invariants='Directional populations, persistent renewal intention, PFL-like comparison, fast/sustained bilateral states, neural braking and direct motor readout remain. No planner, teacher actions or safety override.',
        comparison='Development repair, not an equal-budget architecture comparison or independent validation.',
        inherited_training='The mature motion projection was manually appended after v6 training; inherited training is not counted as new updates.',
        sensing='Existing delayed/noisy proxy. Its velocity noise does not fully reproduce the causal tracker; physics is required.',
        currency_cost=None))
    snapshot(folder)


def train(folder, label, initial, stage, updates, rate):
    """Continue all navigation parameters using current Go2 response and PPO."""
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    target = folder/label
    target.mkdir(parents=True, exist_ok=True)
    if (target/'completion.json').exists():
        raise FileExistsError('Use a new label to retain the completed training stage.')
    shutil.copy2(initial, target/'initial.pt')
    snapshot(target)
    model = model_from_checkpoint(torch.load(initial, map_location='cpu', weights_only=False))
    worlds = AvoidanceCurriculum(folder/f'{stage}_cases.json', None, 'cpu', 1.)
    calibration = load_response(folder/'response.json')
    optimizer = torch.optim.Adam([
        dict(params=[p for k,p in model.named_parameters() if not k.startswith('anticipation.')], lr=rate),
        dict(params=model.anticipation.parameters(), lr=rate*10)])
    steps = 320 if stage == 'conflict' else 640
    history, probes = [], []
    began = time.perf_counter()
    def gen(offset):
        return torch.Generator().manual_seed(SEED+offset)
    def probe(update):
        worlds.phase_span_s = 1.
        world = worlds.sample(32, gen(0), calibration, mixed_fraction=.75)
        _, metrics = collect(model, world, steps, gen(1), stochastic=False,
            streams=random_streams(SEED+2))
        probes.append(dict(update=update, **metrics))
        print(label, 'probe', update, {k:round(v['proxy_success_fraction'],3)
            for k,v in metrics['subtasks'].items()}, flush=True)
    def save():
        costs = dict(new_optimizer_steps=sum(h['optimizer_steps'] for h in history),
            collection_updates=len(history), allocated_proxy_transitions=len(history)*64*steps,
            active_proxy_transitions=sum(h['active_proxy_transitions'] for h in history),
            wall_seconds=time.perf_counter()-began, initial=str(initial), stage=stage,
            learning_rate=rate, new_physics_episodes=0, currency_cost=None)
        payload = dict(architecture=model.architecture, parameters=asdict(model.p),
            model=model.state_dict(), training=costs)
        torch.save(payload, target/'controller.pt')
        torch.save(payload, target/f'update_{len(history):02}.pt')
        save_json(target/'learning.json', history)
        save_json(target/'probes.json', probes)
        save_json(target/'completion.json', costs)
    save_json(target/'budget.json', model.budget())
    probe(0)
    for i in range(updates):
        worlds.phase_span_s = 4. if stage == 'conflict' and i < 4 else 2.
        world = worlds.sample(64, gen(3000+i), calibration, mixed_fraction=.75)
        data, metrics = collect(model, world, steps, gen(4000+i),
            intent_exploration='renewal', streams=random_streams(SEED+5000+i))
        learning = ppo_update(model, optimizer, data, gen(6000+i))
        history.append(dict(update=i+1, **metrics, **learning))
        print(label, 'update', i+1, 'sample_success', round(metrics['proxy_success_fraction'],3),
            'optim', learning['optimizer_steps'], 'kl', round(learning['last_approximate_kl'],4), flush=True)
        if (i+1)%8 == 0 or i+1 == updates:
            probe(i+1)
            save()


def evaluate(folder, label, checkpoint, stage, workers, case_names=None):
    """Use saved cases and real Go2 contacts; keep all failed episodes."""
    selected = json.loads((folder/f'{stage}_cases.json').read_text(encoding='utf-8'))
    if case_names:
        selected = [c for c in selected if c['spec']['name'] in case_names]
    target = folder/'physics'/label
    target.mkdir(parents=True, exist_ok=True)
    destination = target/'episodes.json'
    rows = json.loads(destination.read_text(encoding='utf-8')) if destination.exists() else []
    completed = {r['task'] for r in rows}
    jobs = []
    for case in selected:
        if case['spec']['name'] in completed:
            continue
        plan = protocol()
        plan.update(deadline_s=60., bio_checkpoint=str(checkpoint.resolve()), sampling_mode='deployment',
            response_calibration=str((folder/'response.json').resolve()))
        episode = target/case['spec']['name']
        episode.mkdir(parents=True, exist_ok=True)
        jobs.append((episode, case, plan, label))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(run_job, jobs):
            row['episode_diagnostics'] = episode_diagnostics(row)
            rows.append(row)
            save_json(destination, rows)
            print(label, row['task'], 'safe', row['safe_completed'], 'contact', row['collision'],
                'passage', row['obstacle_passage_s'], flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['prepare','train','evaluate'])
    p.add_argument('--output', type=Path, default=DEFAULT)
    p.add_argument('--label', default='joint_v9')
    p.add_argument('--initial', type=Path, default=INITIAL)
    p.add_argument('--stage', choices=['conflict','full','transfer'], default='conflict')
    p.add_argument('--updates', type=int, default=16)
    p.add_argument('--rate', type=float, default=.0003)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--cases', nargs='+')
    args = p.parse_args()
    if args.command == 'prepare':
        prepare(args.output)
    elif args.command == 'train':
        train(args.output,args.label,args.initial,args.stage,args.updates,args.rate)
    else:
        evaluate(args.output,args.label,args.initial,args.stage,args.workers,args.cases)


if __name__ == '__main__':
    main()
