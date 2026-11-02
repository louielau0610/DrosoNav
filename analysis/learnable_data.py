"""Frozen physical scenes, causal sector observations, and interface-fixed rewires."""
import csv
import json
from pathlib import Path
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['O'] + [f'R{i}' for i in range(1, 9)] + ['GRU', 'LSTM', 'FF']
SPLITS = {'train': 4096, 'validation': 512, 'clean_test': 1024,
          'D1_pool': 256, 'D1_test': 1024, 'D2_pool': 256, 'D2_test': 1024}
SEEDS = [1101, 2202, 3303]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def graph_source():
    path = ROOT / 'results/malecns_history_v1/capacity_v1_20261027_01/graph_O.npz'
    with np.load(path) as d:
        return {k: d[k].copy() for k in d.files}


def interface(graph):
    ports = []
    for modality in ['LC4', 'LPLC2']:
        for side in ['L', 'R']:
            ids = np.flatnonzero((graph['type'] == modality) & (graph['side'] == side))
            ids = ids[np.argsort(graph['body_id'][ids])]
            ports.append(ids)
    # Modality x 16 sectors, side x 8 sectors; near midline to periphery.
    columns = np.concatenate([8 * p + np.arange(len(ids)) % 8 for p, ids in enumerate(ports)])
    dn = np.array([np.flatnonzero((graph['type'] == 'DNp01') & (graph['side'] == side))[0]
                   for side in ['L', 'R']])
    return np.concatenate(ports), columns, dn, ports


def action_paths():
    t = np.arange(0, 2.4 + .0125, .025)
    # Robot speed .8 m/s, deterministic smooth turn, left = negative lateral x.
    heading = .85 * np.sin(np.pi * np.minimum(t / 1.6, 1.))
    dx, dy = .8 * np.sin(heading) * .025, .8 * np.cos(heading) * .025
    dx[0] = dy[0] = 0
    path = np.stack([np.cumsum(dx), np.cumsum(dy)], axis=-1)
    return t, np.stack([path * [-1, 1], path])


def clearances(obstacles):
    t, paths = action_paths()
    pos = obstacles[None, :, :2] + t[:, None, None] * obstacles[None, :, 3:5]
    d = np.linalg.norm(paths[:, :, None, :] - pos[None, :, :, :], axis=-1)
    return (d - obstacles[None, None, :, 2] - .12).min(axis=(1, 2))


def observe(obstacles):
    t = np.arange(-39, 1) * .025
    pos = obstacles[None, :, :2] + t[:, None, None] * obstacles[None, :, 3:5]
    pos[:, :, 1] -= .8 * t[:, None]
    radius = np.arcsin(np.clip(obstacles[None, :, 2] / np.linalg.norm(pos, axis=-1), 0, .999))
    bearing = np.arctan2(pos[:, :, 0], pos[:, :, 1])
    centers = (np.arange(8) + .5) * np.pi / 16
    centers = np.r_[-centers, centers]
    spread = np.maximum(radius, np.pi / 32)
    response = np.exp(-.5 * ((bearing[:, :, None] - centers) / spread[:, :, None]) ** 2)
    visible = (pos[:, :, 1] > 0) & (np.abs(bearing) < np.pi / 2)
    response *= visible[:, :, None]
    spatial = (response * (1 - np.exp(-3 * radius))[:, :, None]).max(axis=1)
    expansion = np.maximum(np.diff(radius, axis=0, prepend=radius[:1]) / .025, 0)
    looming = (response * (1 - np.exp(-2 * expansion))[:, :, None]).max(axis=1)
    return np.concatenate([spatial, looming], axis=-1).astype(np.float32)


def make_split(size, seed, first_id):
    rng = np.random.default_rng(seed)
    xs, ys, states, clearance, rejected, counts = [], [], [], [], 0, [0, 0, 0]
    while len(xs) < size:
        n = int(rng.integers(1, 4))
        o = np.column_stack([rng.uniform(-1.4, 1.4, n), rng.uniform(.55, 2.25, n),
                             rng.uniform(.12, .34, n), rng.uniform(-.45, .45, n),
                             rng.uniform(-.25, .15, n)])
        c = clearances(o)
        # Exclude ambiguous/both-safe/both-colliding scenes before encoding.
        if not ((c[0] >= .08 and c[1] <= 0) or (c[1] >= .08 and c[0] <= 0)):
            rejected += 1
            continue
        # Keep the approach collision-free as well as the chosen evasive action.
        times = np.arange(-39, 1) * .025
        p = o[None, :, :2] + times[:, None, None] * o[None, :, 3:5]
        p[:, :, 1] -= .8 * times[:, None]
        if np.any(np.linalg.norm(p, axis=-1) - o[None, :, 2] - .12 <= 0):
            rejected += 1
            continue
        states.append(np.pad(o, ((0, 3 - n), (0, 0)), constant_values=np.nan))
        xs.append(observe(o)); ys.append(int(c[1] > c[0])); clearance.append(c); counts[n-1] += 1
    return dict(x=np.stack(xs), y=np.array(ys, dtype=np.int64), obstacles=np.stack(states),
                clearance=np.stack(clearance), scene_id=np.arange(first_id, first_id + size)), dict(
                    size=size, seed=seed, first_id=first_id, last_id=first_id + size - 1,
                    rejected=rejected, obstacle_counts=counts, left_labels=int(np.count_nonzero(np.array(ys) == 0)))


def rewire(graph, seed, inputs, outputs):
    rng = np.random.default_rng(seed)
    pre, post = graph['pre'].copy(), graph['post'].copy()
    fixed = np.isin(pre, np.r_[inputs, outputs]) | np.isin(post, np.r_[inputs, outputs]) | (pre == post)
    occupied = set(zip(pre.tolist(), post.tolist()))
    groups = {}
    for j in np.flatnonzero(~fixed):
        key = (str(graph['type'][pre[j]]), int(graph['sign'][pre[j]]), str(graph['type'][post[j]]))
        groups.setdefault(key, []).append(j)
    accepted, attempts = 0, 0
    for key, entries in sorted(groups.items()):
        if len(entries) < 2:
            continue
        for pair in rng.integers(0, len(entries), size=(20 * len(entries), 2)):
            e, f = entries[pair[0]], entries[pair[1]]
            a, b, c, d = int(pre[e]), int(post[e]), int(pre[f]), int(post[f])
            attempts += 1
            if a == c or b == d or c == b or a == d or (c, b) in occupied or (a, d) in occupied:
                continue
            occupied.remove((a, b)); occupied.remove((c, d))
            occupied.add((c, b)); occupied.add((a, d))
            pre[e], pre[f] = c, a
            accepted += 1
    original = set(zip(graph['pre'].tolist(), graph['post'].tolist()))
    checks = dict(edge_count=len(occupied) == len(original),
                  in_degree=np.array_equal(np.bincount(post, minlength=1177), np.bincount(graph['post'], minlength=1177)),
                  out_degree=np.array_equal(np.bincount(pre, minlength=1177), np.bincount(graph['pre'], minlength=1177)),
                  interface=np.array_equal(pre[fixed], graph['pre'][fixed]),
                  source_type=np.array_equal(graph['type'][pre], graph['type'][graph['pre']]),
                  source_sign=np.array_equal(graph['sign'][pre], graph['sign'][graph['pre']]))
    assert all(checks.values()), checks
    result = dict(graph, pre=pre, post=post)
    return result, dict(seed=seed, fixed_interface_and_self_edges=int(fixed.sum()),
                        eligible_edges=int((~fixed).sum()), proposals=attempts, accepted_swaps=accepted,
                        original_edge_retention=len(original & occupied) / len(original), checks=checks)


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ['graphs', 'datasets', 'checkpoints', 'predictions', 'runs', 'source']:
        (out / name).mkdir()
    # Freeze protocol before scene generation, numerical pilot, or training.
    shutil.copyfile(ROOT / 'docs/learnable_adaptation_protocol.md', out / 'protocol.md')
    for path in sorted((ROOT / 'analysis').glob('learnable_*.py')):
        shutil.copyfile(path, out / 'source' / path.name)
    cfg = dict(version='trainable_rate_v2', dt_s=.025, tau_s=.05, alpha=.5,
               graph_gain=1.5, edge_parameter='sign * initial_magnitude * exp(log_multiplier)',
               initialization='incoming raw counts normalized per destination; log_multiplier Normal(0,.1)',
               neuron_bias=True, input_amplitude=1., batch_size=32, max_epochs=20,
               learning_rates=[.0003, .001], seeds=SEEDS, optimizer='AdamW', weight_decay=.0001,
               clip_norm=1., adaptation_lr=.0003, adaptation_steps=32, budgets=[0,16,64,256],
               clean_checkpoints=[128,256,512,1024,2048],
               matching='GRU/LSTM hidden size minimizes parameter difference from O using 311 cell inputs',
               device='cuda if available; otherwise cpu', names=NAMES,
               created_taipei=datetime.now(ZoneInfo('Asia/Taipei')).isoformat())
    write_json(out / 'model_config.json', cfg)
    graph = graph_source()
    inputs, columns, dn, ports = interface(graph)
    np.savez_compressed(out / 'graphs/O.npz', **graph)
    cat = dict(nodes=1177, edges=len(graph['pre']), source='results/malecns_history_v1/capacity_v1_20261027_01/graph_O.npz',
               neuron_annotations_source='connectome/malecns_subgraph.json; existing type, somaSide, instance and neurotransmitter annotations preserved there',
               inputs=inputs.tolist(), feature_columns=columns.tolist(), outputs=dn.tolist(),
               ports={name: ids.tolist() for name, ids in zip(['LC4_L','LC4_R','LPLC2_L','LPLC2_R'], ports)},
               rewires={}, constraint='all input/output incident edges and original self loops fixed; internal swaps within source type/sign and target type')
    for i in range(1, 9):
        g, record = rewire(graph, 2026102800 + i, inputs, dn)
        np.savez_compressed(out / f'graphs/R{i}.npz', **g)
        cat['rewires'][f'R{i}'] = record
    write_json(out / 'graph_catalog.json', cat)
    manifest, first_id = {}, 0
    for j, (name, n) in enumerate(SPLITS.items()):
        data, record = make_split(n, 202610280 + j, first_id)
        np.savez_compressed(out / f'datasets/{name}.npz', **data)
        manifest[name] = record
        first_id += n
        print('generated', name, n, flush=True)
    write_json(out / 'dataset_manifest.json', dict(splits=manifest,
        masks={'D1': [0,2,4,6,8,10,12,14], 'D2': [16,18,20,22,24,26,28,30]},
        layout='LC4 L8 R8, LPLC2 L8 R8; sectors near midline to periphery',
        physics='robot radius .12m; speed .8m/s; action horizon 2.4s; dt .025s; one action clearance >=.08m, other <=0m',
        independence='disjoint global scene identifiers; independent fixed split generators; no mirrors or augmented duplicates',
        truth_boundary='obstacles and clearance stored only for generator/evaluator; model loader returns x/y/scene_id only'))
    write_json(out / 'execution_status.json', dict(status='prepared', completed_runs=0, planned_runs=36,
                                                   planned_candidate_trainings=72, remaining_runs=NAMES))


def load_data(out, split, damage=None):
    with np.load(out / f'datasets/{split}.npz') as d:
        x, y, ids = d['x'].copy(), d['y'].copy(), d['scene_id'].copy()
    if damage:
        base = 0 if damage == 'D1' else 16
        x[:, :, base + np.arange(0,16,2)] = 0
    cat = json.loads((out / 'graph_catalog.json').read_text(encoding='utf-8'))
    return x[:, :, cat['feature_columns']], y, ids
