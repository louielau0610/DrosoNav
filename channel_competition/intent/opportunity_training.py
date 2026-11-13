"""Development training: history retention + observed opportunity prediction.

Future candidate availability is an OFFLINE target, not a rollout input or a
counterfactual navigation return. Real traces are grouped by whole rollout;
synthetic cases exercise partial missingness and variable graph occupancy.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from .models import UNITS
from .decision import OPPORTUNITY_FEATURES
from .opportunity_model import OpportunityPolicy
from .experiment import write_json


KINDS = ('global_loss', 'partial_loss', 'delayed_only', 'fleeting_alternative',
         'sustained_alternative', 'cost_reversal', 'planned_turn', 'goal_change')


def future_target(immediate, valid, horizon=6):
    """Next 0.6 s measured availability fraction; incomplete tails censored."""
    target = np.zeros_like(immediate)
    mask = np.zeros_like(valid)
    for k in range(len(immediate)-horizon):
        target[k] = immediate[k+1:k+horizon+1].mean(0)
        mask[k] = valid[k]*valid[k+1:k+horizon+1].all(0)
    return target, mask


def synthetic(seed, count):
    rng = np.random.default_rng(seed)
    result = []
    steps, dt = 120, .1
    times = np.arange(steps)*dt
    for episode in range(count):
        kind = KINDS[episode % len(KINDS)]
        n = (3, 5, 8, 12)[episode % 4]
        order = rng.permutation(n)
        old, new = order[:2]
        valid = np.zeros((steps, UNITS), np.float32); valid[:, :n] = 1
        features = np.zeros((steps, UNITS, 8), np.float32)
        opportunity = np.zeros((steps, UNITS, len(OPPORTUNITY_FEATURES)), np.float32)
        target = np.zeros_like(valid); target[:, old] = 1
        onset = rng.uniform(2., 4.)
        duration = rng.uniform(.2, 5.)
        pulse = (times >= onset)&(times < onset+duration)
        quality = rng.uniform(.5, .98)
        cost = np.full((steps, n), 2.)+rng.normal(0., .06, (steps, n))
        cost[:, old] = rng.normal(0., .04, steps)
        cost[:, new] = .2+rng.normal(0., .04, steps)
        available = np.ones((steps, n), bool)
        immediate = available.copy()
        wait = np.zeros((steps, n))
        if kind == 'global_loss':
            available[pulse] = False; immediate[pulse] = False
        elif kind == 'partial_loss':
            available[pulse, old] = False; immediate[pulse, old] = False
            target[pulse, new] = 1  # history may persist; a rewrite is also legal
        elif kind == 'delayed_only':
            immediate[pulse, old] = False; wait[pulse, old] = rng.uniform(.4, 1.6)
            target[pulse, new] = 1
        elif kind == 'fleeting_alternative':
            immediate[:, new] = False; immediate[pulse, new] = True
            wait[:, new] = .8; wait[pulse, new] = 0
        elif kind == 'sustained_alternative':
            blocked = times >= onset
            available[blocked, old] = False; immediate[blocked, old] = False
            target[blocked, new] = 1
        elif kind in ('cost_reversal', 'goal_change'):
            phase = np.clip((times-onset)/.5, 0., 1.)
            cost[:, old] += 2*phase; cost[:, new] -= .2*phase
            target[times >= onset, new] = 1
            target[times >= onset+.8, old] = 0
            if kind == 'goal_change':
                features[:, old, 5] = -phase; features[:, new, 5] = phase
        else:
            cost[:, old] += .1*np.sin(3*times)
        pressure = np.zeros(n)
        nominal = cost.copy()
        nominal[:, old] = np.minimum(nominal[:, old], -.1)
        for k in range(steps):
            best = cost[k, available[k]].min() if available[k].any() else 0.
            contrary = (~immediate[k])&immediate[k].any()
            pressure += (1-np.exp(-dt/1.2))*(contrary-pressure)
            f, o = features[k, :n], opportunity[k, :n]
            gap = np.clip((cost[k]-best)/3., -1., 4.)
            f[:, 0] = np.where(available[k], np.clip(1-gap, -1., 1.), -1.)
            f[:, 1] = quality*available[k]
            f[:, 3] = ~available[k]
            f[:, 4] = rng.uniform(0., .08, n)
            f[:, 6] = np.where(available[k], .7, .15)
            f[:, 7] = 1-f[:, 1]
            o[:, 0] = available[k]; o[:, 1] = immediate[k]
            o[:, 2] = wait[k]/1.6
            o[:, 3] = np.where(available[k], gap, 4.)
            o[:, 4] = np.where(immediate[k], gap, 4.)
            o[:, 5] = np.clip((nominal[k]-best)/3., -1., 4.)
            o[:, 6] = pressure
            o[:, 7] = ~available[k]
            o[:, 8] = (~available[k])*rng.uniform(0., 1., n)
            o[:, 10] = quality; o[:, 11] = immediate[k]*rng.uniform(.3, 1., n)
        x = np.zeros((UNITS, 2))
        x[:n, 0] = np.linspace(-2., 2., n)[rng.permutation(n)]
        x[:n, 1] = rng.uniform(-.2, .2, n)
        distance = np.broadcast_to(np.linalg.norm(x[:, None]-x[None], axis=-1), (steps, UNITS, UNITS)).copy()
        future, mask = future_target(opportunity[:, :, 1], valid)
        result.append(dict(features=features, opportunity=opportunity, distance=distance,
            valid=valid, target=target, memory_mask=(times >= .5).astype(np.float32),
            future=future, forecast_mask=mask,
            metadata=dict(source='synthetic', kind=kind, active_slots=n, old=int(old), new=int(new),
                          onset_s=float(onset), duration_s=float(duration), seed=seed)))
    return result


def recorded(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    valid = np.array([np.arange(UNITS) < r['valid_count'] for r in rows], np.float32)
    opportunity = np.array([r['opportunity_features'] for r in rows], np.float32)
    features = np.array([r['features'] for r in rows], np.float32)
    # cost_only and fixed_split both already used the repaired input contract.
    future, mask = future_target(opportunity[:, :, 1], valid)
    return dict(features=features, opportunity=opportunity,
        distance=np.array([r['geometry_distance'] for r in rows], np.float32),
        valid=valid, target=valid.copy(), memory_mask=np.zeros(len(rows), np.float32),
        future=future, forecast_mask=mask,
        metadata=dict(source='recorded_behavior', trace=str(path),
                      limitation='future opportunity is conditional on this behavior, not a causal action value'))


def pack(episodes):
    steps = max(len(e['features']) for e in episodes)
    data = {}
    for key in ('features', 'opportunity', 'distance', 'valid', 'target', 'memory_mask', 'future', 'forecast_mask'):
        padded = []
        for e in episodes:
            value = e[key]
            pad = [(0, steps-len(value))]+[(0, 0)]*(value.ndim-1)
            padded.append(np.pad(value, pad))
        data[key] = torch.tensor(np.asarray(padded), dtype=torch.float32)
    return data


def rollout(model, data):
    state = model.initial(len(data['features']))
    memory, forecast = [], []
    for k in range(data['features'].shape[1]):
        score, state, info = model.step(data['features'][:, k], state,
            data['distance'][:, k], .1, data['valid'][:, k],
            opportunity=data['opportunity'][:, k])
        memory.append(score); forecast.append(info['opportunity_logit'])
    return torch.stack(memory, 1), torch.stack(forecast, 1)


def losses(memory, forecast, data):
    logp = torch.log_softmax(memory, -1)
    correct = data['target'] > 0
    loss = -torch.logsumexp(logp.masked_fill(~correct, -1e4), -1)
    m = data['memory_mask']
    memory_loss = (loss*m).sum()/m.sum().clamp_min(1.)
    mask = data['forecast_mask']
    loss = F.binary_cross_entropy_with_logits(forecast, data['future'], reduction='none')
    forecast_loss = (loss*mask).sum()/mask.sum().clamp_min(1.)
    return memory_loss+forecast_loss, memory_loss, forecast_loss


def metrics(memory, forecast, data):
    m = data['memory_mask']
    chosen = memory.argmax(-1)
    correct = data['target'].gather(-1, chosen[..., None]).squeeze(-1)
    mask = data['forecast_mask']
    target = data['future']
    def brier(probability):
        return float(((probability-target).square()*mask).sum()/mask.sum().clamp_min(1.))
    current = data['opportunity'][..., 1]
    # Same online features, no hidden events: ordinary exponential availability.
    ema, ordinary = torch.zeros_like(current[:, 0]), []
    for frame in current.unbind(1):
        ema = ema+(1-np.exp(-.1/1.2))*(frame-ema); ordinary.append(ema)
    return dict(memory_error=float(((1-correct)*m).sum()/m.sum().clamp_min(1.)),
                forecast_brier=brier(torch.sigmoid(forecast)),
                current_availability_brier=brier(current),
                ordinary_ema_brier=brier(torch.stack(ordinary, 1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='channel_competition/results/intent_decision_02')
    args = parser.parse_args()
    root = Path(args.root); output = root/'training'; output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    protocol = dict(models=['split', 'single', 'gru'], epochs=24, lr=.02,
        train_seed=29110, development_seed=29111, probe_seed=29112,
        train_sequences=32, development_sequences=16, probe_sequences=24,
        train_trace=str(root/'interface_fixed/cost_only_first_crossing_window_s21301_intent.json'),
        development_trace=str(root/'interface_fixed/fixed_split_first_crossing_window_s21301_intent.json'),
        objective='set-valued historical memory + next 0.6s checked immediate availability BCE',
        target_limits='observed availability under behavior; no counterfactual return or full-passage safety label',
        selection='minimum development joint loss, checkpoints every 8 updates; no navigation outcome selection',
        independent_navigation_validation=False, cost_preference_budget=.25)
    write_json(output/'protocol.json', protocol)
    datasets = {}
    for name, count, seed in [('train',32,29110), ('development',16,29111), ('probe',24,29112)]:
        episodes = synthetic(seed, count)
        if name != 'probe':
            episodes.append(recorded(protocol['train_trace' if name == 'train' else 'development_trace']))
        datasets[name] = pack(episodes)
        np.savez_compressed(output/f'{name}.npz', **{k: v.numpy() for k,v in datasets[name].items()})
        write_json(output/f'{name}_episodes.json', [e['metadata'] for e in episodes])
    results = {}
    for kind in protocol['models']:
        started = time.perf_counter(); torch.manual_seed(29101)
        model = OpportunityPolicy(kind)
        optimizer = torch.optim.Adam(model.parameters(), lr=protocol['lr'])
        best, state, history = float('inf'), None, []
        for epoch in range(protocol['epochs']):
            optimizer.zero_grad()
            memory, forecast = rollout(model, datasets['train'])
            total, retain, predict = losses(memory, forecast, datasets['train'])
            total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            row = dict(epoch=epoch+1, loss=float(total.detach()), memory_loss=float(retain.detach()), forecast_loss=float(predict.detach()))
            if (epoch+1)%8 == 0:
                with torch.no_grad():
                    m, f = rollout(model, datasets['development'])
                    value = float(losses(m, f, datasets['development'])[0])
                row['development_loss'] = value
                torch.save(model.state_dict(), output/f'decision_{kind}_epoch{epoch+1}.pt')
                if value < best:
                    best, state, selected = value, copy.deepcopy(model.state_dict()), epoch+1
            history.append(row)
        model.load_state_dict(state)
        torch.save(state, output/f'decision_{kind}.pt')
        with torch.no_grad():
            m, f = rollout(model, datasets['probe'])
            probe = metrics(m, f, datasets['probe'])
            np.savez_compressed(output/f'{kind}_probe.npz', memory=m.numpy(), opportunity=f.sigmoid().numpy())
            dm, df = rollout(model, datasets['development'])
            development = metrics(dm, df, datasets['development'])
        results[kind] = dict(history=history, selected_epoch=selected, development_loss=best,
            development=development, probe=probe, budget=model.budget(), gradient_updates=24,
            wall_seconds=time.perf_counter()-started)
        print(kind, probe, flush=True)
        write_json(output/'results.json', results)
    selected = min(results, key=lambda k: results[k]['development_loss'])
    write_json(output/'selection.json', dict(model='decision_'+selected,
        reason='minimum predeclared development joint loss; physical outcome not used'))


if __name__ == '__main__':
    main()
