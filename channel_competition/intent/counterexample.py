"""Known task change during missing local observations: numerical counterexample.

The two branches use identical learned weights and observations. `task_gate`
only corrects evidence-source routing. This is not a new training advantage.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .models import RateMemory, OrdinaryMemory, UNITS
from .experiment import write_json


def run(folder):
    torch.set_num_threads(1)
    weights = torch.load(folder/'split.pt', weights_only=True, map_location='cpu')
    features = torch.zeros(1, UNITS, 8)
    features[..., 0] = -1.; features[..., 3] = 1.; features[..., 7] = 1.
    features[0, 0, 5] = -1.  # current, known task no longer supports old intent
    features[0, 1] = torch.tensor([.8, 1., 0., 0., 0., 1., .9, 0.])
    valid = torch.zeros(1, UNITS); valid[0, :2] = 1.
    distance = 4*(torch.ones(1, UNITS, UNITS)-torch.eye(UNITS)[None])
    report = {}
    for kind in ('split', 'task_gate'):
        model = RateMemory(kind); model.load_state_dict(weights)
        state = model.initial(1)
        state[:, :, 0] = 1.; state[:, :, UNITS] = 1.; state[:, :, -1] = 1.
        rows = []
        with torch.no_grad():
            for k in range(200):
                score, state, info = model.step(features, state, distance, .1, valid)
                rows.append([(k+1)*.1, int(score.argmax()), float(info['H'][0, 0]),
                             float(info['P'][0, 0]), float(info['release'][0, 0]),
                             float(info['H'][0, 1]), float(info['P'][0, 1])])
        trace = np.asarray(rows)
        switched = np.flatnonzero(trace[:, 1] == 1)
        p = {key: float(value.detach()) for key, value in model.values().items()}
        report[kind] = dict(first_new_intent_s=float(trace[switched[0], 0]) if len(switched) else None,
                            final_old_H=float(trace[-1, 2]), final_old_P=float(trace[-1, 3]),
                            recurrence_minus_max_two_peak_inhibition=p['recurrence']-2*p['inhibition'])
        np.savez_compressed(folder/f'{kind}_task_counterexample.npz', trace=trace,
                            features=features.numpy(), distance=distance.numpy(), valid=valid.numpy())
    params = json.loads((folder/'ordinary_training.json').read_text(encoding='utf-8'))['selected']
    for use_task in (False, True):
        ordinary = OrdinaryMemory(params, task_evidence=use_task)
        previous = features.numpy().copy()
        previous[0, 0] = [.8, 1., 0., 0., 0., 1., .9, 0.]
        previous[0, 1] = [-1., 1., 0., 0., 0., 0., .9, 0.]
        for _ in range(20):
            ordinary.step(previous)
        choices = []
        for k in range(200):
            score, _ = ordinary.step(features.numpy())
            choices.append(int(score.argmax()))
        indices = np.flatnonzero(np.asarray(choices) == 1)
        report['ordinary_task' if use_task else 'ordinary'] = dict(
            first_new_intent_s=float((indices[0]+1)*.1) if len(indices) else None)
    write_json(folder/'task_counterexample.json', dict(results=report, duration_s=20.,
        source='known present task-support evidence, not future obstacle state',
        change='gate reliability may come from a known task change even when local observation confidence is zero',
        weights='same split.pt in both branches; no new training',
        boundary='task_gate is a mechanism correction, not evidence of navigation improvement'))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', default='channel_competition/results/intent_memory_01')
    print(run(Path(parser.parse_args().models)))
