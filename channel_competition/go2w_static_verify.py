"""Compare the deployed static policy with one recorded four-wall simulation."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.go2w_shadow import CHECKPOINTS
from common.go2.localization import DT


@torch.no_grad()
def verify(reference):
    torch.set_num_threads(1)
    payload = torch.load(CHECKPOINTS['static-v21'], map_location='cpu', weights_only=True)
    model = model_from_checkpoint(payload).eval()
    if model.architecture != 'fly_circuit_v21':
        raise ValueError('The static field release requires the v21 checkpoint')
    with np.load(reference, allow_pickle=False) as run:
        generator = torch.Generator().manual_seed(int(run['intent_seed']))
        ticks = np.rint(run['time_s'] / DT).astype(int)
        intervals = np.r_[model.p.step_s, np.diff(ticks) * DT]
        expected = run['command']
        actions, durations = [], []
        state = model.initial(1)
        for ego, objects, dt in zip(run['observation'], run['objects'], intervals):
            started = perf_counter()
            action, state, _ = model.step(torch.from_numpy(ego)[None], torch.from_numpy(objects)[None],
                                          state, dt=float(dt), generator=generator)
            actions.append(action[0].numpy())
            durations.append(1000 * (perf_counter() - started))
        actual = np.stack(actions)
        # Cross-architecture float32 operations have small rounding differences.
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-4, equal_nan=False)
        error = np.max(np.abs(actual - expected), axis=0)
    return dict(model=model.architecture, torch=str(torch.__version__), case=reference.stem,
                decisions=len(actual), max_forward_error_mps=float(error[0]),
                max_yaw_error_rps=float(error[1]), p95_inference_ms=float(np.percentile(durations, 95)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.reference), allow_nan=False))
