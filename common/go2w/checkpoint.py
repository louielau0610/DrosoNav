"""Trusted local checkpoints at the boundary before a navigation sensor tick.

MjData is serialized in full: this preserves both integration inputs (including
warmstart and mocap) and the derived sensor buffers left by the previous step.
No mj_forward is inserted on restore. Python objects share one pickle graph so
the navigator/selector and course/world aliases remain intact.
"""
import gzip
import pickle
import random
from pathlib import Path
import numpy as np
import torch


STATE_NAMES = ('course world localization cues detector planar_gyro tracks estimator '
    'motion bias_observer completion pi navigator intent_selector rng history command '
    'dwell reported log sensor_log obstacle_log planner_audit imu_log video_qpos '
    'video_time video_mocap diagnostic_frames').split()


def capture(path, base, scope, step):
    state = {name: scope[name] for name in STATE_NAMES}
    # The frozen TorchScript policy is feedforward; its explicit previous action,
    # observations, PD targets and tick are in base.__dict__ below.
    base_state = {k: v for k, v in vars(base).items() if k != 'policy'}
    payload = dict(step=step, state=state, base=base_state,
                   numpy_random=np.random.get_state(), python_random=random.getstate(),
                   torch_random=torch.get_rng_state())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wb', compresslevel=1) as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)


def restore(path, base):
    # These are our own local experiment files, not untrusted downloaded pickle.
    with gzip.open(path, 'rb') as stream:
        payload = pickle.load(stream)
    policy = base.policy
    vars(base).clear(); vars(base).update(payload['base']); base.policy = policy
    np.random.set_state(payload['numpy_random'])
    random.setstate(payload['python_random'])
    torch.set_rng_state(payload['torch_random'])
    return payload['step'], payload['state']


def save_trace(path, frames):
    with gzip.open(path, 'wb', compresslevel=1) as stream:
        pickle.dump(frames, stream, protocol=pickle.HIGHEST_PROTOCOL)
