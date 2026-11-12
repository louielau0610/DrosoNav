"""Legged resource/interface and motion checks; no hardware or research claim."""
import argparse
import json
from pathlib import Path
import numpy as np

from common.experiment import save_json
from common.go2.base import Go2Base
from common.go2.sensory_interface import Proprioception
from common.go2.target_adapter import BoundedTargetAdapter


def run(output=None):
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    base = Go2Base()
    base.set_friction(.8)
    base.prepare(seed=0)
    sensor, adapter = Proprioception(0), BoundedTargetAdapter()
    segments = [('stand', 1., [0., 0., 0.]), ('forward', 3., [.4, 0., 0.]),
                ('turn', 2., [.2, 0., .6]), ('reverse', 2., [-.2, 0., 0.]),
                ('stop', 2., [0., 0., 0.])]
    if output is not None:
        save_json(output/'protocol.json', dict(platform='go2', seed=0, segments=segments,
            purpose='Engineering migration check, not independent research validation',
            new_training_updates=0, external_pretraining_cost='unknown'))
    records, qpos, frames, summaries = [], [], [], []
    for name, seconds, command in segments:
        start = base.data.qpos[:2].copy()
        yaw = base.measure()['yaw_rad']
        for _ in range(round(seconds/.02)):
            packet = sensor.sample(base)
            base.step(command, target_adapter=adapter)
            state = base.measure()
            records.append([len(records)*.02, state['height_m'], state['tilt_rad'],
                            state['vx_mps'], state['yaw_rate_rps']])
            if len(records) % 2 == 0:
                qpos.append(base.data.qpos.copy()); frames.append(len(records)*.02)
        delta = base.data.qpos[:2]-start
        summaries.append(dict(segment=name, forward_displacement_m=float(delta@np.array([np.cos(yaw), np.sin(yaw)])),
                              final_speed_mps=state['speed_mps'], final_yaw_rate_rps=state['yaw_rate_rps']))
    a = np.asarray(records)
    assert packet['dq'].shape == (12,) and packet['joint_target'].shape == (12,)
    assert np.isfinite(a).all() and a[:, 1].min() > .22 and a[:, 2].max() < .5
    assert summaries[1]['forward_displacement_m'] > .3
    assert summaries[2]['final_yaw_rate_rps'] > .1
    assert summaries[3]['forward_displacement_m'] < -.1
    result = dict(platform='go2', method='legged_base', task='base_smoke', seed=0,
                  audit=base.audit(), segments=summaries, min_height_m=float(a[:, 1].min()),
                  max_tilt_rad=float(a[:, 2].max()), simulated_seconds=float(base.data.time),
                  video_frames=len(frames), research_episodes=0, hardware_runs=0)
    if output is not None:
        source = output/'base_smoke.npz'
        np.savez_compressed(source, time=a[:, 0], height=a[:, 1], tilt=a[:, 2], speed=a[:, 3],
                            yaw_rate=a[:, 4], video_qpos=qpos, video_time=frames)
        save_json(source.with_suffix('.json'), result)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.output)


if __name__ == '__main__': main()
