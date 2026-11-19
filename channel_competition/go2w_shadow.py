"""Replay Go2-W field observations through a frozen network and log proposed commands."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from channel_competition.bio_navigation import BioNavigator
from common.go2.dynamic_sensing import ObstacleTracks
from common.go2.localization import DT
from common.go2w_mid360 import validate_site, vector


MODELS = Path(__file__).parent / 'models'
CHECKPOINTS = {'cross-v25': MODELS/'retention_01'/'v25.pt', 'static-v21': MODELS/'population_readout_01'/'bounded.pt',
               'mixed-v15': MODELS/'complex_repair_candidate.pt',
               'wheel-v9': MODELS/'motion_direction_candidate.pt'}


class Go2WShadow:
    def __init__(self, site, profile, intent_seed):
        validate_site(site)
        course = SimpleNamespace(goal=np.array([*site['goal_field_xy_m'], 0.]),
                                 limits=site['limits_field_xmin_xmax_ymin_ymax_m'])
        self.navigator = BioNavigator(course, CHECKPOINTS[profile], intent_seed=intent_seed)
        self.tracks = ObstacleTracks(measurement_std=site['box_measurement_std_m'], maximum_age_s=1.2)
        self.next_id = 0
        self.epoch = self.last_frame_s = self.last_cloud = None

    def update_tracks(self, boxes, step):
        self.tracks.expire(step)
        measurements = []
        for box in boxes:
            center = vector(box['center'], 2, 'box center')
            half = vector(box['half_size'], 2, 'box half size')
            if (half <= 0).any() or not np.isfinite(box['yaw']):
                raise ValueError('Invalid measured rectangle')
            measurements.append(dict(relative=center, half_size=half, radius=float(np.linalg.norm(half)),
                                     relative_yaw=box['yaw']))
        pairs = []
        for identity, track in self.tracks.tracks.items():
            x, _ = self.tracks.predict(track, (step-track['step'])*DT)
            for k, detection in enumerate(measurements):
                distance = np.linalg.norm(detection['relative']-x[:2])
                if distance <= .55:  # initial association gate, metres
                    pairs.append((distance, identity, k))
        used = set()
        for _, identity, k in sorted(pairs):
            if identity not in used and 'identity' not in measurements[k]:
                measurements[k]['identity'] = identity
                used.add(identity)
        for detection in measurements:
            if 'identity' not in detection:
                detection['identity'] = self.next_id
                self.next_id += 1
        # Centers and box axes are already in the field frame at acquisition.
        self.tracks.update([dict(step=step, detections=measurements)], {step: (np.zeros(3), 0.)})

    def frame(self, frame):
        now, odom, start, cloud = vector([frame[k] for k in ('stamp_s','odom_s','cloud_start_s','cloud_s')], 4, 'timestamps')
        if not (0 <= now-start <= .30 and start <= cloud <= now and 0 <= now-odom <= .30):
            raise ValueError('Invalid acquisition times or stale sensor frame')
        if self.last_cloud is not None and (cloud <= self.last_cloud or now < self.last_frame_s):
            raise ValueError('Out-of-order sensor frame')
        if self.last_cloud is not None and cloud-self.last_cloud > .30:
            raise ValueError('Sensor stream interrupted; start a new shadow session')
        if frame['points'] <= 0 or not np.isfinite(frame['yaw_variance']) or frame['yaw_variance'] <= 0:
            raise ValueError('Missing sensor returns or yaw variance')
        pose, twist = vector(frame['pose'],3,'field pose'), vector(frame['twist'],2,'body twist')
        if self.epoch is None:
            self.epoch = start
        self.last_cloud, self.last_frame_s = cloud, now
        acquisition, step = [round((t-self.epoch)/DT) for t in (cloud, now)]
        self.update_tracks(frame['boxes'], acquisition)
        if not frame.get('policy_tick', True):
            return None
        self.tracks.expire(step)
        nav = self.navigator
        nav.command(pose, twist, frame['yaw_variance'], self.tracks, step)
        if not nav.trace:
            return None
        row = nav.trace.pop()
        return dict(kind='proposal', stamp_s=now, odom_age_s=now-odom, scan_age_s=now-cloud,
                    points=frame['points'], retained_points=frame['retained_points'],
                    boxes=len(frame['boxes']), tracks=len(self.tracks.tracks),
                    slot_ids=row['object_identities'], ego=row['observation'], objects=row['objects'],
                    forward_mps=row['command'][0], yaw_rate_rps=row['command'][1])


def replay(source, dest, profile, seed):
    def emit(record):
        dest.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
        dest.flush()
    header = json.loads(next(source, '{}'))
    if header.get('kind') != 'session' or header.get('version') != 1:
        raise ValueError('Expected a version 1 MID-360 capture session')
    shadow = Go2WShadow(header['site'], profile, seed)
    emit(dict(kind='shadow_session', profile=profile, intent_seed=seed, site=header['site']))
    proposals = drops = frames = 0
    for line in source:
        record = json.loads(line)
        if record['kind'] == 'drop':
            emit(record)
            drops += 1
        elif record['kind'] == 'frame':
            started = perf_counter()
            try:
                proposal = shadow.frame(record)
            except ValueError as error:
                emit(dict(kind='invalid_session', reason=str(error), stamp_s=record['stamp_s']))
                raise
            frames += 1
            if proposal is not None:
                proposal['shadow_compute_ms'] = 1000*(perf_counter()-started)
                emit(proposal)
                proposals += 1
        else:
            raise ValueError('Unexpected capture record: ' + str(record['kind']))
    if not proposals:
        raise ValueError(f'No usable sensor frames ({drops} drops)')
    return dict(frames=frames, proposals=proposals, drops=drops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Capture JSONL or - for stdin')
    parser.add_argument('--output', required=True, help='New proposal log')
    parser.add_argument('--profile', choices=CHECKPOINTS, required=True)
    parser.add_argument('--intent-seed', type=int, default=0)
    args = parser.parse_args()
    source = sys.stdin if args.input == '-' else open(args.input, encoding='utf-8')
    try:
        with open(args.output, 'x', encoding='utf-8') as dest:
            print(json.dumps(replay(source, dest, args.profile, args.intent_seed)), file=sys.stderr)
    finally:
        if source is not sys.stdin:
            source.close()


if __name__ == '__main__':
    main()
