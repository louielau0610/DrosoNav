"""Offline collider-distance audit of recorded joint states; never controls motion."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from common.experiment import save_json
from common.go2.base import scene_xml, require_go2_record
from common.go2.geometry import FOOTPRINT, rectangle, polygon_clearance
from common.go2.localization import DT
from common.go2.world import DynamicCourse


def audit(source, output):
    source, output = Path(source), Path(output)
    row = json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
    require_go2_record(row)
    course = DynamicCourse(row['spec'])
    model = mujoco.MjModel.from_xml_string(scene_xml(obstacles=course.obstacles+course.actors))
    data = mujoco.MjData(model)
    obstacle_ids = [model.geom(o['name']).id for o in course.objects]
    robot_ids = [g for g in range(model.ngeom)
                 if g not in obstacle_ids and g != model.geom('floor').id
                 and (model.geom_contype[g] or model.geom_conaffinity[g])]
    pairs = [(g, o) for g in robot_ids for o in obstacle_ids
             if (model.geom_contype[g] & model.geom_conaffinity[o])
             or (model.geom_contype[o] & model.geom_conaffinity[g])]
    with np.load(source) as a:
        records = []
        for qpos, mocap, time in zip(a['video_qpos'], a['video_mocap'], a['video_time']):
            data.qpos[:] = qpos
            data.mocap_pos[:] = mocap
            mujoco.mj_forward(model, data)
            index = min(len(a['time'])-1, int(np.searchsorted(a['time']+DT, time-1e-8)))
            pose = a['pose'][index]
            body = rectangle(pose[:2], FOOTPRINT, pose[2])
            lx, hx, ly, hy = course.limits
            boundary = min(body[:, 0].min()-lx, hx-body[:, 0].max(),
                           body[:, 1].min()-ly, hy-body[:, 1].max())
            boxes = [rectangle(center, o['half_size'], o['yaw'])
                     for center, o in zip(course.object_centers(time), course.objects)]
            proxy_gap = min((polygon_clearance(body, box) for box in boxes), default=np.inf)
            distances = [(mujoco.mj_geomDistance(model, data, g, o, 10., None), g, o) for g, o in pairs]
            distance, g, o = min(distances) if distances else (np.inf, -1, -1)
            records.append((time, distance, proxy_gap, boundary, g, o))
        samples = np.asarray(records)
        first = np.flatnonzero((a['clearance'] < .05) | (a['tilt'] > .35))
        marked = None
        if len(first):
            time = float(a['time'][first[0]]+DT)
            index = int(np.argmin(abs(samples[:, 0]-time)))
            marked = dict(marked_time_s=time, sampled_time_s=float(samples[index, 0]),
                          collider_gap_m=float(samples[index, 1]) if pairs else None,
                          rectangle_obstacle_gap_m=float(samples[index, 2]) if course.objects else None,
                          rectangle_boundary_gap_m=float(samples[index, 3]))
        tightest = int(samples[:, 1].argmin())
        g, o = samples[tightest, 4:].astype(int)
        result = dict(platform='Go2', task=row['task'], source=str(source), collision=row['collision'],
            scope='Signed 3D distance between collision-enabled robot/obstacle geoms at recorded 25 Hz joint states. Contact log remains the 1 kHz collision authority. Ground excluded; map bounds are separate.',
            footprint_half_size_m=FOOTPRINT.tolist(), warning_margin_m=.05,
            sampled_min_collider_gap_m=float(samples[tightest, 1]) if pairs else None,
            sampled_min_collider_time_s=float(samples[tightest, 0]) if pairs else None,
            closest_robot_body=model.body(model.geom_bodyid[g]).name if g>=0 else None,
            closest_obstacle=model.geom(o).name if o>=0 else None,
            rectangle_min_obstacle_gap_m=float(samples[:, 2].min()) if course.objects else None,
            rectangle_min_boundary_gap_m=float(samples[:, 3].min()),
            first_old_safety_label=marked, physical_episodes=0, optimizer_steps=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix('.npz'), time=samples[:, 0], collider_gap=samples[:, 1],
                        rectangle_obstacle_gap=samples[:, 2], rectangle_boundary_gap=samples[:, 3])
    save_json(output.with_suffix('.json'), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.output)), flush=True)


if __name__ == '__main__':
    main()
