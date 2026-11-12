"""Render recorded MuJoCo joint configurations, without rerunning the policy.

Example: python -m common.go2.simulation_video path/to/episode.npz --output clip.mp4
Rendering and evaluation overlays are offline and never enter the controller.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from common.experiment import save_json
from common.go2.base import scene_xml
from common.go2.obstacle_navigation import Detour


def line(scene, start, end, color, width=2.):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                       np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(start), np.asarray(end))
    scene.ngeom += 1


def render(source, output):
    start = time.perf_counter()
    source, output = Path(source), Path(output)
    if output.exists(): raise FileExistsError(output)
    row = json.loads(source.with_suffix('.json').read_text(encoding='utf8'))
    if row.get('platform') != 'go2':
        raise ValueError('This renderer requires a Go2 legged recording; use the frozen renderer for old Go2-W files')
    a = np.load(source)
    if len(a['video_qpos']) == 0: raise ValueError('Episode has no recorded joint configurations')
    output.parent.mkdir(parents=True, exist_ok=True)
    smoke = row['task'] == 'base_smoke'
    path = None if smoke else Detour(row['spec'].get('mirror', 1), row['spec'].get('scale', 1.))
    model = mujoco.MjModel.from_xml_string(scene_xml(obstacles=None if smoke else path.obstacles))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    renderer = mujoco.Renderer(model, height=480, width=640)
    overview = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(overview)
    overview.lookat[:] = np.mean(a['video_qpos'][:, :3], axis=0) if smoke else [path.goal[0]/2, 0., .15]
    overview.distance, overview.azimuth, overview.elevation = 4. if smoke else path.goal[0]*1.45, 90., -58.
    follow = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(follow)
    follow.distance, follow.azimuth, follow.elevation = 3.0, 135., -35.
    writer = imageio.get_writer(str(output), fps=25, codec='libx264', quality=8,
                               macro_block_size=16, ffmpeg_log_level='error')
    route = [] if smoke else np.column_stack([path.pose[::8, :2], np.full(len(path.pose[::8]), .015)])
    try:
        for number, (qpos, t) in enumerate(zip(a['video_qpos'], a['video_time'])):
            data.qpos[:] = qpos; mujoco.mj_forward(model, data)
            index = min(len(a['time'])-1, int(np.searchsorted(a['time']+.02, t-1e-8)))
            follow.lookat[:] = qpos[:3]
            panels = []
            for camera in (overview, follow):
                renderer.update_scene(data, camera)
                for first, second in zip(route[:-1], route[1:]):
                    line(renderer.scene, first, second, [.3, .9, .7, 1.])
                if path is not None:
                    goal = np.r_[path.goal[:2], .02]
                    line(renderer.scene, goal-[.08, 0., 0.], goal+[.08, 0., 0.], [.9, .9, .2, 1.], 5.)
                    line(renderer.scene, goal-[0., .08, 0.], goal+[0., .08, 0.], [.9, .9, .2, 1.], 5.)
                panels.append(renderer.render().copy())
            frame = np.vstack([np.zeros((64, 1280, 3), dtype=np.uint8),
                               np.hstack(panels), np.zeros((96, 1280, 3), dtype=np.uint8)])
            texts = [(f'MuJoCo Go2 | {row["method"]} | {row["task"]} | seed {row["seed"]}', (18, 27)),
                (f't = {t:.2f} s    Actual recorded joint states    Left: route / Right: robot', (18, 53)),
                ((f'Height {a["height"][index]:.3f} m   Tilt {a["tilt"][index]:.3f} rad' if smoke else
                  f'Heading error {a["heading_error"][index]:+.3f} rad   Clearance {a["clearance"][index]:.3f} m'), (18, 575)),
                ((f'Forward velocity {a["speed"][index]:+.3f} m/s   Yaw rate {a["yaw_rate"][index]:+.3f} rad/s' if smoke else
                  f'True goal dwell {a["true_dwell_s"][index]:.2f} / 0.60 s   Observed dwell {a["observed_dwell_s"][index]:.2f} s'), (18, 604)),
                ('Offline evaluation overlays; no evaluation truth was passed to the controller.', (18, 632))]
            if 'cue_offsets' in a:
                shifts = a['cue_offsets'][index]
                texts[2] = (texts[2][0]+f'   Cue offsets [{shifts[0]:+.2f}, {shifts[1]:+.2f}] rad', texts[2][1])
                contexts = a['active_contexts'][index].astype(int)
                texts[3] = (texts[3][0]+f'   Read memory IDs [{contexts[0]}, {contexts[1]}]', texts[3][1])
            for text, point in texts:
                cv2.putText(frame, text, point, cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 240, 245), 1, cv2.LINE_AA)
            writer.append_data(frame)
            if number == len(a['video_time'])//2:
                imageio.imwrite(output.with_suffix('.png'), frame)
        final = frame.copy()
        cv2.rectangle(final, (180, 180), (1100, 250), (22, 29, 38), -1)
        message = ('LEGGED MOTION CHECK - not a navigation validation' if smoke else
                   'SAFE TRUE ARRIVAL' if row['safe_completed'] else
                   'TIMEOUT: at goal, completion unconfirmed' if not row['reported_complete']
                   and a['true_dwell_s'][-1] >= .6 else 'TASK FAILED - retained in results')
        cv2.putText(final, message+' | final recorded state', (205, 224),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (240, 230, 180), 2, cv2.LINE_AA)
        for _ in range(25): writer.append_data(final)
    finally:
        writer.close(); renderer.close(); a.close()
    metadata = dict(source=str(source.resolve()), video=str(output.resolve()), fps=25,
        frames=row['video_frames']+25, final_still_seconds=1., render_wall_seconds=time.perf_counter()-start,
        physics_reexecuted=False, note='MuJoCo renders recorded full qpos; line overlays are visualization only.')
    save_json(output.with_suffix('.json'), metadata)
    print(output.resolve(), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    render(args.source, args.output)


if __name__ == '__main__': main()
