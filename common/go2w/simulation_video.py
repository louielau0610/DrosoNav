"""Render recorded MuJoCo joint configurations, without rerunning the policy.

Example: python -m common.go2w.simulation_video path/to/episode.npz --output clip.mp4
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
from common.go2w.base import scene_xml
from common.go2w.obstacle_navigation import Detour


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
    a = np.load(source)
    if len(a['video_qpos']) == 0: raise ValueError('Episode has no recorded joint configurations')
    output.parent.mkdir(parents=True, exist_ok=True)
    dynamic = 'video_mocap' in a
    if dynamic:
        from common.go2w.dynamic_navigation import DynamicCourse
        path = DynamicCourse(row['spec'])
    else:
        path = Detour(row['spec'].get('mirror', 1), row['spec'].get('scale', 1.))
    model = mujoco.MjModel.from_xml_string(scene_xml(obstacles=path.obstacles+(path.actors if dynamic else [])))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    renderer = mujoco.Renderer(model, height=480, width=640)
    overview = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(overview)
    overview.lookat[:] = [path.goal[0]/2, 0., .15]
    overview.distance, overview.azimuth, overview.elevation = path.goal[0]*1.45, 90., -58.
    follow = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(follow)
    follow.distance, follow.azimuth, follow.elevation = 3.0, 135., -35.
    writer = imageio.get_writer(str(output), fps=25, codec='libx264', quality=8,
                               macro_block_size=16, ffmpeg_log_level='error')
    route = np.column_stack([path.pose[::8, :2], np.full(len(path.pose[::8]), .015)])
    try:
        for number, (qpos, t) in enumerate(zip(a['video_qpos'], a['video_time'])):
            data.qpos[:] = qpos
            if dynamic: data.mocap_pos[:] = a['video_mocap'][number]
            mujoco.mj_forward(model, data)
            index = min(len(a['time'])-1, int(np.searchsorted(a['time']+.02, t-1e-8)))
            follow.lookat[:] = qpos[:3]
            panels = []
            for camera in (overview, follow):
                renderer.update_scene(data, camera)
                for first, second in zip(route[:-1], route[1:]):
                    line(renderer.scene, first, second, [.3, .9, .7, 1.])
                if dynamic:
                    planned = a['planned_path'][index]
                    for first, second in zip(planned[:-1], planned[1:]):
                        line(renderer.scene, np.r_[first[:2],.025], np.r_[second[:2],.025], [1.,.65,.15,1.],3.)
                    for j, point in enumerate(path.landmarks.values()):
                        colour = [.25,.7,1.,1.] if a['visible'][index,j] else [.8,.3,.3,1.]
                        line(renderer.scene,np.r_[qpos[:2],.3],np.r_[point,.3],colour)
                goal = np.r_[path.goal[:2], .02]
                line(renderer.scene, goal-[.08, 0., 0.], goal+[.08, 0., 0.], [.9, .9, .2, 1.], 5.)
                line(renderer.scene, goal-[0., .08, 0.], goal+[0., .08, 0.], [.9, .9, .2, 1.], 5.)
                panels.append(renderer.render().copy())
            frame = np.vstack([np.zeros((64, 1280, 3), dtype=np.uint8),
                               np.hstack(panels), np.zeros((96, 1280, 3), dtype=np.uint8)])
            texts = [(f'MuJoCo Go2-W | {row["method"]} | {row["task"]} | seed {row["seed"]}', (18, 27)),
                (f't = {t:.2f} s    Actual recorded joint states    Left: route / Right: robot', (18, 53)),
                (f'Heading error {a["heading_error"][index]:+.3f} rad   Clearance {a["clearance"][index]:.3f} m', (18, 575)),
                (f'True goal dwell {a["true_dwell_s"][index]:.2f} / 0.60 s   Observed dwell {a["observed_dwell_s"][index]:.2f} s', (18, 604)),
                ('Offline evaluation overlays; no evaluation truth was passed to the controller.', (18, 632))]
            if 'cue_offsets' in a:
                shifts = a['cue_offsets'][index]
                texts[2] = (texts[2][0]+f'   Cue offsets [{shifts[0]:+.2f}, {shifts[1]:+.2f}] rad', texts[2][1])
                contexts = a['active_contexts'][index].astype(int)
                texts[3] = (texts[3][0]+f'   Read memory IDs [{contexts[0]}, {contexts[1]}]', texts[3][1])
            if dynamic:
                mode = ('WAIT','ADVANCE','LEFT DETOUR','RIGHT DETOUR','DOCK','RETREAT')[int(a['mode'][index])]
                scope = 'fixed validation' if source.parent.name=='validate' else 'video reproduction' if source.parent.name=='video_reproduction' else 'development'
                texts[0] = (texts[0][0]+' | '+scope,texts[0][1])
                texts[1] = (f't = {t:.2f} s   {mode}   Orange: predicted local path   Blue/red: visible/occluded landmarks',texts[1][1])
                texts[2] = (texts[2][0]+f'   Visible cues {int(a["visible"][index].sum())}/2   Goal error {a["goal_error"][index]:+.2f}',texts[2][1])
                details=f'Feasible candidates {int(a["feasible_candidates"][index])}'
                if row.get('navigator')=='continuation':
                    phase=('HOLD / ALIGN','BYPASS','REJOIN')[int(a['route_phase'][index])]
                    details+=f'   {phase}   Route replacements {int(a["route_changes"][index])}   Brake clearance {a["brake_clearance"][index]:.2f} m'
                texts[4]=(details,texts[4][1])
            for text, point in texts:
                cv2.putText(frame, text, point, cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 240, 245), 1, cv2.LINE_AA)
            writer.append_data(frame)
            if number == len(a['video_time'])//2:
                imageio.imwrite(output.with_suffix('.png'), frame)
        final = frame.copy()
        cv2.rectangle(final, (180, 180), (1100, 250), (22, 29, 38), -1)
        message = ('SAFE TRUE ARRIVAL' if row['safe_completed'] else
                   'UNSAFE RUN - final recorded state' if row['collision'] or row['safety_violation'] else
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
    if dynamic: metadata['recording_scope'] = scope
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
