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


def render(source, output, window=False):
    start = time.perf_counter()
    source, output = Path(source), Path(output)
    if output.exists(): raise FileExistsError(output)
    row = json.loads(source.with_suffix('.json').read_text(encoding='utf8'))
    protocol_path = source.parent/'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf8')) if protocol_path.exists() else {}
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
                    # Historical recordings did not capture terminal paths.
                    # Suppress that stale cache rather than inventing a replay.
                    planned = a['planned_path'][index] if 'terminal_mode' in a or a['mode'][index]!=4 else []
                    for first, second in zip(planned[:-1], planned[1:]):
                        line(renderer.scene, np.r_[first[:2],.025], np.r_[second[:2],.025], [1.,.65,.15,1.],3.)
                    for j, point in enumerate(path.landmarks.values()):
                        colour = [.25,.7,1.,1.] if a['visible'][index,j] else [.8,.3,.3,1.]
                        line(renderer.scene,np.r_[qpos[:2],.3],np.r_[point,.3],colour)
                goal = np.r_[path.goal[:2], .02]
                line(renderer.scene, goal-[.08, 0., 0.], goal+[.08, 0., 0.], [.9, .9, .2, 1.], 5.)
                line(renderer.scene, goal-[0., .08, 0.], goal+[0., .08, 0.], [.9, .9, .2, 1.], 5.)
                circle=np.c_[goal[0]+.05*np.cos(np.linspace(0.,2*np.pi,33)),
                    goal[1]+.05*np.sin(np.linspace(0.,2*np.pi,33)),np.full(33,.035)]
                for first,second in zip(circle[:-1],circle[1:]):
                    line(renderer.scene,first,second,[.3,1.,.3,1.],2.)
                direction=np.array([np.cos(path.goal[2]),np.sin(path.goal[2]),0.])
                tip=goal+.4*direction
                normal=np.array([-direction[1],direction[0],0.])
                line(renderer.scene,goal,tip,[.9,.9,.2,1.],3.)
                for sign in (-1,1):line(renderer.scene,tip,tip-.10*direction+sign*.05*normal,[.9,.9,.2,1.],3.)
                center=np.r_[qpos[:2],.5]
                line(renderer.scene,center-[.035,0.,0.],center+[.035,0.,0.],[1.,1.,1.,1.],4.)
                line(renderer.scene,center-[0.,.035,0.],center+[0.,.035,0.],[1.,1.,1.,1.],4.)
                panels.append(renderer.render().copy())
            frame = np.vstack([np.zeros((64, 1280, 3), dtype=np.uint8),
                               np.hstack(panels), np.zeros((288 if 'object_status' in a else 224, 1280, 3), dtype=np.uint8)])
            texts = [(f'MuJoCo Go2-W | {row["method"]} | {row["task"]} | seed {row["seed"]}', (18, 27)),
                (f't = {t:.2f} s    Actual recorded joint states    Left: route / Right: robot', (18, 53)),
                (f'Heading ESTIMATION error {a["heading_error"][index]:+.3f} rad   Clearance {a["clearance"][index]:.3f} m', (18, 575)),
                (f'True goal dwell {a["true_dwell_s"][index]:.2f} / 0.60 s   Observed dwell {a["observed_dwell_s"][index]:.2f} s', (18, 604)),
                ('Offline evaluation overlays; no evaluation truth was passed to the controller.', (18, 632))]
            if 'cue_offsets' in a:
                shifts = a['cue_offsets'][index]
                texts[2] = (texts[2][0]+f'   Cue offsets [{shifts[0]:+.2f}, {shifts[1]:+.2f}] rad', texts[2][1])
                contexts = a['active_contexts'][index].astype(int)
                texts[3] = (texts[3][0]+f'   Read memory IDs [{contexts[0]}, {contexts[1]}]', texts[3][1])
            if dynamic:
                mode = ('WAIT','ADVANCE','LEFT DETOUR','RIGHT DETOUR','DOCK','RETREAT')[int(a['mode'][index])]
                scope = 'fixed validation' if protocol.get('independent', False) or source.parent.name=='validate' else 'video reproduction' if source.parent.name=='video_reproduction' else 'development'
                texts[0] = (texts[0][0]+' | '+scope,texts[0][1])
                texts[1] = (f't = {t:.2f} s   {mode}   Orange: predicted local path   Blue/red: visible/occluded landmarks',texts[1][1])
                texts[2] = (texts[2][0]+f'   Visible cues {int(a["visible"][index].sum())}/2',texts[2][1])
                details=f'Feasible candidates {int(a["feasible_candidates"][index])}'
                if row.get('navigator') in ('continuation','passage') and a['mode'][index]!=4:
                    phases=('HOLD / ALIGN','PASSAGE','ROUTE') if row.get('navigator')=='passage' else ('HOLD / ALIGN','BYPASS','REJOIN')
                    phase=phases[int(a['route_phase'][index])]
                    details+=f'   {phase}   Route replacements {int(a["route_changes"][index])}   Brake clearance {a["brake_clearance"][index]:.2f} m'
                    if row.get('navigator')=='passage':details+=f'   Tail clear in {a["passage_tail_clear_s"][index]:.1f} s'
                elif a['mode'][index]==4 and 'terminal_mode' in a:
                    details=f'Terminal maneuver checked   Brake clearance {a["brake_clearance"][index]:.2f} m'
                texts[4]=(details,texts[4][1])
                if 'terminal_mode' in a:
                    blockers=[name for bit,name in ((1,'navigation'),(2,'position'),(4,'heading'),(8,'heading confidence'),
                        (16,'speed'),(32,'yaw rate'),(64,'dwell')) if int(a['completion_blocked'][index])&bit]
                    texts += [(f'Active: {a["terminal_mode"][index]}   Distance {a["goal_distance_m"][index]:.3f} m   Final heading error {a["final_heading_error"][index]:+.3f} rad',(18,660)),
                        ('Completion blocked by: '+(', '.join(blockers) or 'none')+f'   Heading bound {a["heading_bound_rad"][index]:.3f} / 0.100 rad',(18,688)),
                        (f'Yaw rate desired / actual: {a["desired"][index,1]:+.3f} / {a["true_twist"][index,1]:+.3f} rad/s   Direction error {a["goal_error"][index]:+.3f} rad',(18,716)),
                        ('Green circle: 5 cm true goal tolerance   Yellow arrow: final heading   White cross: body reference',(18,744))]
                elif a['mode'][index]==4:
                    texts.append(('Historical log: terminal path and completion blockers were not recorded.',(18,660)))
                if 'object_status' in a:
                    for j,name in enumerate(('Crossing','Second')):
                        passed=a['object_tail_passed'][index,j]
                        clearance=a['object_clearance'][index,j]
                        recorded=np.isfinite(clearance)
                        tail=f'{passed:.2f} s' if np.isfinite(passed) else ('not yet' if recorded else 'unrecorded')
                        prediction=f'{clearance:.2f} m' if recorded else 'unrecorded'
                        rejected=str(a['object_rejections'][index,j]) if recorded else 'unrecorded'
                        texts.append((f'{name}: {a["object_status"][index,j]}  age {a["track_age"][index,j]:.2f} s'
                            f'  path clearance {prediction}  rejects {rejected}'
                            f'  tail passed {tail}',(18,772+28*j)))
            for text, point in texts:
                cv2.putText(frame, text, point, cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 240, 245), 1, cv2.LINE_AA)
            writer.append_data(frame)
            if number == len(a['video_time'])//2:
                imageio.imwrite(output.with_suffix('.png'), frame)
        final = frame.copy()
        cv2.rectangle(final, (180, 180), (1100, 250), (22, 29, 38), -1)
        message = ('SAFE TRUE ARRIVAL' if row['safe_completed'] else
                   'UNSAFE RUN' if row['collision'] or row['safety_violation'] else
                   'WINDOW ENDED: task incomplete' if window else
                   'TIMEOUT: at goal, completion unconfirmed' if not row['reported_complete']
                   and a['true_dwell_s'][-1] >= .6 else 'TASK FAILED - retained in results')
        cv2.putText(final, message+' | final recorded state', (205, 224),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (240, 230, 180), 2, cv2.LINE_AA)
        for _ in range(25): writer.append_data(final)
        imageio.imwrite(output.with_name(output.stem+'_final.png'),final)
    finally:
        writer.close(); renderer.close(); a.close()
    metadata = dict(source=str(source.resolve()), video=str(output.resolve()), fps=25,
        evaluation_scope='interaction_window' if window else 'episode',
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
    parser.add_argument('--window', action='store_true', help='Label a bounded interaction window without claiming a full-task failure.')
    args = parser.parse_args()
    render(args.source, args.output, window=args.window)


if __name__ == '__main__': main()
