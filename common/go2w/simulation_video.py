"""Offline rendering of recorded neural navigation; overlays never drive the robot."""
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
from common.go2w.world import DynamicCourse
from common.go2w.localization import DT


def line(scene, start, end, color, width=2.):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(color))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(start), np.asarray(end))
    scene.ngeom += 1


def render(source, output, label=None):
    start = time.perf_counter()
    source, output = Path(source), Path(output)
    row = json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
    a = np.load(source)
    if len(a['video_qpos']) == 0:
        raise ValueError('Episode has no recorded joint configurations')
    architecture=row['neural_budget'].get('architecture','hDeltaK/PFG')
    unsafe=np.flatnonzero((a['clearance']<.05)|(a['tilt']>.35))
    event_times=[float(a['time'][unsafe[0]]+DT)] if len(unsafe) else []
    contact_times=[event['physics_time_s'] for event in row['contact_events']]
    first_unsafe=min(event_times+contact_times) if event_times or contact_times else None
    output.parent.mkdir(parents=True, exist_ok=True)
    course = DynamicCourse(row['spec'])
    parameters = row['arrival_criterion']['parameters']
    radius = parameters['position_limit_m']
    model = mujoco.MjModel.from_xml_string(scene_xml(obstacles=course.obstacles+course.actors))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    renderer = mujoco.Renderer(model, height=480, width=640)
    overview = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(overview)
    overview.lookat[:] = [course.goal[0]/2, 0., .15]
    overview.distance, overview.azimuth, overview.elevation = course.goal[0]*1.45, 90., -58.
    follow = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(follow)
    follow.distance, follow.azimuth, follow.elevation = 3.0, 135., -35.
    lx, hx, ly, hy = course.limits
    boundary = np.array([[lx, ly, .025], [hx, ly, .025], [hx, hy, .025], [lx, hy, .025]])
    writer = imageio.get_writer(str(output), fps=25, codec='libx264', quality=8,
                               macro_block_size=16, ffmpeg_log_level='error')
    modes = ('LOW FORWARD SPEED', 'FORWARD', 'TURN LEFT', 'TURN RIGHT', 'NEAR GOAL', 'REVERSE')
    try:
        for number, (qpos, t) in enumerate(zip(a['video_qpos'], a['video_time'])):
            data.qpos[:] = qpos
            data.mocap_pos[:] = a['video_mocap'][number]
            mujoco.mj_forward(model, data)
            index = min(len(a['time'])-1, int(np.searchsorted(a['time']+DT, t-1e-8)))
            follow.lookat[:] = qpos[:3]
            panels = []
            for camera in (overview, follow):
                renderer.update_scene(data, camera)
                for j in range(4):
                    line(renderer.scene, boundary[j], boundary[(j+1)%4], [.3, .55, 1., 1.], 2.)
                for j, point in enumerate(course.landmarks.values()):
                    colour = [.25, .7, 1., 1.] if a['visible'][index, j] else [.8, .3, .3, 1.]
                    line(renderer.scene, np.r_[qpos[:2], .3], np.r_[point, .3], colour)
                goal = np.r_[course.goal[:2], .02]
                line(renderer.scene, goal-[.08, 0., 0.], goal+[.08, 0., 0.], [.9, .9, .2, 1.], 5.)
                line(renderer.scene, goal-[0., .08, 0.], goal+[0., .08, 0.], [.9, .9, .2, 1.], 5.)
                circle = np.c_[goal[0]+radius*np.cos(np.linspace(0., 2*np.pi, 33)),
                    goal[1]+radius*np.sin(np.linspace(0., 2*np.pi, 33)), np.full(33, .035)]
                for first, second in zip(circle[:-1], circle[1:]):
                    line(renderer.scene, first, second, [.3, 1., .3, 1.], 2.)
                center = np.r_[qpos[:2], .5]
                line(renderer.scene, center-[.035, 0., 0.], center+[.035, 0., 0.], [1., 1., 1., 1.], 4.)
                line(renderer.scene, center-[0., .035, 0.], center+[0., .035, 0.], [1., 1., 1., 1.], 4.)
                panels.append(renderer.render().copy())
            frame = np.vstack([np.zeros((64, 1280, 3), dtype=np.uint8), np.hstack(panels),
                               np.zeros((224, 1280, 3), dtype=np.uint8)])
            distance = np.linalg.norm(a['pose'][index, :2]-course.goal[:2])
            blockers = [name for bit, name in ((2, 'position'), (16, 'translation speed'))
                        if int(a['completion_blocked'][index])&bit]
            texts = [
                (f'MuJoCo Go2-W | {label or row["method"]} | {row["task"]} | seed {row["seed"]}', 27),
                (f't = {t:.2f} s   {modes[int(a["mode"][index])]}   '+
                    (f'SAFETY VIOLATED since {first_unsafe:.2f} s' if first_unsafe is not None and t>=first_unsafe else 'Before first safety violation'), 53),
                (f'True position error {distance:.4f} m   True translation speed {a["true_speed_mps"][index]:.4f} m/s   Clearance {a["clearance"][index]:.3f} m', 575),
                (f'Arrival: position < {radius:.2f} m and speed < {parameters["speed_limit_mps"]:.2f} m/s | No heading or dwell requirement', 604),
                (f'{architecture} -> forward / yaw command | Recorded physical states | Public planner: NONE', 632),
                (f'Observed position {a["completion_distance_m"][index]:.4f} m   Observed speed {a["completion_speed_mps"][index]:.4f} m/s', 660),
                ('Observed arrival blocked by: '+(', '.join(blockers) or 'none'), 688),
                (f'Neural forward {a["command"][index,0]:+.3f} m/s   Neural yaw / actual yaw rate {a["command"][index,1]:+.3f} / {a["true_twist"][index,1]:+.3f} rad/s', 716),
                ('Blue box: task limits | Green: position tolerance | Yellow: goal | White: body reference', 744)]
            for text, y in texts:
                cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 240, 245), 1, cv2.LINE_AA)
            writer.append_data(frame)
            if number == len(a['video_time'])//2:
                imageio.imwrite(output.with_suffix('.png'), frame)
        final = frame.copy()
        cv2.rectangle(final, (80, 180), (1200, 250), (22, 29, 38), -1)
        if row['safe_completed']:
            message = f'ARRIVED | first physical {row["first_true_arrival_s"]:.2f} s | observed end {row["elapsed_s"]:.2f} s'
        elif row['collision'] or row['safety_violation']:
            message = 'UNSAFE RUN | retained in results'
        else:
            message = 'TASK INCOMPLETE | retained in results'
        cv2.putText(final, message, (105, 224), cv2.FONT_HERSHEY_SIMPLEX, .8, (240, 230, 180), 2, cv2.LINE_AA)
        for _ in range(25):
            writer.append_data(final)
        imageio.imwrite(output.with_name(output.stem+'_final.png'), final)
    finally:
        writer.close(); renderer.close(); a.close()
    metadata = dict(source=str(source.resolve()), video=str(output.resolve()), fps=25,
        frames=row['video_frames']+25, final_still_seconds=1., render_wall_seconds=time.perf_counter()-start,
        physics_reexecuted=False, architecture=architecture,execution_label=label,
        first_safety_violation_s=first_unsafe,first_contact_s=min(contact_times) if contact_times else None,
        note='Recorded complete joint states; visualization never changes control.')
    save_json(output.with_suffix('.json'), metadata)
    print(output.resolve(), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--label',help='Execution mode shown in the video title')
    args = parser.parse_args()
    render(args.source, args.output, args.label)


if __name__=='__main__': main()
