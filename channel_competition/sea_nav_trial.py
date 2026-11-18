"""Local SEA-Nav feasibility trial; public weights are not redistributed.

The author ONNX retains its CBF and all three command channels. This adapter
uses the current Go2 body and causal localization instead of the author's
locomotion encoder. Native ray sensing differs from our object-track input,
so these runs are integration probes, not matched baseline scores.
"""
import argparse
from pathlib import Path
import time

import mujoco
import numpy as np

from common.experiment import save_json
from common.go2.base import Go2Base
from common.go2.completion import (ARRIVAL_MODE, GOAL_MARKER_RADIUS_M, goal_reached,
    obstacle_region_cleared, obstacle_tail_clearances)
from common.go2.localization import DT, Localization, SensorConfig, sensor_reading, wrap
from common.go2.world import DynamicCourse, MovingWorld
from channel_competition.evaluation import episode_metrics


DEFAULT_OUTPUT = Path('channel_competition/results/sea_nav_trial_01')
SOURCES = {
    'paper': 'https://arxiv.org/html/2603.09460v1',
    'deployment': 'https://github.com/11chens/quad_deploy',
    'nav_agent': 'https://github.com/11chens/quad_deploy/blob/master/quad_deploy/agents/sea/sea_nav_agent.py',
    'nav_config': 'https://github.com/11chens/quad_deploy/blob/master/quad_deploy/config/sea/sea_nav_agent_cfg.py',
    'loco_agent': 'https://github.com/11chens/quad_deploy/blob/master/quad_deploy/agents/sea/sea_loco_agent.py',
    'loco_config': 'https://github.com/11chens/quad_deploy/blob/master/quad_deploy/config/sea/sea_loco_agent_cfg.py',
    'history': 'https://github.com/11chens/ros_base/blob/master/ros_base/utils/math_utils.py',
    'ray_sensor': 'https://github.com/11chens/unitree_mujoco_ros/blob/master/mujoco_ros2/simulate/sdk/sea_nav/plugins/rays_pub_node.py',
    'weights': 'https://drive.google.com/drive/folders/1x_RYzCHrujCawauw_7cilkf5EsyE4KCq',
}
WEIGHT_FILES = {'nav': '1IoM9jqSO34i4zXGUFS1U3gMuIEgeZKPM',
                'loco': '1U2mwTgNjc-LnOnOb1wcygNzrzvRmu-b8'}


def cpu_session(model):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model, sess_options=options, providers=['CPUExecutionProvider'])


def prepare(folder):
    """Download two public artifacts only into the ignored experiment folder."""
    import requests
    resources = folder/'resources'
    resources.mkdir(parents=True, exist_ok=True)
    for name, identifier in WEIGHT_FILES.items():
        target = resources/(name+'.onnx')
        if not target.exists():
            response = requests.get('https://drive.usercontent.google.com/download',
                params=dict(id=identifier, export='download', confirm='t'), timeout=60)
            response.raise_for_status()
            if 'text/html' in response.headers.get('Content-Type', ''):
                raise RuntimeError('Google Drive returned a page instead of the requested model.')
            target.write_bytes(response.content)
    return resources


class SeaNavPolicy:
    """Author inference contract, with diagnostic taps that preserve action."""
    def __init__(self, checkpoint):
        import onnx
        self.checkpoint = str(Path(checkpoint).resolve())
        model = onnx.load(self.checkpoint)
        self.parameter_count = sum(int(np.prod(value.dims)) for value in model.graph.initializer
            if value.name.endswith(('.weight', '.bias')))
        taps = [('/nav_head/2/Gemm_output_0', 3), ('/Softplus_output_0', 1),
                ('/cbf_layer/Relu_output_0', 1)]
        for name, width in taps:
            model.graph.output.append(onnx.helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT, ['batch', width]))
        self.session = cpu_session(model.SerializeToString())
        self.input_name = self.session.get_inputs()[0].name
        self.history = None
        self.filtered = np.zeros(3, np.float32)
        self.latency_ms = []

    def step(self, gravity, velocity, angular_velocity, rays, goal_local):
        obs = np.concatenate([gravity, self.filtered, velocity, angular_velocity,
            np.log2(np.clip(rays, .1, 3.)), goal_local]).astype(np.float32)
        if self.history is None:
            self.history = np.tile(obs, (10, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = obs
        start = time.perf_counter()
        safe, nominal, alpha, correction = self.session.run(None,
            {self.input_name: self.history.reshape(1, 550)})
        self.latency_ms.append(1000*(time.perf_counter()-start))
        safe, nominal = safe[0], nominal[0]
        # Original nav EMA/limits, then original loco set_nav_command limits.
        self.filtered = np.clip(.5*self.filtered+.5*np.clip(safe, -3., 3.),
            [-.5, -1., -1.], [2., 1., 1.]).astype(np.float32)
        command = np.clip(self.filtered, [-.5, -.5, -1.], [1., .5, 1.]).astype(np.float32)
        return command, dict(safe=safe, nominal=nominal, alpha=float(alpha[0, 0]),
            cbf_multiplier=float(correction[0, 0]),
            cbf_delta=float(np.linalg.norm(safe-nominal)), filtered=self.filtered.copy())

    def budget(self):
        return dict(architecture='SEA-Nav', checkpoint=self.checkpoint,
            deployment_parameters=self.parameter_count, dynamic_scalars=553,
            navigation_rate_hz=50, ray_rate_hz=10, runtime='onnxruntime CPU',
            command_columns=['forward', 'lateral', 'yaw'],
            command_min=[-.5, -.5, -1.], command_max=[1., .5, 1.],
            cbf_retained=True, history_frames=10, observation_width=55,
            authority='Published navigation ONNX including CBF, then original EMA and three-axis limits; no added planner.')


class RaySensor:
    """Native 41-ray current geometry sensor; never reads actor schedules."""
    def __init__(self, base, object_names):
        self.angles = np.linspace(-2*np.pi/3, 2*np.pi/3, 41)
        self.local_directions = np.c_[np.cos(self.angles), np.sin(self.angles), np.zeros(41)]
        self.groups = np.array([0, 0, 0, 0, 0, 1], np.uint8)
        # Separate only the declared obstacles for ray queries, not collision.
        for name in object_names:
            base.model.geom_group[base.model.geom(name).id] = 5

    def sample(self, base):
        rot = base.data.xmat[base.base_id].reshape(3, 3)
        directions = self.local_directions@rot.T
        directions[:, 2] = 0.
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        origin = base.data.qpos[:3]+[0., 0., -.145]
        hit = np.array([-1], np.int32)
        distances = [mujoco.mj_ray(base.model, base.data, origin, direction,
            self.groups, 1, base.base_id, hit) for direction in directions]
        return np.clip(np.where(np.asarray(distances) < 0., 3., distances), .1, 3.)


def diagnose(folder):
    """Check published interfaces and unchanged shielded output on four inputs."""
    import onnx
    resources = prepare(folder)
    nav_path, loco_path = resources/'nav.onnx', resources/'loco.onnx'
    reference = cpu_session(str(nav_path))
    loco = cpu_session(str(loco_path))
    probes = []
    for name in ('clear', 'close_front', 'close_left', 'close_right'):
        rays = np.full(41, 3.)
        if name == 'close_front': rays[16:25] = .3
        elif name == 'close_left': rays[21:] = .4
        elif name == 'close_right': rays[:21] = .4
        policy = SeaNavPolicy(nav_path)
        command, values = policy.step([0., 0., -1.], np.zeros(3), np.zeros(3), rays, [3., 0.])
        original = reference.run(None, {reference.get_inputs()[0].name: policy.history.reshape(1, 550)})[0][0]
        probes.append(dict(name=name, command=command.tolist(),
            **{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in values.items()},
            tapped_output_max_error=float(np.max(abs(original-values['safe'])))))
    obs = np.zeros((5, 47), np.float32)
    obs[:, 5] = -1.
    loco_outputs = loco.run(None, {loco.get_inputs()[0].name: obs.reshape(1, 235)})
    model = onnx.load(str(nav_path))
    cbf_nodes = [n for n in model.graph.node if n.name.startswith('/cbf_layer/')]
    start = time.perf_counter()
    elapsed = []
    for _ in range(100):
        tick = time.perf_counter()
        reference.run(None, {reference.get_inputs()[0].name: policy.history.reshape(1, 550)})
        elapsed.append(1000*(time.perf_counter()-tick))
    result = dict(sources=SOURCES, retrieved_date='2026-11-17',
        resource_policy='Author README prohibits external distribution and commercial use; downloaded artifacts remain local in ignored results, not vendored or republished.',
        repository_license='No open-source license declared; setup.py license field is empty.',
        raw_dependencies=['ROS2', 'ros_base', 'unitree_sdk2_python', 'unitree_mujoco_ros', 'onnxruntime'],
        local_trial_dependencies=['onnx', 'onnxruntime CPU', 'existing MuJoCo and Go2 runtime'],
        native_interface=dict(nav_input=550, history_frames=10, frame_width=55,
            order=['gravity 3', 'previous filtered nav command 3', 'estimated body velocity 3',
                   'gyro 3', 'log2 clipped ranges 41', 'local goal 2'],
            nav_rate_hz=50, ray_rate_hz=10, ray_angles_deg=[-120, 120], ray_range_m=[.1, 3.],
            action=['forward', 'lateral', 'yaw'], loco_input=235, loco_actions=12,
            loco_velocity_estimate=3, body_command_min=[-.5, -.5, -1.], body_command_max=[1., .5, 1.]),
        nav_bytes=nav_path.stat().st_size, loco_bytes=loco_path.stat().st_size,
        nav_nodes=len(model.graph.node), cbf_nodes=len(cbf_nodes),
        cbf_present=bool(cbf_nodes), cbf_retained=True, lateral_retained=True,
        synthetic_probes=probes, synthetic_loco_outputs=[value.tolist() for value in loco_outputs],
        synthetic_loco_finite=bool(all(np.isfinite(v).all() for v in loco_outputs)),
        reference_cpu_inference_ms=dict(mean=float(np.mean(elapsed)), p95=float(np.quantile(elapsed, .95)),
            repeats=100, wall_seconds=time.perf_counter()-start),
        scope='Synthetic inputs only verify loading, input assembly and retained graph computations. They are not navigation evidence.',
        gradient_updates=0, original_ros_stack_executed=False)
    save_json(folder/'loading.json', result)
    return result


def trial_cases():
    common = dict(start=[0., 0., 0.], goal=[5., 0., 0.], limits=[-1.5, 6.4, -2.8, 2.8])
    wall = dict(name='wall', center=[2.6, .55], half_size=[.16, .8], yaw=0.)
    return [dict(common, name='sea_empty', objects=[]),
            dict(common, name='sea_static', objects=[wall]),
            dict(common, name='sea_static_mirror', objects=[dict(wall, center=[2.6, -.55])])]


def trajectory_summary(arrays, course):
    """Describe progress and shield activity without changing success rules."""
    distance = np.linalg.norm(arrays['pose'][:, :2]-course.goal[:2], axis=1)
    far = distance > .6
    tail_gaps = obstacle_tail_clearances(arrays['pose'], course.start, course.goal,
        arrays['object_centers'], np.array([obj['half_size'] for obj in course.objects]).reshape(-1, 2),
        np.array([obj['yaw'] for obj in course.objects]))
    passages = {}
    for j, obstacle in enumerate(course.objects):
        passed = tail_gaps[:, j] > 0.
        indices = np.flatnonzero(passed)
        passages[obstacle['name']] = dict(first_tail_clear_s=float(arrays['time'][indices[0]]+DT) if len(indices) else None,
            reentries=int((np.diff(passed.astype(int)) < 0).sum()))
    return dict(shield_intervention_samples=int(np.count_nonzero(arrays['cbf_delta'] > 1e-6)),
        shield_control_samples=len(distance),
        alpha_min=float(arrays['alpha'].min()), alpha_max=float(arrays['alpha'].max()),
        minimum_sensed_ray_m=float(arrays['rays'].min()),
        true_object_passages=passages,
        static_tail_clear_s={obj['name']: passages[obj['name']]['first_tail_clear_s'] for obj in course.obstacles},
        mean_speed_farther_than_60cm_mps=float(arrays['true_speed_mps'][far].mean()) if far.any() else None,
        mean_speed_final_second_mps=float(arrays['true_speed_mps'][-50:].mean()),
        goal_scope='Goal distances and last-second speed are diagnostics only; obstacle passage defines success.')


def run_case(folder, spec, seed=97801, deadline=25., nav_checkpoint=None, align_start=False):
    """Record one shared-body trial; an external ONNX path is reused in place."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    policy = SeaNavPolicy(nav_checkpoint if nav_checkpoint is not None else folder/'resources/nav.onnx')
    course = DynamicCourse(spec)
    base = Go2Base(obstacles=course.obstacles+course.actors)
    base.set_friction(.8)
    base.prepare(seed, course.start, align_after_warmup=align_start)
    initialization = float(base.data.time)
    world = MovingWorld(base, course)
    initial_centers = course.object_centers(0.)
    half_sizes = np.array([obj['half_size'] for obj in course.objects]).reshape(-1, 2)
    yaws = np.array([obj['yaw'] for obj in course.objects])
    object_names = [obj['name'] for obj in course.objects]
    rays_sensor = RaySensor(base, object_names)
    localization = Localization(SensorConfig(), seed)
    ready, rays, goal_local = False, np.full(41, 3.), np.zeros(2)
    log = []
    video_qpos, video_time, video_mocap = [], [], []
    for step in range(round(deadline/DT)):
        sensor_pose, gyro = sensor_reading(base)
        observed = localization.update(sensor_pose, gyro, step)
        if observed is None:
            base.step([0., 0., 0.], step_observer=world)
            continue
        tick = time.perf_counter()
        pose = observed['pose']
        c, s = np.cos(pose[2]), np.sin(pose[2])
        world_to_body = np.array([[c, s], [-s, c]])
        if not ready or step % 5 == 0:
            rays = rays_sensor.sample(base)
            goal_local = world_to_body@(course.goal[:2]-pose[:2])
            ready = True
        rot = base.data.xmat[base.base_id].reshape(3, 3)
        gravity = rot.T@np.array([0., 0., -1.])
        velocity = np.r_[world_to_body@localization.velocity_world, 0.]
        angular_velocity = base.data.sensor('imu_gyro').data.copy()
        angular_velocity[2] = observed['twist'][1]
        command, internal = policy.step(gravity, velocity, angular_velocity, rays, goal_local)
        latency = 1000*(time.perf_counter()-tick)
        observed_distance = float(np.linalg.norm(pose[:2]-course.goal[:2]))
        mode = (5 if command[0] < -.03 else 2 if command[2] > .12 else
            3 if command[2] < -.12 else 1 if command[0] > .08 else 0)
        base.step(command, step_observer=world)
        truth = base.measure()
        actual = np.array([truth['x_m'], truth['y_m'], truth['yaw_rad']])
        reached = bool(goal_reached(actual[:2], course.goal[:2]))
        object_centers = course.object_centers((step+1)*DT)
        passed = bool(obstacle_region_cleared(actual, course.start, course.goal,
            object_centers, half_sizes, yaws, initial_centers))
        fallen = truth['height_m'] < .22 or truth['tilt_rad'] > .7
        log.append(dict(time=step*DT, pose=actual, command=command, desired=command.copy(),
            true_twist=[truth['vx_mps'], truth['yaw_rate_rps']], measured=observed['twist'],
            true_lateral_speed_mps=truth['vy_mps'], measured_lateral_speed_mps=velocity[1],
            clearance=course.clearance(actual, course.centers((step+1)*DT)),
            tilt=truth['tilt_rad'], height=truth['height_m'], true_speed_mps=truth['speed_mps'],
            true_arrival=reached, obstacle_region_cleared=passed,
            heading_error=float(wrap(pose[2]-sensor_pose[2])),
            heading=pose[2], mode=mode, visible=np.zeros(len(course.landmarks), dtype=bool),
            speed_error=velocity[0]-truth['vx_mps'], latency_ms=latency,
            observed_pose=pose, object_centers=object_centers,
            actor_centers=object_centers[:len(course.actors)],
            completion_distance_m=observed_distance,
            completion_speed_mps=float(np.linalg.norm(localization.velocity_world)),
            completion_blocked=int(not goal_reached(pose[:2], course.goal[:2])) << 1,
            goal_distance_m=observed_distance,
            rays=rays.copy(), goal_local=goal_local.copy(), **internal))
        if step % 2 == 0 or passed or fallen:
            video_qpos.append(base.data.qpos.copy()); video_time.append((step+1)*DT)
            video_mocap.append(base.data.mocap_pos.copy())
        if passed or fallen:
            break
    arrays = {key: np.asarray([row[key] for row in log]) for key in log[0]}
    source = folder/(spec['name']+'.npz')
    np.savez_compressed(source, **arrays, video_qpos=video_qpos, video_time=video_time, video_mocap=video_mocap,
        object_names=np.asarray(object_names), command_columns=np.asarray(['forward', 'lateral', 'yaw']))
    elapsed = (step+1)*DT
    arrived = np.flatnonzero(arrays['true_arrival'])
    row = dict(method='SEA-Nav shared-body adaptation', navigator='sea_nav', controller_kind='sea_nav',
        task=spec['name'], spec=spec, family=spec.get('family', 'development'), pattern=spec.get('pattern', 'development'),
        platform='Go2', seed=seed, source=str(source), body_budget=base.audit(), deadline_s=deadline,
        object_names=object_names, initial_pose_prior=course.start.tolist(),
        align_start_after_warmup=align_start,
        command_columns=['forward', 'lateral', 'yaw'], true_twist_columns=['forward', 'yaw'],
        controller_budget=policy.budget(),
        controller=dict(commands_equal_controller=bool(np.array_equal(arrays['desired'], arrays['command'])),
            updates=len(log), completion_observer='True obstacle-region passage only ends the environment; no command override.'),
        landmark_observations_used=False,
        visibility_scope='visible contains unused landmark channels set false; SEA-Nav observes current LiDAR rays instead.',
        mode_scope='Forward/yaw display labels only; lateral commands are recorded separately and are never zeroed.',
        arrival_criterion=dict(mode=ARRIVAL_MODE, parameters=dict(position_limit_m=GOAL_MARKER_RADIUS_M), diagnostic_only=True),
        first_true_arrival_s=float(arrays['time'][arrived[0]]+DT) if len(arrived) else None,
        physically_arrived=bool(len(arrived)),
        **episode_metrics(arrays, course, world, False, elapsed, deadline),
        minimum_goal_distance_m=float(np.linalg.norm(arrays['pose'][:, :2]-course.goal[:2], axis=1).min()),
        shield_intervention_fraction=float(np.mean(arrays['cbf_delta'] > 1e-6)),
        shield_delta_mean=float(arrays['cbf_delta'].mean()), shield_delta_max=float(arrays['cbf_delta'].max()),
        mean_absolute_lateral_command_mps=float(np.mean(abs(arrays['command'][:, 1]))),
        maximum_absolute_lateral_command_mps=float(np.max(abs(arrays['command'][:, 1]))),
        **trajectory_summary(arrays, course),
        nav_inference_ms=dict(mean=float(np.mean(policy.latency_ms)), p95=float(np.quantile(policy.latency_ms, .95))),
        contact_events=world.contact_events, gradient_updates=0,
        video_frames=len(video_qpos),
        recording_interval_s=[float(video_time[0]), float(video_time[-1])] if video_time else None,
        decision_switches=int(np.count_nonzero(np.diff(arrays['mode']))), executed_task_seconds=elapsed,
        initialization_seconds=initialization, simulated_seconds=float(base.data.time),
        wall_seconds=time.perf_counter()-start, goal_radius_m=GOAL_MARKER_RADIUS_M,
        adaptation=['rl_sar Go2 body replaces author locomotion policy',
            'causal delayed localization velocity replaces author locomotion encoder estimate',
            'causal localized pose replaces author simulator perfect pose'],
        retained=['published navigation weights and inline CBF', 'three velocity channels',
            '10 frame history and 50 Hz inference', '41 current rays at 10 Hz',
            'original EMA and command clipping'],
        comparison_scope='Native ray observation, action space and update rate differ from the two-channel neural comparison; no matched performance claim.')
    row['obstacle_task'] = bool(course.objects)
    if not course.objects:
        row.update(completed=None, safe_completed=None, obstacle_passage_s=None,
            task_scope='Empty scene checks interfaces only; excluded from obstacle success counts.')
    save_json(source.with_suffix('.json'), row)
    print(spec['name'], 'safe_completed', row['safe_completed'], 'collision', row['collision'],
        'passage_s', row['obstacle_passage_s'], 'shield_fraction', row['shield_intervention_fraction'], flush=True)
    return row


def trajectory_figure(folder, rows):
    """Show all recorded trajectories; goal tails do not affect passage success."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    figure, axes = plt.subplots(1, len(rows), figsize=(13, 4), squeeze=False)
    for axis, row in zip(axes[0], rows):
        arrays = np.load(row['source'])
        axis.plot(arrays['pose'][:, 0], arrays['pose'][:, 1], color='#126e9b')
        axis.scatter(*arrays['pose'][0, :2], marker='o', color='#126e9b')
        axis.scatter(*arrays['pose'][-1, :2], marker='x', color='#126e9b')
        for obstacle in row['spec']['objects']:
            center, half = np.array(obstacle['center']), np.array(obstacle['half_size'])
            axis.add_patch(Rectangle(center-half, *(2*half), facecolor='#a77858'))
        axis.add_patch(Circle(row['spec']['goal'][:2], GOAL_MARKER_RADIUS_M, color='#2a9657'))
        outcome = ('interface check; no obstacle task' if not row['obstacle_task'] else
            f"safe obstacle passage at {row['obstacle_passage_s']:.2f} s" if row['safe_completed'] else 'obstacle task not completed safely')
        axis.set(title=row['task']+'\n'+outcome, xlabel='x (m)', ylabel='y (m)',
            xlim=(-.4, 5.5), ylim=(-1.3, 1.5), aspect='equal')
        axis.grid(alpha=.2)
    figure.suptitle('SEA-Nav: shared legged body, native rays, lateral action and CBF retained')
    figure.tight_layout()
    figure.savefig(folder/'trajectories.png', dpi=180)
    plt.close(figure)


def write_summary(folder, loading, rows, relabeled=False):
    tasks = [row for row in rows if row['obstacle_task']]
    evidence = dict(loading=loading, episodes=rows, gradient_updates=0,
        success_criterion='Safely clear the nonempty obstacle region; no goal arrival or stopping requirement.',
        obstacle_tasks=len(tasks), safe_obstacle_passages=sum(bool(row['safe_completed']) for row in tasks),
        interface_only_episodes=len(rows)-len(tasks),
        simulated_seconds=sum(r['simulated_seconds'] for r in rows),
        worker_wall_seconds=sum(r['wall_seconds'] for r in rows),
        relabel=dict(existing_recordings_only=relabeled, additional_simulation_seconds=0., additional_training_updates=0),
        limitations=['Not an original full-stack reproduction or a matched baseline comparison.',
            'No retraining for the shared body or causal velocity estimate.',
            'Publisher code and weights are not redistributed. No hardware or ROS deployment was run.'])
    save_json(folder/'summary.json', evidence)
    save_json(Path('channel_competition/evidence/sea_nav_trial_01.json'), evidence)
    trajectory_figure(folder, rows)


def relabel(folder):
    """Re-evaluate saved physics using obstacle passage, without rerunning it."""
    import json
    from types import SimpleNamespace
    evidence = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    rows = evidence['episodes']
    for row in rows:
        course = DynamicCourse(row['spec'])
        contact = SimpleNamespace(collided=row['collision'],
            contact_steps=round(row['collision_contact_seconds']/.001),
            contact_events=row['contact_events'])
        with np.load(row['source']) as arrays:
            row['goal_marker_diagnostic'] = dict(reached=bool(arrays['true_arrival'].any()),
                radius_m=GOAL_MARKER_RADIUS_M, contributes_to_obstacle_success=False)
            row.update(episode_metrics(arrays, course, contact, False,
                row['elapsed_s'], row.get('deadline_s', row['elapsed_s'])))
            row.update(trajectory_summary(arrays, course))
        row['obstacle_task'] = bool(course.objects)
        if not course.objects:
            row.update(completed=None, safe_completed=None, obstacle_passage_s=None,
                task_scope='Empty scene checks interfaces only; excluded from obstacle success counts.')
        save_json(Path(row['source']).with_suffix('.json'), row)
    write_summary(folder, evidence['loading'], rows, relabeled=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'run', 'relabel'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--deadline', type=float, default=25.)
    args = parser.parse_args()
    if args.phase == 'prepare':
        result = diagnose(args.output)
        print('Loaded both ONNX models; inline CBF nodes:', result['cbf_nodes'])
        return
    if args.phase == 'relabel':
        for row in relabel(args.output):
            print(row['task'], 'safe_completed', row['safe_completed'], 'passage_s', row['obstacle_passage_s'])
        return
    loading = diagnose(args.output) if not (args.output/'loading.json').exists() else None
    if loading is None:
        import json
        loading = json.loads((args.output/'loading.json').read_text(encoding='utf-8'))
    rows = [run_case(args.output, spec, deadline=args.deadline) for spec in trial_cases()]
    write_summary(args.output, loading, rows)


if __name__ == '__main__':
    main()
