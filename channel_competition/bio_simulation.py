"""Shared physical execution; selected controllers receive only causal estimates."""
from dataclasses import asdict
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np

from common.experiment import save_json
from common.go2.base import Go2Base
from common.go2.localization import DT, Localization, SensorConfig, sensor_reading, wrap
from common.go2.landmark_sensing import LandmarkBearings
from common.go2.dynamic_sensing import ObstacleDetections, ObstacleTracks
from common.go2.heading import HeadingEstimator, HeadingParameters
from common.go2.motion_heading import MotionHeading, CourseParameters
from common.go2.completion import ARRIVAL_MODE, PointArrival, PointArrivalParameters
from common.go2.geometry import FOOTPRINT
from common.go2.world import DynamicCourse, MovingWorld
from channel_competition.bio_navigation import BioNavigator
from channel_competition.evaluation import episode_metrics


def protocol():
    return dict(platform='Go2', locomotion='legged', arrival_mode=ARRIVAL_MODE, deadline_s=60.,
        estimator=asdict(HeadingParameters(initial_heading_std=.08, mapping_walk=2e-4)),
        motion_heading=asdict(CourseParameters()), track_jerk_std=.35, track_maximum_age_s=1.2,
        completion=asdict(PointArrivalParameters()),
        static_obstacle_detections=True, expire_unobserved_tracks=True,
        inputs='Delayed XY, gyro and identified landmark/obstacle detections; no actor schedules or evaluation truth.',
        authority='Only the selected neural network generates navigation commands. Perception estimates state; evaluation ends episodes.')


def navigate(job):
    folder, spec, seed, plan, intervention, video = job
    folder = Path(folder)
    started = time.perf_counter()
    controller_kind=plan.get('controller','neural')
    label = ('bio_direct' if intervention is None else 'bio_'+intervention) if controller_kind=='neural' else controller_kind
    course = DynamicCourse(spec)
    base = Go2Base(obstacles=course.obstacles+course.actors)
    base.set_friction(.8); base.prepare(seed, course.start)
    initialization_seconds = float(base.data.time)
    world = MovingWorld(base, course)
    localization, cues = Localization(SensorConfig(), seed), LandmarkBearings(seed)
    detector = ObstacleDetections(seed)
    tracks = ObstacleTracks(jerk_std=plan['track_jerk_std'], maximum_age_s=plan['track_maximum_age_s'])
    estimator = HeadingEstimator(HeadingParameters(**plan['estimator']), initial_heading=course.start[2])
    motion = MotionHeading(CourseParameters(**plan['motion_heading']))
    completion = PointArrival(PointArrivalParameters(**plan['completion']))
    # No environment object or actor motion schedule crosses this boundary.
    nav_map = SimpleNamespace(goal=course.goal.copy(), limits=list(course.limits))
    if controller_kind=='neural':
        navigator = BioNavigator(nav_map, plan['bio_checkpoint'], intervention,
                                 plan.get('sampling_mode','deployment'),seed)
    else:
        from channel_competition.classical_navigation import ClassicalNavigator
        navigator=ClassicalNavigator(nav_map,controller_kind,seed,plan.get('baseline_parameters'),
                                     plan.get('response_calibration'))
    rng = np.random.default_rng(seed+390031)
    keys = ('time', 'pose', 'true_twist', 'heading', 'measured', 'command', 'desired', 'clearance',
        'tilt', 'height', 'latency_ms', 'heading_error', 'speed_error', 'heading_variance',
        'visible', 'mode', 'actor_centers', 'track_centers', 'track_age', 'observed_pose',
        'completion_blocked', 'completion_distance_m', 'completion_speed_mps', 'goal_distance_m',
        'course_used', 'course_updates', 'true_speed_mps', 'true_arrival', 'object_centers')
    log = {key: [] for key in keys}
    sensor_log, obstacle_log, history = [], [], {}
    video_qpos, video_time, video_mocap = [], [], []
    command = np.zeros(2)
    reported = False
    object_names = [o['name'] for o in course.objects]
    object_indices = {name: j for j, name in enumerate(object_names)}
    for step in range(round(plan['deadline_s']/DT)):
        t = step*DT
        pose, true_gyro = sensor_reading(base)
        centers = course.centers(t)
        localized = localization.update(pose, true_gyro, step)
        packets = cues.sample(pose, step, course.landmarks, course.visible(pose[:2], centers))
        detections = detector.sample(pose, centers, course.actors, course.obstacles, step)
        gyro_noise = .006+rng.normal(0., .008)
        gyro = true_gyro+gyro_noise
        tick = time.perf_counter()
        estimator.update(gyro, packets, step,
            position=localized['pose'][:2] if localized is not None else None,
            velocity=localization.velocity_world)
        motion.update(estimator, gyro, localized['pose'][:2] if localized is not None else None, command, step)
        observed = np.r_[localized['pose'][:2] if localized is not None else [0., 0.], estimator.heading]
        history[step] = (observed.copy(), float(estimator.covariance[0, 0]))
        history.pop(step-100, None)
        tracks.update(detections, history)
        tracks.expire(step)
        for frame in detections:
            for detection in frame['detections']:
                obstacle_log.append([step, frame['step'], object_indices[detection['identity']],
                    *detection['relative'], detection['radius']])
        frame = packets[-1] if packets else None
        bearings = {o['identity']: o['bearing'] for o in frame['observations']} if frame else {}
        sensor_log.append([step, gyro, frame['step'] if frame else -1,
            bearings.get('tag17', np.nan), bearings.get('tag42', np.nan),
            *(localized['pose'][:2] if localized is not None else [np.nan, np.nan]), *localization.velocity_world])
        if localized is None:
            base.step([0., 0., 0.], step_observer=world)
            continue
        yaw_rate = gyro-estimator.x[1]
        forward = np.array([np.cos(estimator.heading), np.sin(estimator.heading)])
        measured = np.array([localization.velocity_world@forward, yaw_rate])
        desired = navigator.command(observed, measured, estimator.covariance[0, 0], tracks, step)
        reported |= completion.update(observed, localization.velocity_world, course.goal)
        command = desired.copy()
        latency = (time.perf_counter()-tick)*1000
        heading_error = float(wrap(estimator.heading-pose[2]))
        true_v = float((base.data.xmat[base.base_id].reshape(3, 3).T@base.data.qvel[:3])[0])
        base.step([command[0], 0., command[1]], step_observer=world)
        truth = base.measure()
        actual = np.array([truth['x_m'], truth['y_m'], truth['yaw_rad']])
        reached = completion.reached(actual, course.goal)
        fallen = truth['height_m'] < .22 or truth['tilt_rad'] > .7
        if video and (step%2 == 0 or reached or fallen):
            video_qpos.append(base.data.qpos.copy()); video_time.append((step+1)*DT)
            video_mocap.append(base.data.mocap_pos.copy())
        values = dict(time=t, pose=actual, true_twist=[truth['vx_mps'], truth['yaw_rate_rps']],
            heading=estimator.heading, measured=measured, command=command, desired=desired,
            clearance=course.clearance(actual, course.centers((step+1)*DT)),
            tilt=truth['tilt_rad'], height=truth['height_m'], latency_ms=latency,
            heading_error=heading_error, speed_error=measured[0]-true_v,
            heading_variance=estimator.covariance[0, 0], **completion.last,
            visible=[identity in course.visible(pose[:2], centers) for identity in ('tag17', 'tag42')],
            mode=navigator.mode, actor_centers=course.centers((step+1)*DT),
            object_centers=course.object_centers((step+1)*DT),
            track_centers=[tracks.tracks[o['name']]['x'][:2].copy() if o['name'] in tracks.tracks else [np.nan, np.nan]
                           for o in course.objects],
            track_age=[(step-tracks.tracks[o['name']]['step'])*DT if o['name'] in tracks.tracks else np.nan
                       for o in course.objects],
            observed_pose=observed.copy(), goal_distance_m=float(np.linalg.norm(observed[:2]-course.goal[:2])),
            course_used=motion.last['course_used'], course_updates=motion.accepted,
            true_speed_mps=truth['speed_mps'], true_arrival=reached)
        for key in keys:
            log[key].append(values[key])
        if fallen or reached:
            break
    a = {key: np.asarray(value) for key, value in log.items()}
    source = folder/f'{label}_{spec["name"]}_s{seed}.npz'
    np.savez_compressed(source, **a, object_names=np.asarray(object_names),
        sensor_replay=np.asarray(sensor_log), obstacle_replay=np.asarray(obstacle_log).reshape(-1, 6),
        video_qpos=np.asarray(video_qpos), video_time=np.asarray(video_time), video_mocap=np.asarray(video_mocap),
        **estimator.snapshot())
    elapsed = (step+1)*DT
    arrived = np.flatnonzero(a['true_arrival'])
    first_arrival = float(a['time'][arrived[0]]+DT) if len(arrived) else None
    observed_arrivals = np.flatnonzero(a['completion_blocked']==0)
    first_observed = float(a['time'][observed_arrivals[0]]) if len(observed_arrivals) else None
    trace_path = source.with_name(source.stem+('_neural.json' if controller_kind=='neural' else '_controller.json'))
    save_json(trace_path, navigator.trace)
    control_record=dict(trace=str(trace_path),updates=len(navigator.trace),
        commands_equal_controller=bool(np.array_equal(a['desired'],a['command'])),
        completion_observer='True marker entry ends the environment; observed entry is diagnostic. Neither feeds motor commands.')
    controller_budget=navigator.budget()
    row = dict(method=label, navigator=label, controller_kind=controller_kind, task=spec['name'], spec=spec, seed=seed,
        family=spec.get('family', 'legacy'), pattern=spec.get('pattern', 'legacy'),
        object_names=object_names, initial_pose_prior=course.start.tolist(),
        platform='Go2', body_budget=base.audit(), source=str(source), **episode_metrics(a, course, world, reported, elapsed, plan['deadline_s']),
        physically_arrived=bool(len(arrived)), first_true_arrival_s=first_arrival,
        first_observed_arrival_s=first_observed,
        confirmation_delay_s=first_observed-first_arrival if reported and first_arrival is not None else None,
        arrival_criterion=dict(mode=ARRIVAL_MODE, parameters=completion.parameters()),
        decision_switches=navigator.switches, simulated_seconds=float(base.data.time),
        wall_seconds=time.perf_counter()-started, executed_task_seconds=elapsed,
        initialization_seconds=initialization_seconds,
        recording_interval_s=[float(video_time[0]), float(video_time[-1])] if video_time else None,
        estimator_budget=estimator.budget(), controller_budget=controller_budget,controller=control_record,
        track_budget=tracks.budget(), motion_budget=motion.budget(),
        video_frames=len(video_qpos), gradient_updates=0, contact_events=world.contact_events,
        contact_pair_seconds=[dict(pair=[base.model.geom(g).name for g in pair],
            seconds=count*base.model.opt.timestep) for pair, count in world.pair_steps.items()],
        gyro_interface=dict(tilt_compensated=False, absolute_imu_yaw_supplied=False, hardware_validated=False))
    if controller_kind=='neural':
        row['neural_budget']=controller_budget
        row['neural']=dict(control_record,intervention=intervention,public_planner_calls=0,
                           motor_commands_equal_network=control_record['commands_equal_controller'])
    direction = course.goal[:2]-course.start[:2]
    direction /= np.linalg.norm(direction)
    relative_heading = a['pose'][:, 2]-np.arctan2(direction[1], direction[0])
    rear = a['pose'][:, :2]@direction-FOOTPRINT[0]*abs(np.cos(relative_heading))-FOOTPRINT[1]*abs(np.sin(relative_heading))
    row['true_object_passages'] = {}
    for j, obj in enumerate(course.objects):
        passed = rear > a['object_centers'][:, j]@direction+np.asarray(obj['half_size'])@abs(direction)
        first = np.flatnonzero(passed)
        row['true_object_passages'][obj['name']] = dict(
            first_tail_clear_s=float(a['time'][first[0]]+DT) if len(first) else None,
            reentries=int((np.diff(passed.astype(int)) < 0).sum()))
    save_json(source.with_suffix('.json'), row)
    print(label, spec['name'], seed, 'physical_event_free_completed', row['physical_event_free_completed'],
          'margin_warning', row['clearance_margin_warning'], 'collision', row['collision'], 'time', elapsed, flush=True)
    return row
