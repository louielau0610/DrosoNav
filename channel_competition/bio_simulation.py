"""Shared physical execution; selected controllers receive only causal estimates."""

from collections import deque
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
from common.go2.detection_association import DetectionAssociation
from common.go2.heading import HeadingEstimator, HeadingParameters
from common.go2.geometry import footprint_boundary_clearance
from common.go2.motion_heading import MotionHeading, CourseParameters
from common.go2.completion import (
    ARRIVAL_MODE,
    OBSTACLE_SUCCESS_MODE,
    PointArrival,
    PointArrivalParameters,
    obstacle_region_cleared,
    obstacle_tail_clearances,
)
from common.go2.world import DynamicCourse, MovingWorld
from channel_competition.bio_navigation import BioNavigator
from channel_competition.evaluation import episode_metrics


def protocol(heading_cue="landmarks"):
    plan = dict(
        platform="Go2",
        locomotion="legged",
        arrival_mode=ARRIVAL_MODE,
        deadline_s=60.0,
        success_mode=OBSTACLE_SUCCESS_MODE,
        estimator=asdict(HeadingParameters(initial_heading_std=0.08, mapping_walk=2e-4)),
        motion_heading=asdict(CourseParameters()),
        track_jerk_std=0.35,
        track_maximum_age_s=1.2,
        completion=asdict(PointArrivalParameters()),
        static_obstacle_detections=True,
        expire_unobserved_tracks=True,
        inputs="Delayed XY, gyro and identified landmark/obstacle detections; no actor schedules or evaluation truth.",
        authority="Only the selected neural network generates navigation commands. Perception estimates state; evaluation ends episodes.",
    )
    if heading_cue == "object_axis":
        plan.update(heading_cue="object_axis", use_course_heading=False)
        plan["estimator"].update(geometry=False, mapping_walk=0.0, maximum_contexts=1)
    return plan


def build_navigator(nav_map, plan, seed):
    controller = plan.get("controller", "bio_direct")
    if controller == "bio_direct":
        return (
            BioNavigator(nav_map, plan["bio_checkpoint"], intent_seed=plan["intent_seed"]),
            "bio_direct",
            "neural",
        )
    if controller == "bio_v38":
        from channel_competition.circuit_v38 import CircuitV38Config, V38Navigator

        cfg = plan.get("v38_config")
        if isinstance(cfg, dict):
            cfg = CircuitV38Config(**cfg)
        label = plan.get("controller_label", "bio_v38")
        return (
            V38Navigator(nav_map, plan["bio_checkpoint"], intent_seed=plan["intent_seed"], config=cfg),
            label,
            "neural",
        )
    if controller in ("flynav_core", "gru"):
        from channel_competition.flynav_core import FlyNavCoreNavigator

        if controller == "flynav_core":
            navigator = FlyNavCoreNavigator(
                nav_map, plan["controller_checkpoint"], plan.get("intent_seed"), plan.get("core_config"),
                runtime=plan.get("controller_runtime"), backend=plan.get("controller_backend", "onnxruntime"),
            )
        else:
            from channel_competition.gru_navigation import GRUNavigator

            navigator = GRUNavigator(nav_map, plan["controller_checkpoint"], plan.get("controller_runtime"),
                                     plan.get("controller_backend", "onnxruntime"))
        return navigator, plan.get("controller_label", controller), "neural"
    if controller in ("orca", "c3bf_qp", "orca_3dlp", "c3bf_qp_cal"):
        from channel_competition.modern_baselines import ModernNavigator

        return ModernNavigator(nav_map, controller, plan.get("planner_tuning")), plan.get("controller_label", controller), "classical"
    if controller in ("astar_dynamic_mppi", "astar_dwa", "apf"):
        import json as _json
        from channel_competition.classical_navigation import ClassicalNavigator

        params = dict(plan.get("classical_parameters", {}))
        if controller == "astar_dynamic_mppi":
            method = "mppi"
            default_p = Path(__file__).with_name("models") / "dynamic_mppi_parameters.json"
            params = _json.loads(default_p.read_text(encoding="utf-8")) | params
        elif controller == "astar_dwa":
            method = "dwa"
            params.setdefault("route_guidance", True)
        else:
            method = "apf"
        return (
            ClassicalNavigator(nav_map, method=method, seed=seed, parameters=params),
            plan.get("controller_label", controller),
            "classical",
        )
    raise ValueError(f"Unknown controller: {controller}")


def navigate(job):
    folder, spec, seed, plan, video = job
    folder = Path(folder)
    started = time.perf_counter()
    course = DynamicCourse(spec)
    base = Go2Base(obstacles=course.obstacles + course.actors)
    base.set_friction(0.8)
    initial_state = base.prepare(
        seed, course.start, align_after_warmup=plan.get("align_start_after_warmup", False)
    )
    initialization_seconds = float(base.data.time)
    world = MovingWorld(base, course, plan["deadline_s"] if plan.get("paper_schedule") else None)
    localization, cues = Localization(SensorConfig(), seed), LandmarkBearings(seed)
    detector = ObstacleDetections(seed)
    tracks = ObstacleTracks(jerk_std=plan["track_jerk_std"], maximum_age_s=plan["track_maximum_age_s"])
    estimator = HeadingEstimator(HeadingParameters(**plan["estimator"]), initial_heading=course.start[2])
    motion = MotionHeading(CourseParameters(**plan["motion_heading"]))
    completion = PointArrival(PointArrivalParameters(**plan["completion"]))
    # No environment object or actor motion schedule crosses this boundary.
    nav_map = SimpleNamespace(goal=course.goal.copy(), limits=list(course.limits))
    navigator, label, controller_kind = build_navigator(nav_map, plan, seed)
    if isinstance(navigator, BioNavigator):
        navigator.trace_activity = plan.get("trace_activity")
    association = DetectionAssociation(plan.get("remember_box_axes", True))
    names_for_recording = {}
    rng = np.random.default_rng(seed + 390031)
    keys = (
        "time",
        "pose",
        "true_twist",
        "heading",
        "measured",
        "command",
        "desired",
        "clearance",
        "tilt",
        "height",
        "latency_ms",
        "heading_error",
        "speed_error",
        "heading_variance",
        "visible",
        "mode",
        "actor_centers",
        "track_centers",
        "track_age",
        "observed_pose",
        "completion_blocked",
        "completion_distance_m",
        "completion_speed_mps",
        "goal_distance_m",
        "course_used",
        "course_updates",
        "true_speed_mps",
        "true_arrival",
        "object_centers",
    )
    log = {key: [] for key in keys}
    sensor_log, obstacle_log, orientation_log, history = [], [], [], {}
    video_qpos, video_time, video_mocap = [], [], []
    command = np.zeros(2)
    command_delay_steps = int(plan.get("command_delay_steps", 0))
    command_queue = deque() if command_delay_steps > 0 else None
    reported = False
    object_names = [o["name"] for o in course.objects]
    object_indices = {name: j for j, name in enumerate(object_names)}
    half_sizes = np.asarray([o["half_size"] for o in course.objects]).reshape(-1, 2)
    object_yaws = np.asarray([o["yaw"] for o in course.objects])
    initial_centers = course.object_centers(0.0)
    success_mode = plan.get("success_mode", OBSTACLE_SUCCESS_MODE)
    awaiting_initial_xy = plan.get("align_first_detection_to_localization", False)
    for step in range(round(plan["deadline_s"] / DT)):
        t = step * DT
        pose, true_gyro = sensor_reading(base)
        centers = course.centers(t)
        localized = localization.update(pose, true_gyro, step)
        if awaiting_initial_xy and localized is not None:
            # The box acquired at reset arrives after the position packet for that stamp.
            # Keep the heading estimate from acquisition and use the measured position.
            stamp, measured_pose = localization.last
            if stamp in history:
                history[stamp][0][:2] = measured_pose[:2]
            awaiting_initial_xy = False
        packets = cues.sample(pose, step, course.landmarks, course.visible(pose[:2], centers))
        detections = detector.sample(pose, centers, course.actors, course.obstacles, step)
        gyro_noise = 0.006 + rng.normal(0.0, 0.008)
        gyro = true_gyro + gyro_noise
        tick = time.perf_counter()
        identified = association.update(detections, tracks, history)
        # A box's orientation is already part of the delayed detection packet.
        # Its changing egocentric axis constrains relative rotation without
        # knowing that object's world orientation. Initial references inherit
        # the uncertain heading prior; no absolute heading is injected.
        heading_packets = packets
        if plan.get("heading_cue", "landmarks") == "object_axis":
            heading_packets = [
                dict(
                    step=frame["step"],
                    observations=[
                        dict(identity=d.get("axis_identity", d["identity"]), bearing=d["relative_yaw"])
                        for d in frame["detections"]
                    ],
                )
                for frame in identified
            ]
        estimator.update(
            gyro,
            heading_packets,
            step,
            position=localized["pose"][:2] if localized is not None else None,
            velocity=localization.velocity_world,
        )
        if plan.get("use_course_heading", True):
            motion.update(
                estimator, gyro, localized["pose"][:2] if localized is not None else None, command, step
            )
        else:
            motion.last = dict(course_used=False)
        observed = np.r_[
            localized["pose"][:2] if localized is not None else [0.0, 0.0], estimator.heading
        ]
        history[step] = (observed.copy(), float(estimator.covariance[0, 0]))
        history.pop(step - 100, None)
        tracks.expire(step)
        for frame in detections:
            for detection in frame["detections"]:
                obstacle_log.append(
                    [
                        step,
                        frame["step"],
                        object_indices[detection["identity"]],
                        *detection["relative"],
                        detection["radius"],
                    ]
                )
                orientation_log.append(
                    [
                        step,
                        frame["step"],
                        object_indices[detection["identity"]],
                        detection["relative_yaw"],
                    ]
                )
        frame = packets[-1] if packets else None
        bearings = {o["identity"]: o["bearing"] for o in frame["observations"]} if frame else {}
        sensor_log.append(
            [
                step,
                gyro,
                frame["step"] if frame else -1,
                bearings.get("tag17", np.nan),
                bearings.get("tag42", np.nan),
                *(localized["pose"][:2] if localized is not None else [np.nan, np.nan]),
                *localization.velocity_world,
            ]
        )
        if localized is None:
            base.step([0.0, 0.0, 0.0], step_observer=world)
            continue
        yaw_rate = gyro - estimator.x[1]
        forward = np.array([np.cos(estimator.heading), np.sin(estimator.heading)])
        measured = np.array([localization.velocity_world @ forward, yaw_rate])
        desired = navigator.command(observed, measured, estimator.covariance[0, 0], tracks, step)
        reported |= completion.update(observed, localization.velocity_world, course.goal)
        if command_queue is not None:
            command_queue.append(desired.copy())
            command = command_queue.popleft() if len(command_queue) > command_delay_steps else np.zeros(2)
        else:
            command = desired.copy()
        latency = (time.perf_counter() - tick) * 1000
        heading_error = float(wrap(estimator.heading - pose[2]))
        true_v = float((base.data.xmat[base.base_id].reshape(3, 3).T @ base.data.qvel[:3])[0])
        base.step([command[0], 0.0, command[1]], step_observer=world)
        truth = base.measure()
        actual = np.array([truth["x_m"], truth["y_m"], truth["yaw_rad"]])
        reached = completion.reached(actual, course.goal)
        passed_region = bool(
            obstacle_region_cleared(
                actual,
                course.start,
                course.goal,
                course.object_centers((step + 1) * DT),
                half_sizes,
                object_yaws,
                initial_centers,
            )
        )
        task_complete = passed_region if success_mode == OBSTACLE_SUCCESS_MODE else reached
        fallen = truth["height_m"] < 0.22 or truth["tilt_rad"] > 0.7
        contact_stop = plan.get("stop_on_contact", False) and world.collided
        safety_stop = plan.get("stop_on_unsafe", False) and (
            truth["tilt_rad"] > 0.35 or footprint_boundary_clearance(actual, course.limits) < 0.0
        )
        if video and (step % 2 == 0 or task_complete or fallen or contact_stop):
            video_qpos.append(base.data.qpos.copy())
            video_time.append((step + 1) * DT)
            video_mocap.append(base.data.mocap_pos.copy())
        # Join names for the saved trajectories only, after executing the neural action.
        for raw, associated in zip(detections, identified):
            for measurement, box in zip(raw["detections"], associated["detections"]):
                names_for_recording[box["identity"]] = measurement["identity"]
        recorded_tracks = {
            names_for_recording[k]: v for k, v in tracks.tracks.items() if k in names_for_recording
        }
        if navigator.last_step == step and hasattr(navigator, "slot_identities"):
            navigator.trace[-1]["evaluation_object_names"] = [
                names_for_recording.get(k) for k in navigator.slot_identities
            ]
        values = dict(
            time=t,
            pose=actual,
            true_twist=[truth["vx_mps"], truth["yaw_rate_rps"]],
            heading=estimator.heading,
            measured=measured,
            command=command,
            desired=desired,
            clearance=course.clearance(actual, course.centers((step + 1) * DT)),
            tilt=truth["tilt_rad"],
            height=truth["height_m"],
            latency_ms=latency,
            heading_error=heading_error,
            speed_error=measured[0] - true_v,
            heading_variance=estimator.covariance[0, 0],
            **completion.last,
            visible=[identity in course.visible(pose[:2], centers) for identity in ("tag17", "tag42")],
            mode=navigator.mode,
            actor_centers=course.centers((step + 1) * DT),
            object_centers=course.object_centers((step + 1) * DT),
            track_centers=[
                recorded_tracks[o["name"]]["x"][:2].copy()
                if o["name"] in recorded_tracks
                else [np.nan, np.nan]
                for o in course.objects
            ],
            track_age=[
                (step - recorded_tracks[o["name"]]["step"]) * DT
                if o["name"] in recorded_tracks
                else np.nan
                for o in course.objects
            ],
            observed_pose=observed.copy(),
            goal_distance_m=float(np.linalg.norm(observed[:2] - course.goal[:2])),
            course_used=motion.last["course_used"],
            course_updates=motion.accepted,
            true_speed_mps=truth["speed_mps"],
            true_arrival=reached,
        )
        for key in keys:
            log[key].append(values[key])
        if fallen or task_complete or contact_stop or safety_stop:
            break
    a = {key: np.asarray(value) for key, value in log.items()}
    source = folder / f"{label}_{spec['name']}_s{seed}.npz"
    np.savez_compressed(
        source,
        **a,
        object_names=np.asarray(object_names),
        sensor_replay=np.asarray(sensor_log),
        obstacle_replay=np.asarray(obstacle_log).reshape(-1, 6),
        orientation_replay=np.asarray(orientation_log).reshape(-1, 4),
        video_qpos=np.asarray(video_qpos),
        video_time=np.asarray(video_time),
        video_mocap=np.asarray(video_mocap),
        **estimator.snapshot(),
    )
    elapsed = (step + 1) * DT
    arrived = np.flatnonzero(a["true_arrival"])
    first_arrival = float(a["time"][arrived[0]] + DT) if len(arrived) else None
    observed_arrivals = np.flatnonzero(a["completion_blocked"] == 0)
    first_observed = float(a["time"][observed_arrivals[0]]) if len(observed_arrivals) else None
    trace_path = source.with_name(source.stem + "_neural.json")
    save_json(trace_path, navigator.trace)
    control_record = dict(
        trace=str(trace_path),
        updates=len(navigator.trace),
        commands_equal_controller=bool(np.array_equal(a["desired"], a["command"])),
        completion_observer="Obstacle-region traversal ends the environment; goal-marker entry is diagnostic. Neither feeds motor commands."
        if success_mode == OBSTACLE_SUCCESS_MODE
        else "Legacy goal-marker termination for explicit historical reproduction.",
    )
    controller_budget = navigator.budget()
    decision_ms = np.asarray([r["decision_ms"] for r in navigator.trace])
    row = dict(
        method=label,
        navigator=label,
        controller_kind=controller_kind,
        task=spec["name"],
        spec=spec,
        seed=seed,
        family=spec.get("family", "legacy"),
        pattern=spec.get("pattern", "legacy"),
        object_names=object_names,
        initial_pose_prior=course.start.tolist(),
        platform="Go2",
        body_budget=base.audit(),
        source=str(source),
        **episode_metrics(a, course, world, reported, elapsed, plan["deadline_s"], success_mode),
        physically_arrived=bool(len(arrived)),
        first_true_arrival_s=first_arrival,
        first_observed_arrival_s=first_observed,
        confirmation_delay_s=first_observed - first_arrival
        if reported and first_arrival is not None
        else None,
        arrival_criterion=dict(mode=ARRIVAL_MODE, parameters=completion.parameters()),
        decision_switches=navigator.switches,
        simulated_seconds=float(base.data.time),
        stop_on_contact=plan.get("stop_on_contact", False),
        align_start_after_warmup=plan.get("align_start_after_warmup", False),
        align_first_detection_to_localization=plan.get("align_first_detection_to_localization", False),
        actual_initial_pose=[initial_state["x_m"], initial_state["y_m"], initial_state["yaw_rad"]],
        wall_seconds=time.perf_counter() - started,
        executed_task_seconds=elapsed,
        initialization_seconds=initialization_seconds,
        recording_interval_s=[float(video_time[0]), float(video_time[-1])] if video_time else None,
        estimator_budget=estimator.budget(),
        controller_budget=controller_budget,
        controller_mean_ms=float(decision_ms.mean()),
        controller_p95_ms=float(np.quantile(decision_ms, 0.95)),
        controller_decisions=int(len(decision_ms)),
        controller_decisions_over_100_ms=int((decision_ms > 100.0).sum()),
        controller=control_record,
        heading_cue=plan.get("heading_cue", "landmarks"),
        use_course_heading=plan.get("use_course_heading", True),
        landmark_observations_used=plan.get("heading_cue", "landmarks") == "landmarks",
        track_budget=tracks.budget(),
        motion_budget=motion.budget(),
        anonymous_detection_association=True,
        video_frames=len(video_qpos),
        gradient_updates=0,
        contact_events=world.contact_events,
        contact_pair_seconds=[
            dict(pair=[base.model.geom(g).name for g in pair], seconds=count * base.model.opt.timestep)
            for pair, count in world.pair_steps.items()
        ],
        gyro_interface=dict(
            tilt_compensated=False, absolute_imu_yaw_supplied=False, hardware_validated=False
        ),
        orientation_interface=dict(
            source="Existing delayed egocentric box orientation detections",
            world_orientation_supplied=False,
            added_orientation_noise_rad=0.0,
            assumption="Detected object axes remain approximately fixed while translating; no privileged static/dynamic labels.",
        ),
    )
    tail_gaps = obstacle_tail_clearances(
        a["pose"], course.start, course.goal, a["object_centers"], half_sizes, object_yaws
    )
    row["true_object_passages"] = {}
    for j, obj in enumerate(course.objects):
        passed = tail_gaps[:, j] > 0.0
        first = np.flatnonzero(passed)
        row["true_object_passages"][obj["name"]] = dict(
            first_tail_clear_s=float(a["time"][first[0]] + DT) if len(first) else None,
            reentries=int((np.diff(passed.astype(int)) < 0).sum()),
        )
    save_json(source.with_suffix(".json"), row)
    print(
        label,
        spec["name"],
        seed,
        "physical_event_free_completed",
        row["physical_event_free_completed"],
        "margin_warning",
        row["clearance_margin_warning"],
        "collision",
        row["collision"],
        "time",
        elapsed,
        flush=True,
    )
    return row
