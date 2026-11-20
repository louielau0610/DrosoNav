"""Offline rendering of recorded navigation; overlays never drive the robot."""

import argparse
import json
from pathlib import Path
import time
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from common.experiment import save_json
from common.go2.base import scene_xml, require_go2_record
from common.go2.world import DynamicCourse
from common.go2.localization import DT
from common.go2.geometry import footprint_boundary_clearance
from common.go2.completion import ARRIVAL_MODE, OBSTACLE_SUCCESS_MODE, GOAL_MARKER_RADIUS_M


def line(scene, start, end, color, width=2.0):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(color)
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(start), np.asarray(end))
    scene.ngeom += 1


def render(source, output, label=None, clearance_audit=None):
    start = time.perf_counter()
    source, output = Path(source), Path(output)
    row = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    require_go2_record(row)
    a = np.load(source)
    if len(a["video_qpos"]) == 0:
        raise ValueError("Episode has no recorded joint configurations")
    budget = row.get("controller_budget", row.get("neural_budget", {}))
    architecture = budget.get("architecture", "hDeltaK/PFG")
    authority = "v37 neural navigation"
    command_columns = list(row.get("command_columns", ("forward", "yaw")))
    yaw_column = command_columns.index("yaw")
    command_interface = " / ".join(command_columns)
    unsafe = np.flatnonzero((a["clearance"] < 0.05) | (a["tilt"] > 0.35))
    event_times = [float(a["time"][unsafe[0]] + DT)] if len(unsafe) else []
    contact_times = [event["physics_time_s"] for event in row["contact_events"]]
    first_unsafe = min(event_times + contact_times) if event_times or contact_times else None
    passages = [event["first_tail_clear_s"] for event in row.get("true_object_passages", {}).values()]
    safe_passages = [t for t in passages if t is not None and (first_unsafe is None or t < first_unsafe)]
    output.parent.mkdir(parents=True, exist_ok=True)
    course = DynamicCourse(row["spec"])
    boundary_gap = footprint_boundary_clearance(a["pose"], course.limits)

    def first_event(mask):
        indices = np.flatnonzero(mask)
        return float(a["time"][indices[0]] + DT) if len(indices) else None

    first_margin = first_event(a["clearance"] < 0.05)
    first_boundary = first_event(boundary_gap < 0.0)
    first_tilt = first_event(a["tilt"] > 0.35)
    first_contact = min(contact_times) if contact_times else None
    contact_free_passages = [
        t for t in passages if t is not None and (first_contact is None or t < first_contact)
    ]
    audited = None
    if clearance_audit is not None:
        with np.load(clearance_audit) as saved_audit:
            audited = {key: saved_audit[key] for key in ("time", "collider_gap")}
    parameters = row["arrival_criterion"]["parameters"]
    radius = parameters["position_limit_m"]
    arrival_text = (
        f"Arrival: robot center within {radius:.2f} m goal marker | No speed, heading or dwell requirement"
        if row["arrival_criterion"]["mode"] == ARRIVAL_MODE
        else f"Historical arrival: position < {radius:.2f} m and speed < {parameters['speed_limit_mps']:.2f} m/s"
    )
    avoidance_task = row.get("success_mode") == OBSTACLE_SUCCESS_MODE
    if avoidance_task:
        arrival_text = (
            "Success: safely clear the obstacle region | Goal distance and stopping are irrelevant"
        )
    model = mujoco.MjModel.from_xml_string(scene_xml(obstacles=course.obstacles + course.actors))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    renderer = mujoco.Renderer(model, height=480, width=640)
    overview = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(overview)
    overview.lookat[:] = [course.goal[0] / 2, 0.0, 0.15]
    overview.distance, overview.azimuth, overview.elevation = course.goal[0] * 1.45, 90.0, -58.0
    follow = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(follow)
    follow.distance, follow.azimuth, follow.elevation = 3.0, 135.0, -35.0
    lx, hx, ly, hy = course.limits
    boundary = np.array([[lx, ly, 0.025], [hx, ly, 0.025], [hx, hy, 0.025], [lx, hy, 0.025]])
    writer = imageio.get_writer(
        str(output), fps=25, codec="libx264", quality=8, macro_block_size=16, ffmpeg_log_level="error"
    )
    modes = ("LOW FORWARD SPEED", "FORWARD", "TURN LEFT", "TURN RIGHT", "NEAR GOAL", "REVERSE")
    try:
        for number, (qpos, t) in enumerate(zip(a["video_qpos"], a["video_time"])):
            data.qpos[:] = qpos
            data.mocap_pos[:] = a["video_mocap"][number]
            mujoco.mj_forward(model, data)
            index = min(len(a["time"]) - 1, int(np.searchsorted(a["time"] + DT, t - 1e-8)))
            follow.lookat[:] = qpos[:3]
            panels = []
            for camera in (overview, follow):
                renderer.update_scene(data, camera)
                for j in range(4):
                    line(renderer.scene, boundary[j], boundary[(j + 1) % 4], [0.3, 0.55, 1.0, 1.0], 2.0)
                for j, point in enumerate(
                    course.landmarks.values()
                    if row.get(
                        "landmark_observations_used", row.get("heading_cue", "landmarks") == "landmarks"
                    )
                    else ()
                ):
                    colour = [0.25, 0.7, 1.0, 1.0] if a["visible"][index, j] else [0.8, 0.3, 0.3, 1.0]
                    line(renderer.scene, np.r_[qpos[:2], 0.3], np.r_[point, 0.3], colour)
                goal = np.r_[course.goal[:2], 0.02]
                line(
                    renderer.scene,
                    goal - [GOAL_MARKER_RADIUS_M, 0.0, 0.0],
                    goal + [GOAL_MARKER_RADIUS_M, 0.0, 0.0],
                    [0.9, 0.9, 0.2, 1.0],
                    5.0,
                )
                line(
                    renderer.scene,
                    goal - [0.0, GOAL_MARKER_RADIUS_M, 0.0],
                    goal + [0.0, GOAL_MARKER_RADIUS_M, 0.0],
                    [0.9, 0.9, 0.2, 1.0],
                    5.0,
                )
                circle = np.c_[
                    goal[0] + radius * np.cos(np.linspace(0.0, 2 * np.pi, 33)),
                    goal[1] + radius * np.sin(np.linspace(0.0, 2 * np.pi, 33)),
                    np.full(33, 0.035),
                ]
                for first, second in zip(circle[:-1], circle[1:]):
                    line(renderer.scene, first, second, [0.3, 1.0, 0.3, 1.0], 2.0)
                center = np.r_[qpos[:2], 0.5]
                line(
                    renderer.scene,
                    center - [0.035, 0.0, 0.0],
                    center + [0.035, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    4.0,
                )
                line(
                    renderer.scene,
                    center - [0.0, 0.035, 0.0],
                    center + [0.0, 0.035, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    4.0,
                )
                panels.append(renderer.render().copy())
            frame = np.vstack(
                [
                    np.zeros((64, 1280, 3), dtype=np.uint8),
                    np.hstack(panels),
                    np.zeros((224, 1280, 3), dtype=np.uint8),
                ]
            )
            flags = []
            for event, text in (
                (first_contact, "CONTACT"),
                (first_boundary, "MAP BOUNDARY"),
                (first_tilt, "TILT"),
            ):
                if event is not None and t >= event:
                    flags.append(f"{text} since {event:.2f}s")
            status = " | ".join(flags) if flags else "No recorded contact / boundary / tilt event"
            margin = "below 5 cm" if a["clearance"][index] < 0.05 else "at least 5 cm"
            collider_text = "Collider gap: not audited"
            if audited is not None:
                audit_index = int(np.argmin(abs(audited["time"] - t)))
                collider_text = f"Collider gap {audited['collider_gap'][audit_index]:.3f} m"
            command_text = f"Command forward {a['command'][index, 0]:+.3f} m/s"
            if "lateral" in command_columns:
                command_text += (
                    f"   lateral {a['command'][index, command_columns.index('lateral')]:+.3f} m/s"
                )
            command_text += f"   yaw / actual {a['command'][index, yaw_column]:+.3f} / {a['true_twist'][index, 1]:+.3f} rad/s"
            texts = [
                (f"MuJoCo Go2 | {label or row['method']} | {row['task']} | seed {row['seed']}", 27),
                (f"t = {t:.2f} s   {modes[int(a['mode'][index])]}   {status}", 53),
                (f"True translation speed {a['true_speed_mps'][index]:.4f} m/s   {collider_text}", 575),
                (arrival_text, 604),
                (f"{architecture} -> {command_interface} | {authority} | Recorded physical states", 632),
                (
                    f"Observed position {a['completion_distance_m'][index]:.4f} m   Observed speed {a['completion_speed_mps'][index]:.4f} m/s",
                    660,
                ),
                (
                    f"Conservative footprint gap {a['clearance'][index]:.3f} m ({margin} buffer); map-boundary gap {boundary_gap[index]:.3f} m",
                    688,
                ),
                (command_text, 716),
                (
                    f"Tail passages without prior contact: {sum(p <= t for p in contact_free_passages)}/{len(passages)} | "
                    + "Blue: limits | Yellow: direction reference",
                    744,
                ),
            ]
            for text, y in texts:
                cv2.putText(
                    frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (235, 240, 245), 1, cv2.LINE_AA
                )
            writer.append_data(frame)
            if number == len(a["video_time"]) // 2:
                imageio.imwrite(output.with_suffix(".png"), frame)
        final = frame.copy()
        cv2.rectangle(final, (80, 180), (1200, 250), (22, 29, 38), -1)
        if avoidance_task and row["safe_completed"]:
            message = (
                f"SAFE OBSTACLE PASSAGE | {row['obstacle_passage_s']:.2f} s | no goal-arrival requirement"
            )
        elif (
            not avoidance_task
            and row["completed"]
            and first_contact is None
            and first_boundary is None
            and first_tilt is None
        ):
            end_label = (
                "environment end" if row["arrival_criterion"]["mode"] == ARRIVAL_MODE else "observed end"
            )
            message = f"ARRIVED | first physical {row['first_true_arrival_s']:.2f} s | {end_label} {row['elapsed_s']:.2f} s"
        elif first_contact is not None or first_boundary is not None or first_tilt is not None:
            message = "CONTACT / BOUNDARY / TILT EVENT | retained in results"
        else:
            message = "TASK INCOMPLETE | no contact / boundary / tilt event"
        cv2.putText(
            final, message, (105, 224), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 230, 180), 2, cv2.LINE_AA
        )
        for _ in range(25):
            writer.append_data(final)
        imageio.imwrite(output.with_name(output.stem + "_final.png"), final)
    finally:
        writer.close()
        renderer.close()
        a.close()
    metadata = dict(
        source=str(source.resolve()),
        video=str(output.resolve()),
        fps=25,
        frames=row["video_frames"] + 25,
        final_still_seconds=1.0,
        render_wall_seconds=time.perf_counter() - start,
        physics_reexecuted=False,
        architecture=architecture,
        execution_label=label,
        first_legacy_buffer_or_tilt_event_s=first_unsafe,
        first_contact_s=first_contact,
        first_footprint_margin_warning_s=first_margin,
        first_footprint_boundary_violation_s=first_boundary,
        first_tilt_violation_s=first_tilt,
        clearance_audit=str(clearance_audit) if clearance_audit is not None else None,
        legacy_buffered_tail_passages=len(safe_passages),
        contact_free_tail_passages=len(contact_free_passages),
        total_objects=len(passages),
        playback_speed=1.0,
        note="Recorded complete joint states; visualization never changes control. A footprint-buffer warning is not an actual contact. Collider gap uses the optional offline audit.",
    )
    save_json(output.with_suffix(".json"), metadata)
    print(output.resolve(), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--label", help="Execution mode shown in the video title")
    parser.add_argument(
        "--clearance-audit", type=Path, help="Offline collider-distance NPZ for this episode"
    )
    args = parser.parse_args()
    render(args.source, args.output, args.label, args.clearance_audit)


if __name__ == "__main__":
    main()
