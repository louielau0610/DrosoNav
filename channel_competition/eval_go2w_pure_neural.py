"""Run offline Go2-W restarts and sensor replay through the causal shadow interface."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from channel_competition.flynav_core import load_core
from channel_competition.go2w_route import SingleObstacleRoute
from channel_competition.go2w_shadow import Go2WShadow
from channel_competition.policy_runtime import CORE_ACTIVITY, export_policy
from common.experiment import save_json
from common.go2.geometry import footprint_boundary_clearance


PACKAGE = Path(__file__).resolve().parent
ARCHIVE = Path("runs/flynav_core/go2w_region_eval/four_obstacles_jWXKJ1")
METHODS = {"v37": "field-v37", "v37_region": "field-v37-region",
           "v38_full": "field-v38", "flynav_core": "field-flynav-core",
           "flynav_core_egress": "field-flynav-core", "flynav_core_contours": "field-flynav-core"}
for variant in ("s202", "s303", "coupled", "domain"):
    METHODS[f"flynav_core_{variant}"] = "field-flynav-core"
STARTS = (0.0, 21.0, 31.11)
LAYOUTS = ("recorded", "lock", "narrow", "wide")
PERTURBATION_SEEDS = (11, 19, 29, 41)


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    x, y = np.moveaxis(xy, -1, 0)
    return np.stack((c * x - s * y, s * x + c * y), -1)


def gaps(pose, boxes, half):
    center, size, yaw = boxes[:, :2], boxes[:, 2:4], boxes[:, 4]
    delta = center - pose[:2]
    local, other = rotate(delta, -pose[2]), rotate(delta, -yaw)
    co, si = abs(np.cos(yaw - pose[2])), abs(np.sin(yaw - pose[2]))
    return np.maximum.reduce((
        abs(local[:, 0]) - half[0] - size[:, 0] * co - size[:, 1] * si,
        abs(local[:, 1]) - half[1] - size[:, 0] * si - size[:, 1] * co,
        abs(other[:, 0]) - size[:, 0] - half[0] * co - half[1] * si,
        abs(other[:, 1]) - size[:, 1] - half[0] * si - half[1] * co,
    ))


def visible(pose, boxes):
    angles = pose[2] + np.arange(360) * np.pi / 180
    yaw = boxes[:, 4, None]
    rays = rotate(np.stack((np.cos(angles), np.sin(angles)), -1)[None], -yaw)
    origin = rotate(pose[:2] - boxes[:, :2], -boxes[:, 4])[:, None]
    size = boxes[:, None, 2:4]
    parallel = abs(rays) < 1e-9
    den = np.where(parallel, 1.0, rays)
    a, b = (-size - origin) / den, (size - origin) / den
    entry = np.where(parallel, -np.inf, np.minimum(a, b)).max(-1).clip(0)
    leave = np.where(parallel, np.inf, np.maximum(a, b)).min(-1)
    hit = (leave >= entry) & ~(parallel & (abs(origin) > size)).any(-1)
    distance = np.where(hit, entry, np.inf)
    return np.unique(distance.argmin(0)[distance.min(0) <= 5.0])


def box_table(boxes):
    return np.array([[*b["center"], *b["half_size"], b["yaw"]] for b in boxes])


def far_edge(boxes):
    return float(np.max(boxes[:, 0] + boxes[:, 2] * abs(np.cos(boxes[:, 4])) +
                        boxes[:, 3] * abs(np.sin(boxes[:, 4]))))


def reconstruct(archive):
    if archive == ARCHIVE and not archive.is_dir():
        import zipfile

        with zipfile.ZipFile(PACKAGE / "data" / "go2w_region_02.zip") as recording:
            recording.extractall(archive.parent)
    proposals = read_lines(archive / "proposals.jsonl")
    header = proposals[0]
    commands = read_lines(archive / "commands.jsonl")
    frames = {p["stamp_s"]: p for p in read_lines(archive / "frames.jsonl")[1:] if p["kind"] == "frame"}
    rows = [p for p in proposals[1:] if p["stamp_s"] <= commands[-1]["stamp_s"]]
    time = np.array([r["stamp_s"] - commands[0]["stamp_s"] for r in rows])
    raw = [frames[r["stamp_s"]] for r in rows]

    def index(t):
        return int(np.abs(time - t).argmin())

    def nearest(t, xy):
        return min(raw[index(t)]["boxes"], key=lambda b: np.linalg.norm(np.asarray(b["center"]) - xy))

    stable = [nearest(0, (1.66, 0.05)), nearest(0, (2.57, -0.93)), nearest(0, (3.57, 1.07))]
    layouts = {w: box_table(stable + [nearest(t, (4.475, -0.075))])
               for w, t in (("lock", 2.21), ("narrow", 31.11), ("wide", 42.0))}
    layouts["recorded"] = layouts["narrow"]
    last = rows[-1]["route"]
    station = last["obstacle_far_edge_m"]
    site = dict(header["site"], goal_field_xy_m=last["reference_xy_m"], region_far_edge_m=station)
    starts = {t: (time[index(t)], np.array(rows[index(t)]["pose"]), np.array(raw[index(t)]["twist"])) for t in STARTS}
    reference = json.loads((PACKAGE / "evidence" / "go2w_v37_region_02.json").read_text(encoding="utf-8"))
    response = np.array(reference["reconstruction"]["response_mse_tau_delay_gain"])[:, 1:]
    return site, station, layouts, starts, time, raw, response


def make_shadow(site, method, seed, checkpoint, runtime, single, backend="onnxruntime"):
    profile = METHODS[method]
    route = "region" if not single or method == "v37_region" else "single"
    shadow = Go2WShadow(site, profile, seed, checkpoint=checkpoint, runtime=runtime, route_mode=route, backend=backend)
    if single and method == "v37_region":
        shadow.route = SingleObstacleRoute(site)
    shadow.navigator.trace_activity = CORE_ACTIVITY if profile == "field-flynav-core" else ()
    return shadow


def frame(stamp, pose, velocity, boxes, std):
    return dict(kind="frame", stamp_s=stamp, odom_s=stamp, cloud_start_s=stamp - 0.04,
                cloud_s=stamp - 0.02, pose=pose.tolist(), twist=velocity.tolist(), boxes=boxes,
                points=360, retained_points=len(boxes), yaw_variance=std * std)


@torch.inference_mode()
def closed_loop(shadow, geometry, start, initial_velocity, response, out, *, seed=0, sensor="complete",
                replay=None, single=False, seconds=45.0, takeover=None,
                estimated_boxes=None, clearance_finish=None):
    pose, velocity = start.copy(), initial_velocity.copy()
    route = shadow.route
    limits = route.limits.flatten()
    half = np.asarray(route.body["half_size"])
    initial = gaps(pose, geometry, half)
    outcome = "initial_overlap" if initial.min() <= 0 else "timeout"
    obstacle = int(initial.argmin() + 1) if outcome == "initial_overlap" else None
    minimum, boundary = float(initial.min()), float(footprint_boundary_clearance(pose, limits))
    finish = far_edge(geometry) if single else route.far_edge
    if clearance_finish is not None:
        finish = clearance_finish
    estimates = geometry if estimated_boxes is None else estimated_boxes
    rng = np.random.default_rng(seed)
    response_tau, response_delay, response_gain = response.T
    action = np.zeros(2)
    durations, commands, stamps, poses, velocities, clearances = [], [], [], [], [], []
    missing, elapsed = 0, 0.0
    phase = "approach"
    first_pass = None
    sigma = shadow.tracks.measurement_std
    epoch = takeover["stamp"] if takeover else 10.0
    for k in range(round(seconds / 0.1)):
        if outcome != "timeout":
            break
        t = k * 0.1
        if sensor == "recorded":
            timeline, rows, restart = replay
            j = np.clip(np.searchsorted(timeline, t + restart, side="right") - 1, 0, len(rows) - 1)
            detections = rows[j]["boxes"]
        else:
            ids = np.arange(len(geometry)) if sensor == "complete" else visible(pose, geometry)
            missing += int(len(ids) < len(geometry) and (not takeover or k > 0))
            box_noise = rng.normal(0, [sigma, sigma, 0.027], (len(geometry), 3)) if sensor == "occlusion_noise" else np.zeros((len(geometry), 3))
            detections = [dict(center=(estimates[i, :2] + box_noise[i, :2]).tolist(),
                               half_size=estimates[i, 2:4].tolist(), yaw=float(estimates[i, 4] + box_noise[i, 2]))
                          for i in ids]
        estimate = pose.copy()
        if sensor == "occlusion_noise":
            estimate += rng.normal(0, [0.007, 0.007, 0.018])
        # The real sample at takeover already advanced the shadow at t=0.
        proposal = (takeover["proposal"] if takeover and k == 0 else
                    shadow.frame(frame(epoch + t, estimate, velocity, detections, 0.02)))
        if proposal is not None:
            action = np.array([proposal["forward_mps"], proposal["yaw_rate_rps"]])
            durations.append(proposal["decision_ms"])
            phase = proposal["route"]["status"]
        commands.append(action)
        stamps.append(t)
        for sub in range(4):
            dt = 0.025
            instant = t + (sub + 0.5) * dt
            ij = np.searchsorted(stamps, instant - response_delay, side="right") - 1
            u = np.array([commands[i][j] if i >= 0 else 0.0 for j, i in enumerate(ij)])
            if takeover:
                for axis in np.flatnonzero(ij < 0):
                    h = np.searchsorted(takeover["command_times"], instant - response_delay[axis], side="right") - 1
                    if h >= 0:
                        u[axis] = takeover["commands"][h, axis]
            u *= response_gain
            next_velocity = u + (velocity - u) * np.exp(-dt / response_tau)
            v, w = (velocity + next_velocity) * 0.5
            heading = pose[2] + 0.5 * dt * w
            pose += dt * np.array([v * np.cos(heading), v * np.sin(heading), w])
            velocity = next_velocity
            signed = gaps(pose, geometry, half)
            bound = float(footprint_boundary_clearance(pose, limits))
            minimum, boundary = min(minimum, float(signed.min())), min(boundary, bound)
            elapsed = instant + 0.5 * dt
            rear = pose[0] - half @ abs(np.array([np.cos(pose[2]), np.sin(pose[2])]))
            if rear > finish and first_pass is None:
                first_pass = elapsed
            poses.append(pose.copy())
            velocities.append(velocity.copy())
            clearances.append([elapsed, signed.min(), bound, rear - finish])
            if signed.min() <= 0:
                outcome, obstacle = "overlap", int(signed.argmin() + 1)
            elif bound < 0.0:
                outcome = "outside"
            elif first_pass is not None and (not single or phase == "rejoined"):
                outcome = "passed"
            if outcome != "timeout":
                break
    np.savez_compressed(out, pose=np.asarray(poses), twist=np.asarray(velocities), command=np.asarray(commands),
                        command_time_s=np.asarray(stamps), clearance=np.asarray(clearances), boxes=geometry,
                        initial_pose=start, limits=limits, finish=finish)
    navigator = shadow.navigator
    budget = navigator.model.budget()
    params = budget.get("deployment_parameters", budget.get("trainable_parameters"))
    extra = sum(p.numel() for p in navigator.region_readout.parameters()) if navigator.region_readout else 0
    return dict(
        outcome=outcome, passed=outcome == "passed", min_axis_gap_m=minimum, min_boundary_gap_m=boundary,
        initial_gap_m=float(initial.min()), overlap_obstacle=obstacle, elapsed_s=elapsed,
        whole_body_pass_s=first_pass, end_pose=pose.tolist(), finish_station_m=finish,
        controller_mean_ms=float(np.mean(durations)) if durations else None,
        controller_p95_ms=float(np.quantile(durations, 0.95)) if durations else None,
        params=params + extra, region_readout_params=extra, rejoined=phase == "rejoined",
        occluded_ticks=missing, trajectory=str(out),
    )


@torch.inference_mode()
def first_trial_recorded(shadow, frames, path):
    proposals = [p for f in frames if f["kind"] == "frame" and (p := shadow.frame(f)) is not None]
    save_json(path, proposals)
    return dict(frames=len(proposals), last_route_status=proposals[-1]["route"]["status"], path=str(path))


def traversal_site(site, finish):
    field = "limits_field_xmin_xmax_ymin_ymax_m"
    limits = list(site[field])
    xmin, xmax, _, _ = site["self_body_xmin_xmax_ymin_ymax_m"]
    limits[1] = max(limits[1], finish + (xmax - xmin) + 0.31)
    return dict(site, **{field: limits}, region_far_edge_m=finish)


def warm_shadow(shadow, packets, recorded_commands, start_stamp, stop_stamp):
    history = [f for f in packets if start_stamp <= f["stamp_s"] <= stop_stamp]
    proposals = [p for f in history if (p := shadow.frame(f)) is not None]
    if not proposals or proposals[-1]["stamp_s"] != stop_stamp:
        raise ValueError("The handover must coincide with a recorded policy decision")
    # Commands already in the physical actuator delay line came from the original driver.
    applied = [c for c in recorded_commands if c["stamp_s"] < stop_stamp]
    return dict(stamp=stop_stamp, proposal=proposals[-1], frame_count=len(history),
                first_stamp=history[0]["stamp_s"], proposal_count=len(proposals),
                command_times=np.array([c["stamp_s"]-stop_stamp for c in applied]),
                commands=np.array([[c["command"]["x"], c["command"]["z"]] for c in applied]))


def extend_field_protocol(args):
    """Preserve published diagnostic rows and add pose-conditioned ray observations."""
    old = json.loads(args.extend_round3.read_text(encoding="utf-8"))
    site, lock, layouts, starts, timeline, frames, response = reconstruct(args.archive)
    packets = [f for f in read_lines(args.archive/"frames.jsonl") if f["kind"] == "frame"]
    commands = read_lines(args.archive/"commands.jsonl")
    epoch = commands[0]["stamp_s"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    collected = []
    for method, profile in METHODS.items():
        folder = output/method
        folder.mkdir(exist_ok=True)
        checkpoint = runtime = None
        if profile == "field-flynav-core":
            stem = method if method.endswith(("_s202", "_s303")) else method + "_s101"
            checkpoint = (args.models/(stem+".pt")).resolve()
            model, _ = load_core(checkpoint)
            runtime = folder/"policy.onnx"
            export_policy(model, runtime)
        rows = [r for r in old["episodes"] if r["method"] == method]
        if not rows and method == "v37_region":
            historical = argparse.Namespace(**vars(args))
            historical.output, historical.methods = folder, [method]
            run(historical)
            rows = json.loads((folder/"go2w_episodes.json").read_text(encoding="utf-8"))["episodes"]
        if len(rows) != 21:
            raise ValueError(f"Expected all 21 historical records for {method}")
        def episode(task, layout, start, seed=0, noisy=False):
            geometry = layouts[layout]
            finish = max(lock, far_edge(geometry))
            scene = traversal_site(site, finish)
            shadow = make_shadow(scene, method, seed, checkpoint, runtime, False, args.backend)
            exact, pose, velocity = starts[start]
            takeover = None
            if start > 0:
                # Use acquisition timestamps rather than reconstructing absolute time by addition.
                stop_stamp = frames[int(np.abs(timeline-exact).argmin())]["stamp_s"]
                takeover = warm_shadow(shadow, packets, commands, epoch, stop_stamp)
            sensor = "occlusion_noise" if noisy else "occlusion"
            path = folder/f"{task}_{layout}_{start:g}_{seed}.npz"
            metrics = closed_loop(shadow, geometry, pose, velocity, response, path, seed=seed, sensor=sensor,
                                  takeover=takeover)
            return dict(method=method, task=task, layout=layout, start_s=exact, seed=seed, sensor=sensor,
                        checkpoint=str(checkpoint) if checkpoint else None,
                        limits=scene["limits_field_xmin_xmax_ymin_ymax_m"],
                        warmup_frames=takeover["frame_count"] if takeover else 0,
                        warmup_proposals=takeover["proposal_count"] if takeover else 0,
                        warmup_first_stamp=takeover["first_stamp"] if takeover else None,
                        warmup_last_stamp=takeover["stamp"] if takeover else None, **metrics)
        traverse, takeover = "four_obstacles_causal_traverse", "four_obstacles_shadow_takeover"
        rows.extend(episode(traverse, layout, 0.0) for layout in ("lock", "narrow", "wide"))
        rows.extend(episode(traverse, layout, 0.0, seed, True)
                    for layout in ("narrow", "wide") for seed in PERTURBATION_SEEDS)
        rows.extend(episode(takeover, layout, t) for t in STARTS for layout in ("lock", "narrow", "wide"))
        collected.extend(rows)
        save_json(folder/"go2w_episodes.json", dict(method=method, backend=args.backend,
                  scope="Historical diagnostics plus pose-conditioned traversal and shadow takeover.",
                  checkpoint=str(checkpoint) if checkpoint else None, response_tau_delay_gain=response.tolist(), episodes=rows))
        print(method, [(key, sum(q["passed"] for q in rows if q["task"] == key)) for key in (traverse,takeover)], flush=True)
    save_json(output/"go2w_episodes.json", dict(old, episodes=collected, historical_source=str(args.extend_round3.resolve()),
              scope="Original offline diagnostics plus two causal closed-loop protocols. New protocols keep the reconstructed "
                    "obstacles fixed, extend forward collection space, and generate visible measurements at the simulated pose. "
                    "Takeover uses real frames through the inclusive handover tick. The first control interval applies its "
                    "last shadow proposal with previously applied commands in the actuator delay line."))


def run(args):
    site, lock, layouts, starts, timeline, frames, response = reconstruct(args.archive)
    first_site, *first = read_lines(args.first_trial / "frames.jsonl")
    first_frame = next(f for f in first if f["kind"] == "frame")
    first_box = min(first_frame["boxes"], key=lambda b: np.linalg.norm(np.asarray(b["center"]) - [1.68, 0.0]))
    first_geometry = box_table([first_box])
    one_site = dict(first_site["site"], region_far_edge_m=far_edge(first_geometry))
    args.output.mkdir(parents=True, exist_ok=True)
    args.output = args.output.resolve()
    policies = {m: p for m, p in (("flynav_core", args.checkpoint), ("flynav_core_egress", args.egress_checkpoint),
                                  ("flynav_core_contours", args.contour_checkpoint))
                if m in args.methods}
    for method in args.methods:
        if METHODS[method] == "field-flynav-core" and method not in policies:
            stem = method if method.endswith(("_s202", "_s303")) else method + "_s101"
            policies[method] = args.models/(stem + ".pt")
    rows = []
    for method in args.methods:
        checkpoint = policies.get(method)
        runtime = None
        if checkpoint is not None:
            model, _ = load_core(checkpoint)
            runtime = args.output / f"{method}.onnx"
            export_policy(model, runtime)

        def reset(current_site, seed=0, single=False):
            return make_shadow(current_site, method, seed, checkpoint, runtime, single, args.backend)

        for t, (exact_t, p, v) in starts.items():
            for layout in LAYOUTS:
                geometry = layouts[layout]
                scene = dict(site, region_far_edge_m=max(lock, far_edge(geometry)))
                sensor = "recorded" if layout == "recorded" else "complete"
                trace = args.output / f"{method}_{layout}_{t:g}.npz"
                row = closed_loop(reset(scene), geometry, p, v, response, trace, sensor=sensor,
                                  replay=(timeline, frames, exact_t))
                rows.append(dict(method=method, task="four_obstacles", layout=layout, start_s=exact_t, **row))
                print(method, layout, f"{t:g}", row["outcome"], f"{row['min_axis_gap_m']:.3f} m", flush=True)
        for layout in ("narrow", "wide"):
            for seed in PERTURBATION_SEEDS:
                geometry = layouts[layout].copy()
                geometry[:, :2] += np.random.default_rng(seed).normal(0, site["box_measurement_std_m"], (4, 2))
                scene = dict(site, region_far_edge_m=max(lock, far_edge(geometry)))
                path = args.output / f"{method}_perturb_{layout}_{seed}.npz"
                row = closed_loop(reset(scene, seed), geometry, starts[0.0][1], starts[0.0][2], response, path,
                                  seed=seed, sensor="occlusion_noise")
                rows.append(dict(method=method, task="four_obstacles_noisy", layout=layout, seed=seed, **row))
        replay = first_trial_recorded(reset(one_site, single=True), first, args.output / f"{method}_first_trial_replay.json")
        row = closed_loop(reset(one_site, single=True), first_geometry, np.array(first_frame["pose"]),
                          np.array(first_frame["twist"]), response, args.output / f"{method}_first_trial.npz",
                          single=True, sensor="occlusion_noise", seconds=38.0)
        rows.append(dict(method=method, task="single_obstacle_rejoin", recorded_replay=replay, **row))
        print(method, "single_obstacle_rejoin", row["outcome"], flush=True)
        save_json(args.output / "go2w_episodes.json", dict(
            archive=str(args.archive.resolve()), backend=args.backend, checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
            egress_checkpoint=str(args.egress_checkpoint.resolve()) if args.egress_checkpoint else None,
            contour_checkpoint=str(args.contour_checkpoint.resolve()) if args.contour_checkpoint else None,
            scope="Offline reconstructed geometry, original restarts with fresh recurrent state, recorded replay and planar kinematic closed loop.",
            response_tau_delay_gain=response.tolist(), episodes=rows,
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("onnxruntime", "openvino"), default="onnxruntime")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--first-trial", type=Path, default=Path("deployment/first_trial"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--egress-checkpoint", type=Path)
    parser.add_argument("--contour-checkpoint", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--extend-round3", type=Path, help="Original merged Go2-W episode JSON to preserve and extend")
    parser.add_argument("--models", type=Path, default=PACKAGE/"models/flynav_core")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.extend_round3:
        extend_field_protocol(args)
        return
    if args.methods is None:
        args.methods = ["v37", "v38_full", "flynav_core"]
        if args.egress_checkpoint:
            args.methods.append("flynav_core_egress")
        if args.contour_checkpoint:
            args.methods.append("flynav_core_contours")
    if "flynav_core" in args.methods and args.checkpoint is None:
        parser.error("FlyNavCore requires --checkpoint")
    if "flynav_core_egress" in args.methods and args.egress_checkpoint is None:
        parser.error("The Go2-W adaptation requires --egress-checkpoint")
    if "flynav_core_contours" in args.methods and args.contour_checkpoint is None:
        parser.error("The partial-contour policy requires --contour-checkpoint")
    run(args)


if __name__ == "__main__":
    main()
