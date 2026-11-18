"""Compare recorded wall-exit trajectories, archive outcomes and render the four frozen networks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from channel_competition.crossing_choice_learning import RUN, STATIONS, prior
from channel_competition.encounter_learning import read
from channel_competition.object_motion_report import export_decisions, pair_paths
from channel_competition.passage_response_learning import decisions
from channel_competition.retention_learning import EVIDENCE
from common.experiment import save_json
from common.go2.geometry import FOOTPRINT, polygon_clearance, rectangle
from common.go2.localization import DT


def trajectories(folder):
    previous = prior(folder)
    return dict(v30=previous["confirmation"]["v30"]["crossing_a"],
                v31=previous["confirmation"]["v31"]["crossing_a"],
                v32=previous["directional_wall_readout"]["candidate"]["crossing_a"],
                v33=read(folder/"selection.json")["episodes"]["crossing_a"])


def station_measurements(row):
    source = Path(row["source"])
    record = read(source.with_suffix(".json"))
    stations = {}
    with np.load(source) as saved:
        target = saved["object_names"].tolist().index("crossing_3")
        for x in STATIONS:
            hits = np.flatnonzero(saved["pose"][:,0] >= x)
            if len(hits):
                i = hits[0]
                pose = saved["pose"][i]
                center = saved["object_centers"][i,target]
                stations[str(x)] = dict(time_s=float(saved["time"][i]+DT), body_pose=pose.tolist(),
                    crossing_center=center.tolist(), lateral_center_separation_m=float(abs(pose[1]-center[1])),
                    command=saved["command"][i].tolist(), body_twist=saved["true_twist"][i].tolist())
    return dict(source=row["source"], safe=row["safe"], elapsed_s=row["time_s"], contact=row["contact"],
                wall_four=record["true_object_passages"]["wall_4"], crossing_three=record["true_object_passages"]["crossing_3"],
                stations=stations)


def restart_exit(row, cut):
    """Record what the model saw, with independent body/obstacle geometry for interpretation."""
    source = Path(row["source"])
    record = read(source.with_suffix(".json"))
    targets = {o["name"]:o for o in record["spec"]["objects"] if o["name"] in ("wall_5", "restart_3")}
    samples = []
    with np.load(source) as saved:
        names = saved["object_names"].tolist()
        for step in decisions(row):
            t = step["time_s"]
            if not cut-1e-6 <= t <= cut+1.5 or "restart_3" not in step["evaluation_object_names"]:
                continue
            slot = step["evaluation_object_names"].index("restart_3")
            i = int(np.argmin(abs(saved["time"]+DT-t)))
            pose = saved["pose"][i]
            body = rectangle(pose[:2], FOOTPRINT, pose[2])
            gaps = {}
            for key,o in targets.items():
                center = saved["object_centers"][i,names.index(key)]
                gaps[key] = polygon_clearance(body, rectangle(center, o["half_size"], o["yaw"]))
            samples.append(dict(time_s=t, pose=pose.tolist(), command=step["command"], footprint_gaps_m=gaps,
                passage_activity=step["passage_activity"][slot], turn_withdrawal=step["yield_memory"][slot],
                stopping_room_m=step["stopping_room_m"][slot], fast_pass_lateness_m=step["fast_pass_lateness_m"][slot]))
    return dict(seed=row["seed"], safe=row["safe"], contact=row["contact"], cut_s=cut, samples=samples,
        geometry="Conservative planar footprint at the decision time. Actual contact is logged separately at 1 kHz.")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    fig, (route, progress) = plt.subplots(1, 2, figsize=(10.6, 3.8), layout="constrained")
    colors = ("#3379a0", "#a76b12", "#80539b", "#007c69")
    for (label,row), color in zip(rows.items(), colors, strict=True):
        with np.load(row["source"]) as data:
            xy, time = data["pose"][:,:2], data["time"]+DT
            mask = (xy[:,0] > 11.25) & (xy[:,0] < 15.35)
            route.plot(xy[mask,0], xy[mask,1], color=color, lw=1.8, label=label)
            if not row["safe"]:
                route.scatter(*xy[-1], color=color, marker="x", s=60)
            progress.plot(time, xy[:,0], color=color, lw=1.8)
            crossed = np.flatnonzero(xy[:,0] >= 14.2)
            if len(crossed):
                arrival = time[crossed[0]]
                progress.plot(arrival, 14.2, "o", color=color, markersize=4, zorder=3)
                progress.annotate(f"{arrival:.2f} s", (arrival, 14.2), xytext=(3, -15),
                                  textcoords="offset points", color=color, fontsize=8)
    record = read(Path(rows["v33"]["source"]).with_suffix(".json"))
    wall = next(o for o in record["spec"]["objects"] if o["name"]=="wall_4")
    x, y = wall["center"]
    w, h = wall["half_size"]
    route.add_patch(Rectangle((x-w, y-h), 2*w, 2*h, facecolor="#666666", alpha=.32))
    route.axvline(14.2, color="#888888", ls=":", lw=1.4)
    route.text(14.13, -2.40, "Mover 3 path", ha="right", fontsize=8)
    route.text(11.40, 2.15, "×  contact", fontsize=8)
    route.set(xlim=(11.25,15.35), ylim=(-2.6,2.45), xlabel="Course x (m)", ylabel="Course y (m)",
              title="Paths past wall 4")
    route.set_aspect("equal", adjustable="box")
    route.legend(ncol=2, loc="upper right", fontsize=8)
    progress.axhline(14.2, color="#888888", ls=":", lw=1.4)
    progress.set(xlim=(30,54), ylim=(11,16.7), xlabel="Simulation time (s)", ylabel="Body center x (m)",
                 title="Time of arrival at mover 3")
    progress.grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def render_panel(job):
    from common.go2.clearance_audit import audit
    from common.go2.simulation_video import render
    output, label, row = job
    source = Path(row["source"])
    gap, video = output/(label+"_gap"), output/(label+".mp4")
    audit(source, gap)
    render(source, video, label, gap.with_suffix(".npz"))
    return dict(name=label, label=label, source=str(source), audit=str(gap.with_suffix(".npz")), video=str(video))


def movie(folder):
    from common.go2.comparison_video import compose
    output = folder/"video"
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        panels = list(pool.map(render_panel, [(output,k,v) for k,v in trajectories(folder).items()]))
    manifest = output/"panels.json"
    save_json(manifest, panels)
    compose(manifest, output/"crossing_119203.mp4", Path("C:/Windows/Fonts/msyh.ttc"),
        title="第四墙出口与第三个横穿障碍", subtitle="种子 119203　同一足式 Go2、运动相位和仿真时钟",
        footer="从起点独立运行。完整清空障碍区且无接触、越界或过度倾斜才计成功。")


@torch.no_grad()
def report(folder, output):
    torch.set_num_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {k:read(folder/(k+".json")) for k in ("switch","axes","fit","screen","selection","matched",
                                                   "confirmation_plan","confirm_mixed","confirm_static","exit")}
    rows = trajectories(folder)
    selections = data["selection"]["episodes"]
    figure = output.with_name(output.stem+"_routes.png")
    plot(rows, figure)
    samples = {k:selections[k] for k in ("crossing_a","crossing_advanced","crossing_wall","restart_100122")}
    samples["restart_118202"] = selections["restart_118202"]
    samples["restart_left"] = data["confirm_mixed"]["v33"]["restart_left"]
    path = data["confirmation_plan"]["checkpoint"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    replay = export_decisions(output.with_name(output.stem+"_replay.npz"), samples, payload,
        verification_case="crossing_a", extra_fields=("passage_activity","yield_trigger","yield_memory",
            "stopping_room_m","fast_pass_lateness_m","pace_native_forward","passage_normal_y"))
    replay["verified_commands"] = replay.pop("verified_early_restart_commands")
    replay["verification_case"] = "crossing_a"
    counts = dict(matched_parent_switches=len(data["switch"]), matched_readout_interventions=len(data["axes"]),
        trained_readout_selection=sum(map(len,data["screen"].values())),
        additional_development=sum(len(read(p)["added_physics"]) for p in folder.glob("*_guards.json")),
        matched_candidate=len(data["matched"]), frozen_mixed=sum(map(len,data["confirm_mixed"].values())),
        frozen_static=sum(map(len,data["confirm_static"].values())), post_confirmation_branches=len(data["exit"]))
    results = {}
    for group, names in (("mixed",("crossing_left","crossing_right","new_phase_left","new_phase_right","restart_left","restart_right")),
                         ("static",("four_walls","eight_walls_right"))):
        results[group] = {method:dict(safe=sum(rows[k]["safe"] for k in names), total=len(names),
            failed=[k for k in names if not rows[k]["safe"]]) for method,rows in data["confirm_"+group].items()}
    pre = prior(folder)
    v31 = {**pre["selection"]["candidate"], **pre["confirmation"]["v31"]}
    guard_static = data["selection"]["static"]
    static_new = data["confirm_static"]
    static_pairs = {k:pair_paths(v, static_new["v21"][k]) for k,v in static_new["v33"].items()}
    exit_rows = dict(new_left=samples["restart_left"], retained_left=samples["restart_118202"])
    exit_signals = {r["condition"]:restart_exit(exit_rows[r["condition"]], r["handoff_s"])
                    for r in data["exit"] if r["after"]=="native_turn"}
    video_file = folder/"video/crossing_119203.json"
    save_json(output, dict(checkpoint=path, development=dict(v31=sum(v["safe"] for v in v31.values()),
        v33=sum(v["safe"] for v in selections.values()), total=len(selections), static=guard_static),
        frozen_counts=results, frozen_static_pairs=static_pairs, new_physical_episodes=counts,
        total_new_physical_episodes=sum(counts.values()), mppi_episodes=0, route_measurements={
            k:station_measurements(v) for k,v in rows.items()}, route_figure=figure.as_posix(), replay=replay,
        restart_exit_signals=exit_signals,
        video=read(video_file) if video_file.exists() else None, **data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("video","report"))
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=EVIDENCE/"crossing_choice_01.json")
    args = parser.parse_args()
    if args.stage=="video":
        movie(args.folder)
    else:
        report(args.folder, args.output)
