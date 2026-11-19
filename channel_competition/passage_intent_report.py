"""Archive the matched intent exchanges and paired evaluation of the passage-intent network."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from channel_competition.crossing_choice_report import render_panel
from channel_competition.object_motion_report import export_decisions, pair_paths
from channel_competition.passage_intent_learning import ARCHIVE, EVIDENCE, RUN, read
from channel_competition.passage_response_learning import decisions
from common.experiment import save_json
from common.go2.localization import DT


def movie(folder, font):
    from common.go2.comparison_video import compose
    output = folder/"video"
    output.mkdir(exist_ok=True)
    old = next(r for r in read(folder/"exchange.json") if r["condition"]=="restart_left")
    rows = {"v33":dict(source=old["reference"]), "v34":read(folder/"surface_full.json")["episodes"]["restart_left"]}
    with ProcessPoolExecutor(max_workers=2) as pool:
        panels = list(pool.map(render_panel, [(output,k,v) for k,v in rows.items()]))
    manifest = output/"panels.json"
    save_json(manifest,panels)
    compose(manifest,output/"restart_120203.mp4",font,title="第五墙与重新启动的障碍",
            subtitle="种子 120203　从同一起点独立运行　同一足式 Go2 与仿真时钟",
            footer="通过整个障碍区才计成功。碰撞时刻以物理接触记录为准。")


def plot_exchange(folder, target):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    _, axes = plt.subplots(2,2,figsize=(9.4,5.6),layout="constrained")
    for col,r in enumerate(read(folder/"exchange.json")[:2]):
        rows = {"v33":dict(source=r["reference"]), "swap at 20.44 s":r}
        for (label,row), color in zip(rows.items(),("#316988","#a65224"),strict=True):
            trace = decisions(row)
            times = np.array([s["time_s"] for s in trace])
            intents = np.array([s["intent"][0] for s in trace])
            use = (times>=19.8) & (times<24.35)
            axes[0,col].step(times[use],intents[use],where="post",label=label,color=color)
            with np.load(row["source"]) as data:
                xy = data["pose"][data["time"]+DT>=20.44,:2]
                axes[1,col].plot(*xy.T,color=color)
                if not read(Path(row["source"]).with_suffix(".json"))["safe_completed"]:
                    axes[1,col].scatter(*xy[-1],marker="x",color=color,zorder=3)
        axes[0,col].axvline(20.44,ls=":",color=".4")
        axes[0,col].axvline(22.2,ls="--",color=".4",label="Mover restarts")
        axes[0,col].set(title=f"Environment seed {r['seed']}",xlabel="Time (s)",ylabel="Held intention",ylim=(-2.35,1.7))
        axes[0,col].legend(fontsize=8)
        wall = next(o for o in read(Path(r["source"]).with_suffix(".json"))["spec"]["objects"] if o["name"]=="wall_5")
        x,y = wall["center"]
        dx,dy = wall["half_size"]
        axes[1,col].add_patch(Rectangle((x-dx,y-dy),2*dx,2*dy,color=".7"))
        axes[1,col].text(x,y+.55,"Wall 5",ha="center",fontsize=8,rotation=90)
        axes[1,col].set(xlim=(13.2,16.65),ylim=(-1.,.85),xlabel="Course x (m)",ylabel="Body center y (m)")
        axes[1,col].set_aspect("equal",adjustable="box")
    plt.savefig(target,dpi=150)
    plt.close()


def fresh_diagnostics(data):
    result = {}
    for k in ("restart_left","longer_wall_left"):
        row = data["confirm_mixed"]["v34"][k]
        samples = []
        trace = decisions(row)
        with np.load(row["source"]) as path:
            for t in (20.44,21.54,22.24,22.94,23.54):
                step = min(trace,key=lambda s:abs(s["time_s"]-t))
                i = np.argmin(abs(path["time"]+DT-t))
                actor = step["evaluation_object_names"].index("restart_3")
                samples.append(dict(t=t, body_pose=path["pose"][i].tolist(), held=step["intent"][0],
                    command=step["command"], crossing_response=step["passage_activity"][actor]))
        result[k] = dict(samples=samples,contact=row["contact"],safe=row["safe"])
    static = data["confirm_static"]
    result["static_paths"] = {k:{label:pair_paths(row,static[label][k]) for label in ("v33","v21")}
                              for k,row in static["v34"].items()}
    static_pair = dict(v34=static["v34"]["four_walls"], global_limit=data["compare_global"]["global"]["four_walls"])
    result["four_wall_passages"] = {k:read(Path(row["source"]).with_suffix(".json"))["true_object_passages"]
                                    for k,row in static_pair.items()}
    result["four_wall_global_comparison"] = pair_paths(static_pair["v34"],static_pair["global_limit"])
    return result


def report(folder, output):
    torch.set_num_threads(1)
    data = {name:read(folder/(name+".json")) for name in ("exchange","fit","screen","flanks_full","matched_flanks",
        "surface_fit","surface_full","matched_surface","freeze","confirm_mixed","confirm_static","global_static",
        "global_full","compare_global","transfer")}
    archive = read(ARCHIVE)
    panel = data["surface_full"]["episodes"]
    checkpoint = data["freeze"]["checkpoint"]
    plan = data["freeze"]
    rates = {g:{m:dict(passed=sum(r["safe"] for r in rows.values()), total=len(rows),
                       failed=[k for k,r in rows.items() if not r["safe"]])
                for m,rows in data["confirm_"+g].items()} for g in ("mixed","static")}
    old = {**archive["selection"]["episodes"], **archive["confirm_mixed"]["v33"],
           **{"new_"+k:v for k,v in archive["confirm_static"]["v33"].items()}}
    static = {}
    for key in ("four_walls","eight_walls","four_walls_118201","new_four_walls","new_eight_walls_right"):
        # Archived raw v33 paths may only exist on the original run machine.
        ref = Path(old[key]["source"].replace("\\","/"))
        static[key] = dict(parent_time_s=old[key]["time_s"], candidate_time_s=panel[key]["time_s"])
        if ref.exists():
            static[key].update(pair_paths(panel[key],dict(old[key],source=str(ref))))
    cases = {k:panel[k] for k in ("restart_left","restart_118202","new_four_walls","crossing_a")}
    for key,row in data["confirm_mixed"]["v34"].items():
        if not row["safe"]:
            cases["fresh_"+key] = row
    cases.update(fresh_four_walls=data["confirm_static"]["v34"]["four_walls"],
                 global_four_walls=data["compare_global"]["global"]["four_walls"],
                 surface_phase_right=panel["new_phase_right"],
                 global_phase_right=data["global_full"]["episodes"]["new_phase_right"])
    replay = export_decisions(output.with_name(output.stem+"_replay.npz"),cases,
        torch.load(checkpoint,map_location="cpu",weights_only=True),verification_case="restart_left",
        extra_fields=("intent","intent_target","intent_refresh","flank_activity","held_intent_change","passage_activity"))
    replay["verified_commands"] = replay.pop("verified_early_restart_commands")
    replay["verification_case"] = "restart_left"
    for key,info in replay["cases"].items():
        info["checkpoint"] = (Path(checkpoint).with_name("global.pt").as_posix() if key.startswith("global_")
                              else checkpoint)
    plot_path = output.with_name(output.stem+"_exchange.png")
    plot_exchange(folder,plot_path)
    counts = dict(exchanges=len(data["exchange"]), screen=sum(map(len,data["screen"].values())),
        flanks_guards=len(data["flanks_full"]["episodes"])-len(data["screen"]["flanks"]),
        global_static=len(data["global_static"]["global"]), surface_guards=len(panel),
        global_guards=len(data["global_full"]["episodes"])-len(data["global_static"]["global"])-len(data["screen"]["global"]),
        post_hoc_global=len(data["compare_global"]["global"]),
        post_confirmation_transfers=len(data["transfer"]),
        matched=len(data["matched_flanks"])+len(data["matched_surface"]),
        frozen_mixed=sum(map(len,data["confirm_mixed"].values())),frozen_static=sum(map(len,data["confirm_static"].values())))
    video = folder/"video/restart_120203.json"
    save_json(output,dict(checkpoint=plan["checkpoint"],development_static=static, fresh=rates,
        video=read(video) if video.exists() else None,
        fresh_geometry=fresh_diagnostics(data),
        episode_counts=counts,new_physical_episodes=sum(counts.values()),mppi_episodes=0,
        replay=replay, figure=plot_path.as_posix(), **data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("report","video"))
    parser.add_argument("--folder",type=Path,default=RUN)
    parser.add_argument("--output",type=Path,default=EVIDENCE/"passage_intent_01.json")
    parser.add_argument("--font",type=Path,default=Path("C:/Windows/Fonts/msyh.ttc"))
    args = parser.parse_args()
    if args.stage=="video":
        movie(args.folder,args.font)
    else:
        report(args.folder,args.output)
