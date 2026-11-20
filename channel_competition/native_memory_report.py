"""Archive native memory transfers, recipient prefixes, and near/far entry decisions."""
import argparse
from pathlib import Path

import numpy as np

from channel_competition.native_memory import (
    DONOR, DT, EVIDENCE, OFFSETS, PARTS, PATHS, REPORT, RUN, STATES, WEIGHT, decision_rows, duration_jobs,
    component_jobs, order_jobs, read, read_plan, save_json, trajectory)
from channel_competition.native_memory_entry import ENTRY, PREFIXES
from channel_competition.wall_handoff_signals import trace_from

GROUPS = ("joint_-50", "joint_0", "joint_50", "population", "intent", "timeout_control",
          "ten_success", "ten_timeout", "ten_constant", "ten_backward", "ten_population", "ten_intent", "reverse")


def snapshot_differences(pack, key, tick, other, other_tick):
    i = np.searchsorted(pack[key+"_tick"], tick)
    j = np.searchsorted(pack[other+"_tick"], other_tick)
    diff = [float(np.max(np.abs(pack[f"{key}_{s}"][i]-pack[f"{other}_{s}"][j]))) for s in PARTS["joint"]]
    _, recipient = decision_rows(pack,key)
    _, donor = decision_rows(pack,other)
    pose, dpose = recipient[i-1,1:4], donor[j-1,1:4]
    angle = pose[2] - dpose[2]
    return dict(state_max_abs=diff, position_gap_m=float(np.linalg.norm(pose[:2]-dpose[:2])),
                heading_gap_deg=float(abs(np.degrees(np.arctan2(np.sin(angle),np.cos(angle))))))


def donor_decisions(plan):
    source = plan["cases"][DONOR]["native"]["source"]
    if not Path(source).with_suffix(".json").is_file():
        return read(REPORT)["donor_decisions"]
    rows = []
    pivot = plan["donor_tick"]
    with np.load(STATES) as pack:
        ticks, prestates = pack[DONOR+"_tick"], pack[DONOR+"_3"].ravel()
        for d in trace_from(source):
            tick = round(d["time_s"]/DT)
            if not pivot-150 <= tick < pivot+50:
                continue
            i = np.searchsorted(ticks,tick)
            row = {k:float(np.asarray(d[k]).item()) for k in ("intent","intent_refresh","intent_mean","intent_target","intent_update")}
            np.testing.assert_allclose(row["intent"],prestates[i+1],atol=1e-6,rtol=0)
            rows.append(dict(tick=tick, pre_intent=float(prestates[i]), command=d["command"], **row))
    return rows


def plot(plan, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 4.8), width_ratios=(1,2.6), layout="constrained")
    with np.load(STATES) as pack:
        for i, k in enumerate(plan["matches"]):
            path = pack[k+"_path"][::5]
            ax.plot(path[:,0]*DT, path[:,1], color="#a3a6a8", lw=.8, alpha=.7, label="Eight timeouts" if i == 0 else None)
        path = pack[DONOR+"_path"][::5]
        ax.plot(path[:,0]*DT, path[:,1], color="#216875", lw=2, label="Native success")
        tick = plan["donor_tick"]
        pose = pack[DONOR+"_path"]
        y = pose[np.searchsorted(pose[:,0],tick)-1,1]
        ax.scatter([tick*DT], [y], color="#a74520", zorder=3, label="First opening alignment")
    ax.axhline(plan["cases"][DONOR]["spec"]["objects"][0]["center"][0], color="#34383a",ls=":",lw=1)
    ax.set(xlabel="Time (s)", ylabel="Robot centre x (m)", ylim=(1.9,4.5), title="Native approaches on the same map")
    ax.legend(loc="upper left",fontsize=8)
    keys=list(plan["matches"])
    data=np.array([[rows[k+"_"+g]["safe"] for g in GROUPS] for k in keys],int)
    bx.imshow(data, vmin=0,vmax=1,aspect="auto",cmap=ListedColormap(["#efe9e2","#207577"]))
    for (i,j),v in np.ndenumerate(data):
        bx.text(j,i,"Pass" if v else "Fail",ha="center",va="center",color="white" if v else "#64574c",fontsize=8)
    bx.set(yticks=range(len(keys)),yticklabels=keys,xticks=range(len(GROUPS)),
           xticklabels=("Joint\n-1 s","Joint\nmatch","Joint\n+1 s","Pop.\nonly","Intent\nonly",
                        "Timeout\ndonor","10 steps\nsuccess","10 steps\ntimeout","10 steps\nconstant",
                        "10 steps\nbackward","10 steps\npop.","10 steps\nintent","Into\nsuccess"),
           title="Safe four-wall passage after the state exchange")
    bx.tick_params(axis="x",labelsize=8)
    fig.savefig(EVIDENCE/"native_memory_01.png",dpi=150)
    plt.close(fig)


def verify(plan, entry, second, paths):
    jobs = {**plan["jobs"], **duration_jobs(plan), **order_jobs(plan), **component_jobs(plan), **second["jobs"]}
    with np.load(STATES) as states, np.load(PREFIXES) as original:
        for k in plan["matches"]:
            ref = states[k+"_path"]
            np.testing.assert_array_equal(paths["extended_"+k][:len(ref)], ref)
            until = plan["matches"][k]["target_tick"] + 5
            for single, series in (("joint_0","ten_success"), ("joint_0","ten_constant"), ("timeout_control","ten_timeout"),
                                   ("population","ten_population"), ("intent","ten_intent")):
                x, y = paths[k+"_"+single], paths[k+"_"+series]
                np.testing.assert_array_equal(x[x[:,0]<until],y[y[:,0]<until])
        for name,j in jobs.items():
            ref = states[j["recipient"]+"_path"]
            p = paths[name]
            t = j["target_tick"]
            np.testing.assert_array_equal(p[p[:,0]<t],ref[ref[:,0]<t])
            if name.endswith("_self"):
                np.testing.assert_array_equal(p,ref)
        for name,j in entry["jobs"].items():
            p = paths["entry_"+name]
            ref = original[name+"_physics"]
            t = j["tick"]
            np.testing.assert_array_equal(p[p[:,0]<t,:6], ref[ref[:,0]<t])
            expected = entry["details"][name if name.endswith("_B") else j["donor"]][name]["joint"]
            np.testing.assert_allclose(p[np.searchsorted(p[:,0],t),4:6], expected,atol=1e-5,rtol=0)


def report():
    plan = read_plan()
    native = read(RUN / "native.json")
    rows = {**read(RUN/"branches.json"), **read(RUN/"duration.json"), **read(RUN/"order.json"), **read(RUN/"components.json")}
    entry = read(RUN/"entry.json")
    extended = read(RUN/"extended.json")
    second = read(RUN/"second_source.json")
    jobs = {**plan["jobs"],**duration_jobs(plan),**order_jobs(plan),**component_jobs(plan)}
    if rows.keys() != jobs.keys():
        raise ValueError("Missing native memory branches")
    paths = {k:trajectory(r) for k,r in rows.items()}
    paths.update({k:trajectory(r) for k,r in second["branches"].items()})
    paths.update({"entry_"+k:trajectory(r) for k,r in entry["branches"].items()})
    paths.update({"extended_"+k:trajectory(r) for k,r in extended.items()})
    verify(plan,entry,second,paths)
    np.savez_compressed(PATHS,**paths)
    differences = {}
    intention = {}
    with np.load(STATES) as pack:
        anchors = {k:m["target_tick"] for k,m in plan["matches"].items()}
        anchors[DONOR] = plan["donor_tick"]
        for k,tick in anchors.items():
            times, values = pack[k+"_tick"], pack[k+"_3"].ravel()
            i = np.searchsorted(times,tick)
            last_different_sign = np.flatnonzero(np.sign(values[:i]) != np.sign(values[i]))
            start = int(last_different_sign[-1]+1) if len(last_different_sign) else 0
            intention[k] = dict(prestate_at_alignment=values[i:i+10].tolist(), current_sign_from_tick=int(times[start]),
                                negative_decisions=int((values<0).sum()), decisions=len(times))
        for k,m in plan["matches"].items():
            differences[k] = {str(off):snapshot_differences(pack,k,m["target_tick"]+off,DONOR,m["donor_tick"]+off)
                              for off in OFFSETS}
            differences[k]["control"] = snapshot_differences(pack,k,m["target_tick"],m["control"],m["control_tick"])
        for name,j in second["jobs"].items():
            second.setdefault("pose_and_state_difference",{})[name] = snapshot_differences(
                pack,j["recipient"],j["target_tick"],j["donor"],j["donor_tick"])
            t = np.searchsorted(pack[j["donor"]+"_tick"],j["donor_tick"])
            second["donor_intent_sequence"] = pack[j["donor"]+"_3"][t:t+10].ravel().tolist()
    summary = {}
    for mode in GROUPS:
        trial = [rows[k+"_"+mode] for k in plan["matches"]]
        summary[mode] = dict(safe=sum(r["safe"] for r in trial), two_walls=sum(r["two_walls_s"] is not None for r in trial),
                             contacts=sum(bool(r["contact"]) for r in trial), n=len(trial))
    all_rows = [*native.values(),*rows.values(),*entry["branches"].values(),*extended.values(),*second["branches"].values()]
    plot(plan,rows)
    save_json(REPORT,dict(checkpoint=WEIGHT.as_posix(),gradient_updates=0,physical_episodes=len(all_rows),
        native_matching_repeats=len(native),same_map_branches=len(rows),early_entry_branches=len(entry["branches"]),
        contact_episodes=sum(bool(r["contact"]) for r in all_rows),boundary_episodes=sum(r["boundary"] for r in all_rows),
        tilt_episodes=sum(r["tilt"] for r in all_rows),plan=plan,baselines=native,branches=rows,groups=summary,
        matched_differences=differences,matched_intent=intention,donor_decisions=donor_decisions(plan),
        entry=entry,extended_native=extended,second_source=second,
        extension_deadline_s=180.,states=STATES.as_posix(),paths=PATHS.as_posix(),
        entry_states=ENTRY.as_posix(),path_columns=["tick_20ms","post_step_x_m","post_step_y_m","yaw_rad",
                                                   "forward_command_mps","turn_command_radps","measured_forward_mps","measured_turn_radps"],
        design="Frozen v37 on the same B map and negative mirror in nine previously seen seeds. One native success "
               "first aligns with the second-wall opening after reaching wall one. Each timeout is matched by least "
               "mean-square footprint corner displacement before the donor's remaining passage time would exceed "
               "the recipient deadline. No actions, sensor readings, RNG, object states or physical variables are "
               "copied. Only the first four recurrent states, or their subsets, are exchanged before native action "
               "generation. Other-timeout control selects the closest distinct failing donor to the same recipient. "
               "Reciprocal branches all reuse the same successful run. The ten-decision series writes ten consecutive "
               "donor prestates while keeping native sensory and action feedback. Timing controls repeat the first "
               "successful prestate ten times or reverse the order of the same ten prestates. Early entry pairs use truly different "
               "rear map limits, aligned by clock at the first opposite signed forward commands beyond 0.04 m/s. "
               "Only the offline factorial replay changes the rear observation."))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-archive",action="store_true")
    args=parser.parse_args()
    if args.verify_archive:
        r=read(REPORT)
        with np.load(PATHS) as paths:
            verify(r["plan"],r["entry"],r["second_source"],paths)
        print("Verified the archived recipient prefixes, native self-transfers and first entry actions.")
    else:
        report()
