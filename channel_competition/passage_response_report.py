"""Archive the Go2 passage experiments and reconstruct body-field failures from recorded observations."""
import argparse
from pathlib import Path

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_attribution import compare_prefix
from channel_competition.encounter_learning import read
from channel_competition.object_motion_report import export_decisions, pair_paths
from channel_competition.passage_response_learning import RUN, decisions, model_files
from channel_competition.retention_learning import EVIDENCE
from common.experiment import save_json


def wall_fields(rows, model):
    results = {}
    for key, row in rows.items():
        steps = decisions(row)
        old_ranges = np.asarray([s["local_body_field"][0] for s in steps])
        saturated = (old_ranges == 0.).all(-1)
        # Select the consecutive all-zero decisions leading into the first real contact.
        end = len(steps)
        if not saturated[-1]:
            raise ValueError(f"No terminal all-zero interval on {key}")
        start = int(np.flatnonzero(~saturated)[-1]) + 1 if (~saturated).any() else 0
        last = steps[-1]
        ego, boxes = torch.tensor([last["observation"]]), torch.tensor([last["objects"]])[..., :12]
        corrected = model.body_field(ego, boxes)[0, 0].numpy()
        results[key] = dict(source=row["source"], contact=row["contact"][0], decisions=end-start,
            first_s=steps[start]["time_s"], last_s=last["time_s"],
            raw_surface_m=(5.*np.asarray(last["directional_field"][0])).tolist(),
            v31_body_m=(5.*old_ranges[-1]).tolist(), corrected_same_input_m=(5.*corrected).tolist())
    return results


def plot_fields(fields, angles, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, (key, row) in zip(axes, fields.items(), strict=True):
        ax.plot(angles, row["raw_surface_m"], label="Measured surfaces", color="#355982")
        ax.plot(angles, row["corrected_same_input_m"], label="Directional body field", color="#16816e")
        ax.plot(angles, row["v31_body_m"], label="v31 body field", color="#b64c28", linestyle="--", lw=2)
        ax.set(title=f"Seed {key}  |  {row['last_s']:.2f} s", xlabel="Bearing in the body frame (degrees)",
               xlim=(-180,180), ylim=(-.15,5.2), xticks=[-180,-90,0,90,180])
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Encoded range (m)")
    axes[0].legend(loc="upper left", framealpha=.9, fontsize=8)
    fig.savefig(output, dpi=155)
    plt.close(fig)


@torch.no_grad()
def report(folder, output):
    torch.set_num_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    selection = read(folder/"selection.json")
    fit = read(folder/"fit.json")
    single = read(folder/"screen.json")
    switches = read(folder/"switches.json")
    matched = read(folder/"matched_opponent_fit.json")
    confirm = read(folder/"confirmation.json")
    before = selection["candidate"]
    hard = read(folder/"contact_selection.json")
    soft = read(folder/"margin_screen.json")["v32"]
    body = model_from_checkpoint(torch.load(model_files(folder)/"contact_direction.pt", map_location="cpu", weights_only=True))
    fields = wall_fields({"117004":before["crossing_wall"], "119203":confirm["v31"]["crossing_a"]}, body)
    angles = torch.rad2deg(torch.atan2(body.directions[:,1], body.directions[:,0])).tolist()
    figure = output.with_name(output.stem+"_wall.png")
    plot_fields(fields, angles, figure)
    samples = {"restart_100122":before["restart_100122"], "crossing_118203":before["crossing_118203"],
               "wall_117004":before["crossing_wall"], "wall_119203":confirm["v31"]["crossing_a"]}
    payload = torch.load(selection["checkpoint"], map_location="cpu", weights_only=True)
    replay = export_decisions(output.with_name(output.stem+"_replay.npz"), samples, payload,
        verification_case="restart_100122", extra_fields=("pace_native_forward", "crossing_recruitment",
        "passage_activity", "passage_shortfall_m", "passage_normal_y"))
    comparison = pair_paths(before["restart_100122"], single["coupled"]["restart_100122"])
    prefix = compare_prefix(before["restart_100122"], single["coupled"]["restart_100122"],
                            comparison["first_command_difference_s"])
    prefixes = {}
    for key in selection["rescued"]:
        t = selection["trajectories"][key]["first_command_difference_s"]
        prefixes[key] = compare_prefix(before[key], selection["parent"][key], t)
    counts = dict(network_switches=len(switches), single_and_coupled_gains=sum(map(len,single.values())),
        fitted_screen=len(read(folder/"fit_screen.json")["opponent_fit"]),
        v31_guards=len(read(folder/"guards_opponent_fit.json")["opponent_fit"]), matched_late=len(matched),
        frozen_confirmation=sum(map(len,confirm.values())), wall_screen=len(read(folder/"contact_screen.json")["v32"]),
        wall_additional_physics=len(hard["new_guard_episodes"]), uncertainty_refinement=len(soft))
    save_json(output, dict(selected_checkpoint=selection["checkpoint"], selection=selection, gain_screen=single,
        gain_screen_protocol=read(folder/"screen_plan.json"), training=fit, fitted_vs_coupled_prefix=prefix,
        rescued_prefixes=prefixes, switches=switches, late_v30_to_v31=matched, confirmation=confirm,
        confirmation_before_unblinding=read(folder/"confirmation_plan.json"), directional_wall_readout=hard,
        wall_screen_protocol=read(folder/"contact_plan.json"), uncertainty_protocol=read(folder/"margin_plan.json"),
        uncertainty_screen=soft, wall_observations=fields, bearings_degrees=angles, figure=figure.as_posix(),
        replay=replay, video=read(folder/"video/restart_100122.json") if (folder/"video/restart_100122.json").exists() else None,
        new_physical_episodes=counts, total_new_physical_episodes=sum(counts.values()), mppi_episodes=0,
        scope="All legged Go2 simulation. The six v31 confirmation conditions use four new paired random streams. "
              "The v32 screen then used the observed v31 wall loss, so those conditions are development for v32. "
              "Keep v31 as a research candidate. The hard-direction challenger trades one safe case for a different one."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=EVIDENCE/"passage_response_01.json")
    args = parser.parse_args()
    report(args.folder, args.output)
