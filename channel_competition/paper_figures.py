"""Render the paper figures from measured JSON summaries and closed-loop traces."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon
import numpy as np

from channel_competition.paper_worlds import FAMILIES
from common.go2.geometry import rectangle


LABEL = {
    "flynav_core": "FlyNavCore", "flynav_core_s101": "FlyNavCore", "v38_full": "v38",
    "v37": "v37", "gru_matched": "GRU matched", "gru_large": "GRU large",
    "astar_dynamic_mppi": "A* + MPPI 384", "astar_dynamic_mppi_64": "A* + MPPI 64",
    "astar_dwa": "A* + DWA", "apf": "APF", "core_global_clamp": "Global clamp",
    "core_veto_yield": "Vetoing yield write", "core_no_yield_memory": "No yield memory",
    "core_unit_population": "Unit population", "core_single_timescale": "Single timescale",
    "core_fixed_release": "Fixed release 0.24", "flynav_core_u4_s101": "4 units",
    "flynav_core_u16_s101": "16 units",
}
FAMILY_LABEL = ("Static\nclutter", "Competing\nwalls", "Dynamic\ncrossing", "Return and\nrear", "Dense\nmixed")
COLOR = {
    "flynav_core": "#05766f", "flynav_core_s101": "#05766f", "v38_full": "#5e9b94",
    "v37": "#656d7a", "gru_matched": "#9e4a91", "gru_large": "#c484b4",
    "astar_dynamic_mppi": "#2a5fa1", "astar_dynamic_mppi_64": "#78a6d3",
    "astar_dwa": "#db9b24", "apf": "#995f3c", "core_global_clamp": "#ca5441",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(fig, path):
    for extension in (".png", ".pdf", ".svg"):
        fig.savefig(path.with_suffix(extension), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def errors(row):
    low, high = row["wilson95"]
    value = row["rate"]
    return [[100 * max(0.0, value - low)], [100 * max(0.0, high - value)]]


def pareto(table, output):
    fig, ax = plt.subplots(figsize=(8.0, 5.0), layout="constrained")
    points = sorted(table["methods"].items(), key=lambda item: item[1]["mean_decision_ms"])
    best, envelope = -1.0, []
    for method, row in points:
        x, result = row["mean_decision_ms"], row["safe_pass"]
        y = 100 * result["rate"]
        if y > best:
            best = y
            envelope.append((x, y))
        ax.errorbar(x, y, yerr=errors(result), fmt="none", ecolor=COLOR[method], alpha=0.6, capsize=2)
        ax.scatter(x, y, s=45 + 9 * np.log2(1 + row["params"]), color=COLOR[method], label=LABEL[method],
                   edgecolor="white", linewidth=0.8, zorder=3)
    if len(envelope) > 1:
        ax.plot(*zip(*envelope), color="#839496", linestyle="--", linewidth=1.1, zorder=1)
    ax.set(xscale="log", ylim=(-3, 103), xlabel="Mean CPU decision latency (ms)",
           ylabel="Held-out safe passage (%)")
    ax.legend(ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    ax.text(0.98, 0.03, "Marker area encodes log parameter count", transform=ax.transAxes,
            ha="right", fontsize=8, color="#535e65")
    save(fig, output / "fig_pareto_main")


def families(table, ablations, output):
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    selected = ("flynav_core", "astar_dynamic_mppi", "gru_matched", "v37", "core_global_clamp", "astar_dwa")
    values = table["methods"] | ablations["methods"]
    centers = np.arange(len(FAMILIES))
    for i, method in enumerate(selected):
        x = centers + (i - 2.5) * 0.142
        rows = [values[method]["by_family"][f]["safe_pass"] for f in FAMILIES]
        ax.bar(x, [100 * v["rate"] for v in rows], 0.13, yerr=np.concatenate([errors(v) for v in rows], axis=1),
               capsize=1.8, color=COLOR[method], label=LABEL[method],
               error_kw=dict(lw=0.8, ecolor="#36454f"), zorder=2)
    ax.set(xticks=centers, xticklabels=FAMILY_LABEL, ylabel="Safe passage (%)", ylim=(0, 106))
    ax.legend(ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    save(fig, output / "fig_family_breakdown")


def sample_efficiency(curves, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1), layout="constrained", sharex=True, sharey=True)
    for method in ("flynav_core", "gru_matched", "gru_large"):
        rows = [v for v in curves["rows"] if v["method"] == method]
        updates = sorted({v["environment_steps"] for v in rows})
        for ax, field, y_label in zip(axes, ("pass_rate", "contact_rate"), ("Safe passage (%)", "Contacts (%)")):
            values = [np.array([100 * v[field] for v in rows if v["environment_steps"] == x]) for x in updates]
            means = [v.mean() for v in values]
            deviation = np.array([v.std(ddof=1) if len(v) > 1 else 0.0 for v in values])
            x = np.asarray(updates) / 1000
            ax.plot(x, means, label=LABEL[method], color=COLOR[method], linewidth=1.8)
            ax.fill_between(x, np.maximum(0, means - deviation), np.minimum(100, means + deviation),
                            color=COLOR[method], alpha=0.16, linewidth=0)
            ax.set(xlabel="Environment transitions (thousands)", ylabel=y_label, ylim=(0, 102))
    stage = curves["schedule"]["batch"] * curves["schedule"]["steps"] * curves["schedule"]["rounds"] / 1000
    for ax in axes:
        for i in range(1, 4):
            ax.axvline(i * stage, color="#9ba5aa", linestyle=":", linewidth=0.9)
    axes[0].legend(loc="best", frameon=False, fontsize=8)
    save(fig, output / "fig_sample_efficiency")


def ablation_matrix(table, output):
    records = table["methods"]
    names = [name for name in records if name != "flynav_core_s101"]
    ref = records["flynav_core_s101"]["by_family"]
    delta = np.array([[100 * (records[name]["by_family"][f]["safe_pass"]["rate"] - ref[f]["safe_pass"]["rate"])
                       for f in FAMILIES] for name in names])
    limit = max(5, abs(delta).max())
    fig, ax = plt.subplots(figsize=(8.0, 4.5), layout="constrained")
    heat = ax.imshow(delta, cmap="RdBu", norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="auto")
    fig.colorbar(heat, ax=ax, label="Change from full policy (percentage points)", pad=0.02)
    for (i, j), value in np.ndenumerate(delta):
        ax.text(j, i, f"{value:+.0f}" if round(value) else "0", ha="center", va="center",
                color="white" if abs(value) > 0.62 * limit else "#19252c", fontsize=9)
    ax.set(xticks=range(5), xticklabels=FAMILY_LABEL, yticks=range(len(names)),
           yticklabels=[LABEL[name] for name in names])
    ax.grid(False)
    save(fig, output / "fig_ablation_matrix")


def mechanism_panel(benchmark, manifest, output):
    episodes = {(r["preset"], r["case"]): r for r in benchmark["episodes"]}
    specs = {case["spec"]["name"]: case["spec"] for case in manifest["cases"]}
    wall_case = next((
        name for name in sorted(specs) if specs[name]["family"] == "competing_walls"
        and episodes["v37", name]["timeout"] and episodes["flynav_core_s101", name]["safe_completed"]
    ), "competing_walls_01_L")
    examples = ("returning_and_rear_01_L", "returning_and_rear_08_L")
    fig = plt.figure(figsize=(12.3, 6.5), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.03, 1.54])
    ax_path, ax_pop = left.subplots(2, 1, height_ratios=[1.02, 1.0])
    for box in specs[wall_case]["objects"]:
        ax_path.add_patch(Polygon(rectangle(box["center"], box["half_size"], box["yaw"]),
                                  color="#58666e", alpha=0.74, linewidth=0))
    for method in ("v37", "flynav_core_s101"):
        row = episodes[method, wall_case]
        with np.load(row["source"]) as data:
            x, y = data["pose"][:, :2].T
        name = LABEL[method]
        result = "pass" if row["safe_completed"] else "incomplete"
        ax_path.plot(x, y, color=COLOR[method], label=f"{name} ({result})", linewidth=1.75)
        ax_path.scatter(x[-1], y[-1], color=COLOR[method], s=17, zorder=4)
    ax_path.set(title="A  Competing walls", xlabel="Progress (m)", ylabel="Lateral position (m)", aspect="equal")
    ax_path.legend(frameon=False, fontsize=8)
    trace = read(episodes["flynav_core_s101", wall_case]["neural_trace"])
    times = np.array([t["time_s"] for t in trace])
    population = np.array([t["local_goal_population"] for t in trace])
    covariance = np.array([t["covariance_lateral"] for t in trace])
    angles = (np.arange(population.shape[1]) + 0.5) * (360 / population.shape[1]) - 180
    heat = ax_pop.pcolormesh(times, angles, population.T, shading="nearest", cmap="viridis", rasterized=True)
    left.colorbar(heat, ax=ax_pop, label="Population probability", pad=0.01)
    ax_pop.set(xlabel="Time (s)", ylabel="Body-relative column (°)")
    ax_cov = ax_pop.twinx()
    ax_cov.plot(times, np.linalg.norm(covariance, axis=-1), color="#f7f7f7", linewidth=1.25)
    ax_cov.set_ylabel(r"$\parallel\mathrm{Cov}(u)n\parallel$", color="#555")
    axes = right.subplots(3, 2, sharex="col")
    for column, (name, title) in enumerate(zip(examples, ("Oblique return", "Rear approach"))):
        axes[0, column].set_title(("B  " if column == 0 else "") + title)
        for method in ("flynav_core_s101", "core_global_clamp", "astar_dynamic_mppi"):
            row = episodes[method, name]
            with np.load(row["source"]) as data:
                t = data["time"]
                axes[0, column].plot(t, data["true_twist"][:, 0], color=COLOR[method], label=LABEL[method], lw=1.25)
                axes[1, column].plot(t, data["clearance"], color=COLOR[method], lw=1.25)
            trace = read(row["neural_trace"])
            if trace and "upstream_withdrawal" in trace[0]:
                axes[2, column].plot([v["time_s"] for v in trace], [v["upstream_withdrawal"] for v in trace],
                                     color=COLOR[method], lw=1.25)
        axes[1, column].axhline(0, color="#8b9399", linewidth=0.8)
        axes[2, column].set(xlabel="Time (s)", ylim=(-0.03, 1.04))
    for ax, label in zip(axes[:, 0], ("Forward speed (m/s)", "Clearance (m)", "Upstream withdrawal")):
        ax.set_ylabel(label)
    axes[0, 1].legend(frameon=False, fontsize=7.5, loc="best")
    save(fig, output / "fig_mechanism_symmetry_and_yield")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.17, "axes.axisbelow": True, "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    args.output.mkdir(parents=True, exist_ok=True)
    main_table = read(args.evidence / "table1_main.json")
    ablations = read(args.evidence / "table2_ablations.json")
    pareto(main_table, args.output)
    families(main_table, ablations, args.output)
    sample_efficiency(read(args.evidence / "learning_curves.json"), args.output)
    ablation_matrix(ablations, args.output)
    mechanism_panel(read(args.benchmark / "benchmark_summary.json"), read(args.benchmark / "manifest.json"), args.output)


if __name__ == "__main__":
    main()
