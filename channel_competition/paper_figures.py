"""Render the paper figures from measured JSON summaries and closed-loop traces."""

import argparse
import io
import json
from pathlib import Path
import re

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
    "core_unit_population": "Unit population", "core_no_intent": "No intent memory", "core_single_timescale": "Single timescale",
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
    for extension in (".png", ".pdf"):
        fig.savefig(path.with_suffix(extension), dpi=300, bbox_inches="tight", facecolor="white")
    svg = io.StringIO()
    fig.savefig(svg, format="svg", dpi=300, bbox_inches="tight", facecolor="white")
    content = svg.getvalue()
    ids = {key: f"element_{i}" for i, key in enumerate(re.findall(r'\bid="([^"]+)"', content))}
    content = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{ids[m[1]]}"', content)
    content = re.sub(r'url\(#([\w.:-]+)\)', lambda m: f'url(#{ids[m[1]]})', content)
    content = re.sub(r'href="#([^"]+)"', lambda m: f'href="#{ids[m[1]]}"', content)
    path.with_suffix(".svg").write_text(content, encoding="utf-8")
    plt.close(fig)


def errors(row):
    low, high = row["wilson95"]
    value = row["rate"]
    return [[100 * max(0.0, value - low)], [100 * max(0.0, high - value)]]


def pareto(table, output, *, scope=None, filename="fig_pareto_main"):
    fig, ax = plt.subplots(figsize=(8.0, 5.0), layout="constrained")
    if scope:
        fig.suptitle(scope)
    if not table["methods"]:
        raise ValueError("The formal Pareto figure requires measured Held-Out outcomes for this round")
    points = sorted(table["methods"].items(), key=lambda item: item[1]["mean_decision_ms"])
    best, envelope = -1.0, []
    for method, row in points:
        x, result = row["mean_decision_ms"], row["safe_pass"]
        y = 100 * result["rate"]
        if y > best:
            best = y
            envelope.append((x, y))
        ax.errorbar(x, y, yerr=errors(result), fmt="none", ecolor=COLOR[method], alpha=0.6, capsize=2)
        matched = method == "gru_matched"
        ax.scatter(x, y, s=45 + 9 * np.log2(1 + row["params"]), label=LABEL[method],
                   marker="s" if matched else "o", facecolor="none" if matched else COLOR[method],
                   edgecolor=COLOR[method] if matched else "white", linewidth=1.0, zorder=4 if matched else 3)
    if "serial_cpu_latency" in table:
        eager = table["serial_cpu_latency"]["methods"]["flynav_core_eager"]["mean_ms"]
        ax.axvline(eager, linewidth=0.85, linestyle=":", color=COLOR["flynav_core"],
                   label="FlyNavCore eager latency only", zorder=1)
    if len(envelope) > 1:
        ax.plot(*zip(*envelope), color="#839496", linestyle="--", linewidth=1.1, zorder=1)
    ax.set(xscale="log", ylim=(-3, 103), xlabel="Mean CPU decision latency (ms)",
           ylabel="Safe passage (%)" if scope else "Held-out safe passage (%)")
    ax.legend(ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    ax.text(0.98, 0.03, "Marker area encodes log parameter count", transform=ax.transAxes,
            ha="right", fontsize=8, color="#535e65")
    save(fig, output / filename)


def families(table, ablations, output, *, scope=None, filename="fig_family_breakdown"):
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    if scope:
        fig.suptitle(scope)
    selected = ("flynav_core", "astar_dynamic_mppi", "gru_matched", "v37", "core_global_clamp", "astar_dwa")
    values = table["methods"] | ablations["methods"]
    centers = np.arange(len(FAMILIES))
    for i, method in enumerate(selected):
        x = centers + (i - 2.5) * 0.142
        rows = [values[method]["by_family"][f]["safe_pass"] for f in FAMILIES]
        ax.bar(x, [100 * v["rate"] for v in rows], 0.13, yerr=np.concatenate([errors(v) for v in rows], axis=1),
               capsize=1.8, color=COLOR[method], label=LABEL[method],
               error_kw=dict(lw=0.8, ecolor="#36454f"), zorder=2)
        zero = [j for j, v in enumerate(rows) if v["count"] == 0]
        ax.scatter(x[zero], np.zeros(len(zero)), marker="_", color=COLOR[method], s=60, clip_on=False, zorder=3)
    ax.set(xticks=centers, xticklabels=FAMILY_LABEL, ylabel="Safe passage (%)", ylim=(0, 106))
    ax.legend(ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    save(fig, output / filename)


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
            style = {"gru_matched": "--", "gru_large": ":"}.get(method, "-")
            ax.plot(x, means, linestyle=style, label=LABEL[method], color=COLOR[method], linewidth=1.8)
            ax.fill_between(x, np.maximum(0, means - deviation), np.minimum(100, means + deviation),
                            color=COLOR[method], alpha=0.16, linewidth=0)
            ax.set(xlabel="Environment transitions (thousands)", ylabel=y_label, ylim=(-3, 102))
    controls = [row for row in curves["rows"] if row["method"] in ("gru_matched","gru_large")]
    if controls and all(row["passed"] == 0 for row in controls):
        axes[0].text(0.02, 0.075, f"Both GRUs 0/{controls[0]['n']}", transform=axes[0].transAxes,
                     color="#82447b", fontsize=8)
    stage = curves["schedule"]["batch"] * curves["schedule"]["steps"] * curves["schedule"]["rounds"] / 1000
    for ax in axes:
        for i in range(1, int(max(r["environment_steps"] for r in curves["rows"]) / (stage*1000))):
            ax.axvline(i * stage, color="#9ba5aa", linestyle=":", linewidth=0.9)
    if "continuation" in curves:
        boundary = curves["continuation"]["parent_environment_steps"] / 1000
        for ax in axes:
            ax.axvline(boundary, color="#58666e", linewidth=1.2, linestyle="--")
        axes[0].text(boundary, 100, " Additional PPO", ha="left", va="top", color="#43525c", fontsize=8)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    seeds = sorted({r["seed"] for r in curves["rows"]})
    validation = "Tensor-proxy validation" if "physical_validation40" in curves else "Fixed validation set"
    seed_label = f"Training seed {seeds[0]}" if len(seeds) == 1 else f"{len(seeds)} training seeds"
    fig.suptitle(f"{validation} | {curves['rows'][0]['n']} layouts | {seed_label}")
    save(fig, output / "fig_sample_efficiency")


def ablation_matrix(table, output, *, scope=None, filename="fig_ablation_matrix"):
    records = table["methods"]
    names = [name for name in records if name != "flynav_core_s101"]
    ref = records["flynav_core_s101"]["by_family"]
    delta = np.array([[100 * (records[name]["by_family"][f]["safe_pass"]["rate"] - ref[f]["safe_pass"]["rate"])
                       for f in FAMILIES] for name in names])
    limit = max(5, abs(delta).max())
    fig, ax = plt.subplots(figsize=(8.0, 4.5), layout="constrained")
    if scope:
        fig.suptitle(scope)
    heat = ax.imshow(delta, cmap="RdBu", norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="auto")
    fig.colorbar(heat, ax=ax, label="Change from full policy (percentage points)", pad=0.02)
    for (i, j), value in np.ndenumerate(delta):
        ax.text(j, i, f"{value:+.0f}" if round(value) else "0", ha="center", va="center",
                color="white" if abs(value) > 0.62 * limit else "#19252c", fontsize=9)
    ax.set(xticks=range(5), xticklabels=FAMILY_LABEL, yticks=range(len(names)),
           yticklabels=[LABEL[name] for name in names])
    ax.grid(False)
    save(fig, output / filename)


def mechanism_examples(episodes, specs):
    core, clamp, planner = "flynav_core_s101", "core_global_clamp", "astar_dynamic_mppi"
    found = dict(arc=[], rear=[])
    def contact(row, actor, after=0.0):
        return row["collision"] and any(actor in event["pair"] and event["geometry_time_s"] >= after
                                        for event in row["contact_events"])
    for case, spec in sorted(specs.items()):
        pattern = spec["pattern"]
        if pattern not in found or not episodes[core, case]["safe_completed"]:
            continue
        if pattern == "arc":
            motion = next(b["motion"] for b in spec["objects"] if b["name"] == "arc")
            turn = motion["times"][int(np.argmax(abs(np.asarray(motion["offsets"])[:, 1])))]
            baseline = next((m for m in (planner, "v37") if contact(episodes[m, case], "arc", turn)), None)
            rich = baseline and all(any("upstream_withdrawal" in t for t in read(episodes[m, case]["neural_trace"])[:1])
                                    for m in (core, clamp))
            if rich:
                found[pattern].append(dict(case=case, baseline=baseline, encounter=[turn, motion["times"][-1]]))
            continue
        schedule = next(b["motion"]["times"] for b in spec["objects"] if b["name"] == "rear")
        measures = {}
        for method in (core, clamp):
            row = episodes[method, case]
            trace = read(row["neural_trace"])
            active = [t for t in trace if schedule[1] <= t["time_s"] <= schedule[-1]
                      and "rear" in t.get("evaluation_object_names", []) and "upstream_withdrawal_by_track" in t]
            if not active:
                break
            withdrawal = max(t["upstream_withdrawal_by_track"][t["evaluation_object_names"].index("rear")]
                             for t in active)
            with np.load(row["source"]) as data:
                times = data["time"]
                window = (times >= active[0]["time_s"]) & (times <= active[-1]["time_s"])
                if not window.any():
                    break
                velocity = float(np.median(data["true_twist"][window, 0]))
                gap = float(data["clearance"][window].min())
            measures[method] = dict(withdrawal=withdrawal, total_withdrawal=max(t["upstream_withdrawal"] for t in active),
                                    speed=velocity, clearance=gap,
                                    command=float(np.median([t["command"][0] for t in active])))
        if len(measures) == 2:
            a, b = measures[core], measures[clamp]
            crisis = b["speed"] <= 0.55*a["speed"] and b["clearance"] <= 0.20
            if (a["total_withdrawal"] <= 1e-6 and a["command"] >= 0.75 and b["withdrawal"] >= 0.35
                    and (contact(episodes[clamp, case], "rear") or crisis)):
                found[pattern].append(dict(case=case, baseline=clamp, measurements=measures,
                                           rear_contact=contact(episodes[clamp, case], "rear"),
                                           encounter=[schedule[1], schedule[-1]]))
    # Prioritize the requested planner contrast, then take the first eligible layout.
    found["arc"].sort(key=lambda entry:(entry["baseline"] != planner, entry["case"]))
    found["rear"].sort(key=lambda entry:(not entry["rear_contact"], entry["case"]))
    return found


def mechanism_panel(benchmark, manifest, output, *, scope=None, filename="fig_mechanism_symmetry_and_yield"):
    episodes = {(r["preset"], r["case"]): r for r in benchmark["episodes"]}
    specs = {case["spec"]["name"]: case["spec"] for case in manifest["cases"]}
    wall_case = next((
        name for name in sorted(specs) if specs[name]["family"] == "competing_walls"
        and episodes["v37", name]["timeout"] and episodes["flynav_core_s101", name]["safe_completed"]
    ), "competing_walls_01_L")
    candidates = mechanism_examples(episodes, specs)
    examples = [next(iter(candidates[k]), None) for k in ("arc", "rear")]
    for i, pattern in enumerate(("arc", "rear")):
        if examples[i] is None:
            name = next(n for n in sorted(specs) if specs[n]["pattern"] == pattern)
            schedule = next(b["motion"]["times"] for b in specs[name]["objects"] if b["name"] == pattern)
            examples[i] = dict(case=name, baseline="astar_dynamic_mppi" if i == 0 else "core_global_clamp",
                               encounter=[schedule[1], schedule[-1]], reference_only=True)
    selection = dict(candidates, selected=dict(zip(("arc", "rear"), examples)), scope=scope or "Held-Out")
    (output / "mechanism_cases.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    fig = plt.figure(figsize=(12.3, 6.5), layout="constrained")
    if scope:
        fig.suptitle(scope, fontsize=12)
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
        result = "pass" if row["safe_completed"] else "timeout" if row["timeout"] else "contact"
        ax_path.plot(x, y, color=COLOR[method], label=f"{name} ({result})", linewidth=1.75)
        ax_path.scatter(x[-1], y[-1], color=COLOR[method], s=17, zorder=4)
    ax_path.set(title="A  Competing walls", xlabel="Progress (m)", ylabel="Lateral position (m)", aspect="equal")
    ax_path.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=2)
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
    for column, (example, title) in enumerate(zip(examples, ("Oblique return", "Rear approach"))):
        suffix = "\nReference episode (no qualifying pair)" if example.get("reference_only") else ""
        axes[0, column].set_title(("B  " if column == 0 else "C  ") + title + suffix)
        name = example["case"]
        methods = dict.fromkeys(("flynav_core_s101", "core_global_clamp", example["baseline"], "astar_dynamic_mppi"))
        for method in methods:
            row = episodes[method, name]
            outcome = "pass" if row["safe_completed"] else "contact" if row["collision"] else "incomplete"
            with np.load(row["source"]) as data:
                t = data["time"]
                axes[0, column].plot(t, data["true_twist"][:, 0], color=COLOR[method],
                                     label=f"{LABEL[method]} ({outcome})", lw=1.25)
                axes[1, column].plot(t, data["clearance"], color=COLOR[method], lw=1.25)
                if row["contact_events"]:
                    impact = row["contact_events"][0]["geometry_time_s"]
                    axes[1, column].plot(impact, np.interp(impact, t, data["clearance"]), marker="x",
                                          ms=7, color=COLOR[method])
            trace = read(row["neural_trace"])
            if trace and "upstream_withdrawal" in trace[0]:
                axes[2, column].plot([v["time_s"] for v in trace], [v["upstream_withdrawal"] for v in trace],
                                     color=COLOR[method], lw=1.25)
        start, end = example["encounter"]
        for ax in axes[:, column]:
            ax.axvspan(start, end, alpha=0.08, color="#888888")
            ax.set_xlim(max(0, start-1.7), end+1.4)
        axes[1, column].axhline(0, color="#8b9399", linewidth=0.8)
        axes[2, column].set(xlabel="Time (s)", ylim=(-0.03, 1.04))
    for ax, label in zip(axes[:, 0], ("Forward speed (m/s)", "Footprint gap (m)\n× = physical contact", "Upstream withdrawal")):
        ax.set_ylabel(label)
    for column, ax in enumerate(axes[0]):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            axes[2, column].legend(handles, labels, frameon=False, fontsize=7, loc="upper center",
                                   bbox_to_anchor=(0.5, -0.26), ncols=2)
    save(fig, output / filename)


def development_figures(root, output):
    """Render the screening figures from the declared pilot and calibration suites."""
    table = read(root / "table1_main.json")
    probes = read(root / "table2_ablations.json")
    main = dict(methods=table["pilot24_comparators"], serial_cpu_latency=table["serial_cpu_latency"])
    ablations = dict(methods=probes["pilot24_methods"])
    scope = "Pilot24 development benchmark | training seed 101"
    pareto(main, output, scope=scope, filename="fig_pareto_pilot24")
    families(main, ablations, output, scope=scope, filename="fig_family_breakdown_pilot24")
    ablation_matrix(ablations, output, scope=scope, filename="fig_ablation_matrix_pilot24")
    sample_efficiency(read(root / "learning_curves.json"), output)
    sources = ("calibration_static", "calibration_wall_v37", "calibration_yield", "f4_calibration", "f4_rear_calibrated")
    runs, cases = {}, {}
    for folder in sources:
        manifest = read(root / folder / "manifest.json")
        for case in manifest["cases"]:
            if case["family"] in ("competing_walls", "returning_and_rear"):
                cases[case["spec"]["name"]] = case
        for row in read(root / folder / "benchmark_summary.json")["episodes"]:
            runs[row["preset"], row["case"]] = row
    mechanism_panel(dict(episodes=list(runs.values())), dict(cases=list(cases.values())), output,
                    scope="Development calibration | training seed 101", filename="fig_mechanism_development")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--development-root", type=Path, help="Render the seed-101 screening results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.17, "axes.axisbelow": True, "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    args.output.mkdir(parents=True, exist_ok=True)
    if args.development_root is not None:
        development_figures(args.development_root, args.output)
        return
    if args.evidence is None or args.benchmark is None:
        parser.error("Specify --evidence and --benchmark for the formal figures")
    main_table = read(args.evidence / "table1_main.json")
    ablations = read(args.evidence / "table2_ablations.json")
    pareto(main_table, args.output)
    families(main_table, ablations, args.output)
    sample_efficiency(read(args.evidence / "learning_curves.json"), args.output)
    ablation_matrix(ablations, args.output)
    mechanism_panel(read(args.benchmark / "benchmark_summary.json"), read(args.benchmark / "manifest.json"), args.output)


if __name__ == "__main__":
    main()
