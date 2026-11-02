"""Q2-CX H/D fixed probes and raw-state diagnostics, for actually completed groups only."""
import argparse
import json
from pathlib import Path

import numpy as np

from history_q1_analyze import fit_probe, transform, read_csv
from history_q1_run import DELAYS, write_csv, write_json
from history_q2_cx_run import CHANNELS


def rms(delta):
    scale = float(np.max(np.abs(delta))) if len(delta) else 0.0
    return float(scale * np.sqrt(np.mean((delta / scale) ** 2))) if scale else 0.0


def load_probe(path):
    with np.load(path) as values:
        return tuple(values[k].copy() for k in ("mean", "sd", "keep", "weight", "intercept"))


def figures(out, metrics, differences, configs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(5)
    labels = ["0", "0.1", "0.3", "1", "3"]
    views = [(c, "own") for c in configs if c != "L"]
    if "L" in configs:
        views.extend([("L", "O_fixed"), ("L", "own")])
    fig, axes = plt.subplots(2, len(views), figsize=(max(8, len(views) * 3.5), 7.3), squeeze=False)
    for row, group in enumerate(("H", "D")):
        all_margins = [r[k] for r in metrics if r["group"] == group
                       for k in ("signed_margin_mean", "signed_margin_min")]
        low, high = min(all_margins), max(all_margins)
        padding = max(0.05 * (high - low), 0.01)
        for col, (name, view) in enumerate(views):
            ax = axes[row, col]
            selected = [r for r in metrics if r["group"] == group and r["config"] == name and r["probe_view"] == view]
            ax.plot(x, [r["correct"] / 24 for r in selected], "s-", color="tab:blue", label="accuracy")
            ax.axhline(0.5, color="gray", linestyle=":")
            ax.set(title=f"{group}: {name}/{view}", xticks=x, xticklabels=labels, ylim=(0, 1.05),
                   xlabel="Sampled delay (model s)", ylabel="Holdout accuracy")
            other = ax.twinx()
            other.plot(x, [r["signed_margin_mean"] for r in selected], "o-", color="tab:orange", label="mean margin")
            other.plot(x, [r["signed_margin_min"] for r in selected], "--", color="tab:orange", label="min margin")
            other.set(ylim=(low - padding, high + padding), ylabel="Signed score")
            ax.grid(alpha=0.2)
            if col == 0:
                ax.legend(loc="upper right", fontsize=7)
                other.legend(loc="center right", fontsize=7)
    fig.suptitle("Q2-CX: H primary / D secondary; 24 holdout histories per time; equally spaced samples")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "cx_readability.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 11))
    style = {"O": "o-", "R1": "s--", "R2": "^--", "R3": "v--", "L": "x:"}
    for g_index, group in enumerate(("H", "D")):
        for col, channel in enumerate(CHANNELS):
            for name in configs:
                selected = [r for r in differences if r["config"] == name and r["group"] == group
                            and r["channel"] == channel and r["split"] == "holdout"]
                raw = [np.mean([r["rms_difference"] for r in selected if r["delay_s"] == t]) for t in DELAYS]
                ratio = []
                for t in DELAYS:
                    vals = [r["relative_to_0s"] for r in selected if r["delay_s"] == t and r["relative_to_0s"] is not None]
                    ratio.append(float(np.mean(vals)) if vals else np.nan)
                axes[g_index * 2, col].plot(x, raw, style[name], label=name)
                axes[g_index * 2 + 1, col].plot(x, ratio, style[name], label=name)
            axes[g_index * 2, col].set(title=f"{group}: {channel}, raw", ylabel="Mean paired RMS (raw units)")
            axes[g_index * 2 + 1, col].set(title=f"{group}: {channel}, relative", ylabel="Mean per-pair d(t)/d(0)")
            if not any(r["relative_to_0s"] is not None for r in differences
                       if r["group"] == group and r["channel"] == channel and r["split"] == "holdout"):
                axes[g_index * 2 + 1, col].text(0.5, 0.5, "Undefined: all d(0)=0",
                                              ha="center", va="center", transform=axes[g_index * 2 + 1, col].transAxes)
            for ax in axes[g_index * 2:g_index * 2 + 2, col]:
                ax.set(xticks=x, xticklabels=labels, xlabel="Sampled delay (model s)")
                ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Cellwise H/D pair differences; channels separate; undefined ratios omitted; equally spaced samples")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "cx_state_retention.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    records, samples = read_csv(out / "branches.csv"), read_csv(out / "samples.csv")
    present = {r["config"] for r in records}
    configs = [c for c in ("O", "R1", "R2", "R3", "L") if c in present]
    lookup = {r["branch_id"]: r for r in records}
    meta = [dict(lookup[s["branch_id"]], delay_s=float(s["delay_s"])) for s in samples]
    with np.load(out / "features.npz") as saved:
        data = {key: saved[key].copy() for key in saved.files}
    cfg = np.array([r["config"] for r in meta])
    split = np.array([r["split"] for r in meta])
    times = np.array([r["delay_s"] for r in meta])
    y = np.array([int(r["label"]) for r in meta])
    for name in configs:
        pairs = {r["pair_id"] for r in records if r["config"] == name}
        assert len(pairs) == 24
        for pair in pairs:
            members = [r for r in records if r["config"] == name and r["pair_id"] == pair]
            assert len(members) == 2 and {int(r["label"]) for r in members} == {-1, 1}
            assert len({r["split"] for r in members}) == 1
    probes, fit_info = {}, []
    for name in configs:
        fit = (cfg == name) & (split == "fit")
        assert fit.sum() == 120 and (fit & (times == 0)).sum() == 24
        for group in ("H", "D"):
            path = out / f"probe_{name}_{group}.npz"
            if path.exists():
                probes[name, group] = load_probe(path)
            else:
                with (out / "execution_ledger.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(event="probe_solve_started", config=name, group=group)) + "\n")
                try:
                    probes[name, group] = fit_probe(data[group][fit], y[fit], data[group][fit & (times == 0)])
                except np.linalg.LinAlgError as error:
                    with (out / "execution_ledger.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(event="probe_solve_failed", config=name, group=group, reason=str(error))) + "\n")
                    raise
                np.savez_compressed(path, **dict(zip(("mean", "sd", "keep", "weight", "intercept"), probes[name, group])))
                with (out / "execution_ledger.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(event="probe_solve_completed", config=name, group=group)) + "\n")
            mean, sd, keep, w, intercept = probes[name, group]
            if name == "O" and group == "H":
                with np.load(out / "O_H_gate_scale.npz") as gate:
                    assert all(np.array_equal(gate[k], value) for k, value in zip(("mean", "sd", "keep"), (mean, sd, keep)))
            fit_info.append(dict(config=name, group=group, total_features=data[group].shape[1],
                                 retained_features=int(keep.sum()), scale_rows=24, fit_rows=120,
                                 ridge_lambda=1.0, quantization_step=0.01,
                                 intercept=float(intercept), weight_l2=float(np.linalg.norm(w))))
    write_json(out / "probe_fits.json", fit_info)
    index = {(r["config"], r["pair_id"], r["delay_s"], int(r["label"])): i for i, r in enumerate(meta)}
    metrics, predictions, condition_rows, differences, common_rows, absolute_rows = [], [], [], [], [], []
    for name in configs:
        pairs = sorted({r["pair_id"] for r in records if r["config"] == name})
        for group in ("H", "D"):
            x = data[group]
            own_z = transform(x, *probes[name, group][:3])
            common_z = transform(x, *probes["O", group][:3])
            views = [("own", probes[name, group])]
            if name == "L":
                views.insert(0, ("O_fixed", probes["O", group]))
            for view, (mean, sd, keep, w, intercept) in views:
                z = transform(x, mean, sd, keep)
                score = z @ w + intercept
                prediction = np.where(score >= 0, 1, -1)
                for t in DELAYS:
                    chosen = (cfg == name) & (split == "holdout") & (times == t)
                    margin = y[chosen] * score[chosen]
                    distinct = sum(int(np.any(z[index[name, pair, t, 1]] != z[index[name, pair, t, -1]]))
                                   for pair in pairs if pair.startswith("holdout_"))
                    metrics.append(dict(config=name, group=group, probe_view=view, delay_s=t,
                                        correct=int(np.sum(prediction[chosen] == y[chosen])), total=24,
                                        distinct_pairs=distinct, total_pairs=12,
                                        signed_margin_mean=float(margin.mean()), signed_margin_min=float(margin.min()),
                                        signed_margin_max=float(margin.max())))
                    for i in np.flatnonzero(chosen):
                        predictions.append(dict(config=name, group=group, probe_view=view, branch_id=meta[i]["branch_id"],
                                                theta_deg=meta[i]["theta_deg"], amplitude=meta[i]["amplitude"], delay_s=t,
                                                label=int(y[i]), score=float(score[i]), signed_margin=float(y[i] * score[i]),
                                                prediction=int(prediction[i])))
                    for theta in range(45, 96, 10):
                        for amplitude in (0.6, 1.0):
                            indices = [i for i in np.flatnonzero(chosen) if int(meta[i]["theta_deg"]) == theta
                                       and float(meta[i]["amplitude"]) == amplitude]
                            condition_rows.append(dict(config=name, group=group, probe_view=view, theta_deg=theta,
                                                       amplitude=amplitude, delay_s=t, correct=int(np.sum(prediction[indices] == y[indices])),
                                                       total=2, signed_margin_min=float(np.min(y[indices] * score[indices]))))
            for pair in pairs:
                for t in DELAYS:
                    p, n = index[name, pair, t, 1], index[name, pair, t, -1]
                    common_rows.append(dict(config=name, group=group, pair_id=pair, split=meta[p]["split"], delay_s=t,
                                            own_quantized_distinct=bool(np.any(own_z[p] != own_z[n])),
                                            O_scale_quantized_distinct=bool(np.any(common_z[p] != common_z[n])),
                                            own_quantized_rms=rms(own_z[p] - own_z[n]),
                                            O_scale_quantized_rms=rms(common_z[p] - common_z[n])))
        for group, channels in (("H", CHANNELS), ("D", CHANNELS), ("E", CHANNELS),
                                ("E_rho", ("rho",)), ("H_observer", ("v_observer", "I_readout"))):
            x = data[group]
            width = x.shape[1] // len(channels)
            for pair in pairs:
                for channel_number, channel in enumerate(channels):
                    cols = slice(channel_number * width, (channel_number + 1) * width)
                    baseline = rms(x[index[name, pair, 0.0, 1], cols] - x[index[name, pair, 0.0, -1], cols])
                    for t in DELAYS:
                        p, n = index[name, pair, t, 1], index[name, pair, t, -1]
                        delta = x[p, cols] - x[n, cols]
                        value = rms(delta)
                        differences.append(dict(config=name, group=group, channel=channel, pair_id=pair,
                                                split=meta[p]["split"], delay_s=t, rms_difference=value,
                                                max_abs_difference=float(np.max(np.abs(delta))), d0=baseline,
                                                relative_to_0s=value / baseline if baseline else None,
                                                ratio_status="defined" if baseline else "提示末无该通道差异"))
            if name == "L" and group in ("H", "D"):
                for i in np.flatnonzero(cfg == "L"):
                    r = meta[i]
                    original_index = index["O", r["pair_id"], r["delay_s"], int(r["label"])]
                    for channel_number, channel in enumerate(channels):
                        cols = slice(channel_number * width, (channel_number + 1) * width)
                        delta = x[i, cols] - x[original_index, cols]
                        absolute_rows.append(dict(branch_id=r["branch_id"], group=group, channel=channel,
                                                  delay_s=r["delay_s"], rms_absolute_O_L=rms(delta),
                                                  max_abs_O_L=float(np.max(np.abs(delta)))))
    write_csv(out / "holdout_metrics.csv", metrics)
    write_csv(out / "holdout_predictions.csv", predictions)
    write_csv(out / "condition_metrics.csv", condition_rows)
    write_csv(out / "state_pair_differences.csv", differences)
    write_csv(out / "common_scale_pairs.csv", common_rows)
    if absolute_rows:
        write_csv(out / "O_L_absolute_differences.csv", absolute_rows)
    events = [json.loads(line) for line in (out / "execution_ledger.jsonl").read_text().splitlines()]
    counts = json.loads((out / "execution_counts.json").read_text())
    counts.update(new_probe_solves=sum(e["event"] == "probe_solve_started" for e in events),
                  completed_probe_solves=sum(e["event"] == "probe_solve_completed" for e in events),
                  failed_probe_solves=sum(e["event"] == "probe_solve_failed" for e in events))
    assert counts["completed_probe_solves"] == len(configs) * 2
    write_json(out / "execution_counts.json", counts)
    validation = json.loads((out / "validation.json").read_text())
    validation["counts"] = counts
    validation["analysis"] = dict(configurations=configs, groups=["H", "D"],
                                  gate_scale_matches_O_H_probe=True, paired_split_checked=True,
                                  fixed_fit_0s_scale_quantization_ridge=True, probe_counts=counts["new_probe_solves"],
                                  no_E_or_filtered_probe=True, L_two_views_saved="L" in configs)
    write_json(out / "validation.json", validation)
    figures(out, metrics, differences, configs)
    lines = ["# Q2-CX measured results", "", "H primary; D secondary. 24 holdout histories per time, not independent repeated experiments.", "",
             "| Config | Group | Probe | 0 s | 0.1 s | 0.3 s | 1 s | 3 s |", "|---|---|---|---|---|---|---|---|"]
    for group in ("H", "D"):
        for name in configs:
            for view in (("O_fixed", "own") if name == "L" else ("own",)):
                selected = [r for r in metrics if r["group"] == group and r["config"] == name and r["probe_view"] == view]
                lines.append(f"| {name} | {group} | {view} | " + " | ".join(f"{r['correct']}/24" for r in selected) + " |")
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Actual new solves {counts['new_probe_solves']}, success {counts['completed_probe_solves']}, failure {counts['failed_probe_solves']}; no E/observer probe.")


if __name__ == "__main__":
    main()
