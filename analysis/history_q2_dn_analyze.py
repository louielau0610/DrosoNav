"""Fixed Q2-DN diagnostics: frozen O, four new DN ridge probes, two figures."""
import argparse
import json
from pathlib import Path

import numpy as np

from history_q1_analyze import fit_probe, transform, read_csv
from history_q1_run import DELAYS, write_csv, write_json
from history_q2_dn_run import NATIVE, DIAGNOSTIC

CONFIGS = ("O", "D1", "D2", "D3", "L")


def rms(delta):
    scale = float(np.max(np.abs(delta))) if len(delta) else 0.0
    return float(scale * np.sqrt(np.mean((delta / scale) ** 2))) if scale else 0.0


def load_probe(path):
    with np.load(path) as values:
        return tuple(values[key].copy() for key in ("mean", "sd", "keep", "weight", "intercept"))


def figures(out, metrics, differences):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(DELAYS))
    labels = ["0", "0.1", "0.3", "1", "3"]
    views = [("O", "O_frozen"), ("D1", "own"), ("D2", "own"),
             ("D3", "own"), ("L", "O_fixed"), ("L", "own")]
    margins = [r[key] for r in metrics for key in ("signed_margin_mean", "signed_margin_min")]
    low, high = min(margins), max(margins)
    padding = 0.05 * (high - low)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    for ax, (config, view) in zip(axes.flat, views):
        rows = [r for r in metrics if r["config"] == config and r["probe_view"] == view]
        ax.plot(x, [r["correct"] / 24 for r in rows], "s-", color="tab:blue", label="accuracy")
        ax.axhline(0.5, color="gray", linestyle=":")
        ax.set(title=f"{config}: {view}", ylim=(0, 1.05), xticks=x, xticklabels=labels,
               xlabel="Sampled delay (model s)", ylabel="Holdout accuracy",)
        other = ax.twinx()
        other.plot(x, [r["signed_margin_mean"] for r in rows], "o-", color="tab:orange", label="mean margin")
        other.plot(x, [r["signed_margin_min"] for r in rows], "--", color="tab:orange", label="min margin")
        other.set_ylabel("Signed score", color="tab:orange")
        other.set_ylim(low - padding, high + padding)
        ax.grid(alpha=0.2)
        if config == "O":
            ax.legend(loc="upper right", fontsize=7)
            other.legend(loc="center right", fontsize=7)
    fig.suptitle("Q2-DN holdout: 24 sequences / time; equally spaced samples, not a linear time axis")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "dn_readability.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    styles = (("O", "o-"), ("D1", "s--"), ("D2", "^--"), ("D3", "v--"), ("L", "x:"))
    for col, channel in enumerate(NATIVE):
        for config, style in styles:
            selected = [r for r in differences if r["config"] == config and r["channel"] == channel
                        and r["split"] == "holdout"]
            raw = [np.mean([r["rms_difference"] for r in selected if r["delay_s"] == t]) for t in DELAYS]
            relative = []
            for t in DELAYS:
                values = [r["relative_to_0s"] for r in selected if r["delay_s"] == t and r["relative_to_0s"] is not None]
                relative.append(float(np.mean(values)) if values else np.nan)
            axes[0, col].plot(x, raw, style, label=config, markersize=5)
            axes[1, col].plot(x, relative, style, label=config, markersize=5)
        axes[0, col].set(title=f"DN {channel}: raw pair difference", ylabel="Mean paired RMS (raw units)")
        axes[1, col].set(title=f"DN {channel}: relative retention", ylabel="Mean per-pair d(t)/d(0)")
        for ax in axes[:, col]:
            ax.set(xticks=x, xticklabels=labels, xlabel="Sampled delay (model s)")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Same saved states; channels separate; equally spaced sampled delays")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "dn_state_retention.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    records = read_csv(out / "branches.csv")
    samples = read_csv(out / "samples.csv")
    lookup = {r["branch_id"]: r for r in records}
    meta = [dict(lookup[r["branch_id"]], delay_s=float(r["delay_s"])) for r in samples]
    with np.load(out / "features.npz") as saved:
        native, diagnostic = saved["dn_native"].copy(), saved["dn_diagnostic"].copy()
    config = np.array([r["config"] for r in meta])
    split = np.array([r["split"] for r in meta])
    delay = np.array([r["delay_s"] for r in meta])
    y = np.array([int(r["label"]) for r in meta])
    for name in CONFIGS:
        pairs = {r["pair_id"] for r in records if r["config"] == name}
        assert len(pairs) == 24
        for pair in pairs:
            members = [r for r in records if r["config"] == name and r["pair_id"] == pair]
            assert len(members) == 2 and {int(r["label"]) for r in members} == {-1, 1}
            assert len({r["split"] for r in members}) == 1
    assert json.loads((out / "q1_bridge.json").read_text())["quantized_features_identical"]
    probes = {"O": load_probe(out / "probe_O.npz")}
    fit_info = []
    for name in ("D1", "D2", "D3", "L"):
        fit = (config == name) & (split == "fit")
        assert fit.sum() == 120 and (fit & (delay == 0)).sum() == 24
        path = out / f"probe_{name}.npz"
        # Persist each successful solve immediately, so a later real failure cannot cause refitting.
        if path.exists():
            probes[name] = load_probe(path)
        else:
            with (out / "execution_ledger.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(event="probe_solve_started", config=name)) + "\n")
            try:
                probes[name] = fit_probe(native[fit], y[fit], native[fit & (delay == 0)])
            except np.linalg.LinAlgError as error:
                with (out / "execution_ledger.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(event="probe_solve_failed", config=name, reason=str(error))) + "\n")
                raise
            np.savez_compressed(path, **dict(zip(("mean", "sd", "keep", "weight", "intercept"), probes[name])))
            with (out / "execution_ledger.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(event="probe_solve_completed", config=name)) + "\n")
        mean, sd, keep, w, intercept = probes[name]
        fit_info.append(dict(config=name, original_features=54, retained_features=int(keep.sum()),
                             fit_rows=120, scale_rows=24, ridge_lambda=1.0, quantization_step=0.01,
                             weight_l2=float(np.linalg.norm(w)), intercept=float(intercept)))
    write_json(out / "probe_fits.json", fit_info)
    om, os, ok, ow, ob = probes["O"]
    z_original = transform(native, om, os, ok)
    quantized = {name: transform(native, *probes[name][:3]) for name in CONFIGS}
    pair_index = {(r["config"], r["pair_id"], r["delay_s"], int(r["label"])): i for i, r in enumerate(meta)}
    metrics, predictions, condition_metrics, differences, common_scale = [], [], [], [], []
    for name in CONFIGS:
        views = [("O_frozen", probes["O"])] if name == "O" else [("own", probes[name])]
        if name == "L":
            views.insert(0, ("O_fixed", probes["O"]))
        pairs = sorted({r["pair_id"] for r in records if r["config"] == name})
        for view, (mean, sd, keep, w, intercept) in views:
            z = transform(native, mean, sd, keep)
            score = z @ w + intercept
            prediction = np.where(score >= 0, 1, -1)
            for t in DELAYS:
                chosen = (config == name) & (split == "holdout") & (delay == t)
                margin = y[chosen] * score[chosen]
                distinct = sum(int(np.any(z[pair_index[name, pair, t, 1]] != z[pair_index[name, pair, t, -1]]))
                               for pair in pairs if pair.startswith("holdout_"))
                metrics.append(dict(config=name, probe_view=view, delay_s=t,
                                    correct=int(np.sum(prediction[chosen] == y[chosen])), total=24,
                                    distinct_pairs=distinct, total_pairs=12,
                                    signed_margin_mean=float(margin.mean()), signed_margin_min=float(margin.min()),
                                    signed_margin_max=float(margin.max())))
                for i in np.flatnonzero(chosen):
                    predictions.append(dict(config=name, probe_view=view, branch_id=meta[i]["branch_id"],
                                            delay_s=t, theta_deg=meta[i]["theta_deg"], amplitude=meta[i]["amplitude"],
                                            label=int(y[i]), score=float(score[i]), signed_margin=float(y[i] * score[i]),
                                            prediction=int(prediction[i])))
                for theta in range(45, 96, 10):
                    for amp in (0.6, 1.0):
                        indices = [i for i in np.flatnonzero(chosen) if int(meta[i]["theta_deg"]) == theta
                                   and float(meta[i]["amplitude"]) == amp]
                        condition_metrics.append(dict(config=name, probe_view=view, theta_deg=theta, amplitude=amp,
                                                      delay_s=t, correct=int(np.sum(prediction[indices] == y[indices])),
                                                      total=2, signed_margin_min=float(np.min(y[indices] * score[indices]))))
        for pair in pairs:
            split_name = meta[pair_index[name, pair, 0.0, 1]]["split"]
            baseline = {}
            for t in DELAYS:
                pos, neg = pair_index[name, pair, t, 1], pair_index[name, pair, t, -1]
                own_delta = quantized[name][pos] - quantized[name][neg]
                original_delta = z_original[pos] - z_original[neg]
                common_scale.append(dict(config=name, pair_id=pair, split=split_name, delay_s=t,
                                         own_quantized_distinct=bool(np.any(own_delta != 0)),
                                         O_scale_quantized_distinct=bool(np.any(original_delta != 0)),
                                         own_quantized_rms=rms(own_delta), O_scale_quantized_rms=rms(original_delta)))
                for channel_number, channel in enumerate(NATIVE + DIAGNOSTIC):
                    if channel_number < 3:
                        delta = native[pos, channel_number * 18:(channel_number + 1) * 18] - native[neg, channel_number * 18:(channel_number + 1) * 18]
                        own_columns = np.flatnonzero(np.arange(54)[probes[name][2]] // 18 == channel_number)
                        original_columns = np.flatnonzero(np.arange(54)[ok] // 18 == channel_number)
                        own_rms = rms(own_delta[own_columns])
                        original_rms = rms(original_delta[original_columns])
                    else:
                        j = channel_number - 3
                        delta = diagnostic[pos, j * 18:(j + 1) * 18] - diagnostic[neg, j * 18:(j + 1) * 18]
                        own_rms = original_rms = None
                    value = rms(delta)
                    if t == 0:
                        baseline[channel] = value
                    d0 = baseline[channel]
                    differences.append(dict(config=name, pair_id=pair, split=split_name, channel=channel,
                                            delay_s=t, rms_difference=value, max_abs_difference=float(np.max(np.abs(delta))),
                                            d0=d0, relative_to_0s=value / d0 if d0 else None,
                                            ratio_status="defined" if d0 else "提示末无该通道差异",
                                            own_scale_quantized_rms=own_rms, O_scale_quantized_rms=original_rms))
    write_csv(out / "holdout_metrics.csv", metrics)
    write_csv(out / "holdout_predictions.csv", predictions)
    write_csv(out / "condition_metrics.csv", condition_metrics)
    write_csv(out / "state_pair_differences.csv", differences)
    write_csv(out / "common_scale_pairs.csv", common_scale)
    events = [json.loads(line) for line in (out / "execution_ledger.jsonl").read_text().splitlines()]
    solves = sum(e["event"] == "probe_solve_started" for e in events)
    completed = sum(e["event"] == "probe_solve_completed" for e in events)
    counts = json.loads((out / "execution_counts.json").read_text())
    counts.update(new_probe_solves=solves, completed_probe_solves=completed,
                  failed_probe_solves=sum(e["event"] == "probe_solve_failed" for e in events))
    write_json(out / "execution_counts.json", counts)
    validation = json.loads((out / "validation.json").read_text())
    validation["counts"] = counts
    validation["analysis"] = dict(new_probe_solve_calls=solves, completed_probe_solves=completed,
                                  O_refitted=False, pair_partition_checked=True,
                                  fit_0s_only_scaling=True, fixed_quantization=0.01,
                                  fixed_ridge_lambda=1.0, L_both_views_saved=True,
                                  O_common_scale_view_saved=True, no_filtered_probe=True)
    write_json(out / "validation.json", validation)
    figures(out, metrics, differences)
    lines = ["# Q2-DN measured table", "", "24 holdout sequences, 12 paired conditions per time. Scores are not probabilities.", "",
             "| Configuration | Probe | 0 s | 0.1 s | 0.3 s (primary) | 1 s | 3 s |", "|---|---|---|---|---|---|---|"]
    for name, view in (("O", "O_frozen"), ("D1", "own"), ("D2", "own"), ("D3", "own"), ("L", "O_fixed"), ("L", "own")):
        selected = [r for r in metrics if r["config"] == name and r["probe_view"] == view]
        lines.append(f"| {name} | {view} | " + " | ".join(f"{r['correct']}/24" for r in selected) + " |")
    lines += ["", "Full signed margins and distinct-pair counts: holdout_metrics.csv; every condition: condition_metrics.csv.",
              "Raw and relative pair differences plus common-scale views are saved separately; no additional fit is used for these diagnostics.", ""]
    (out / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"New probe solve calls: {solves}; successful: {completed}. O reused without fitting.")


if __name__ == "__main__":
    main()
