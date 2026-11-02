"""Six fixed ridge diagnostic fits for Q1; never changes network or encoding."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from history_q1_run import CHANNELS, DELAYS, GROUPS, write_csv, write_json


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fit_probe(x, y, zero_time_fit):
    """0 s fit-only scaling, 0.01 rounding, pooled ridge with an unpenalized intercept."""
    mean = zero_time_fit.mean(axis=0)
    sd = zero_time_fit.std(axis=0, ddof=0)
    # Constant nonzero columns can get a tiny computed SD from mean roundoff.
    # Equality of all reference values implements the specified exact-zero variance rule.
    keep = np.any(zero_time_fit != zero_time_fit[0], axis=0)
    sd[~keep] = 0.0
    z = np.rint(((x[:, keep] - mean[keep]) / sd[keep]) / 0.01) * 0.01
    center = z.mean(axis=0)
    target_mean = y.mean()
    centered = z - center
    # Dual solve gives exactly mean squared loss + ||w||^2, including n scaling.
    weight = centered.T @ np.linalg.solve(centered @ centered.T + len(y) * np.eye(len(y)),
                                          y - target_mean)
    intercept = target_mean - center @ weight
    return mean, sd, keep, weight, float(intercept)


def transform(x, mean, sd, keep):
    return np.rint(((x[:, keep] - mean[keep]) / sd[keep]) / 0.01) * 0.01


def plots(out, metrics, differences):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, config in zip(axes, ("full", "none")):
        for group in GROUPS:
            subset = [r for r in metrics if r["config"] == config and r["group"] == group]
            ax.plot(DELAYS, [r["correct"] / 24 for r in subset], "o-", label=group)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        ax.set(xlabel="Delay after cue (model s)", title=config, ylim=(0, 1.05),
               xticks=list(DELAYS))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Holdout accuracy (24 sequences / time)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "history_readability.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(11, 8))
    for row, group in enumerate(GROUPS):
        for col, channel in enumerate(CHANNELS[group]):
            ax = axes[row, col]
            for config in ("full", "none"):
                values = [np.mean([r["rms_difference"] for r in differences
                                  if r["config"] == config and r["group"] == group
                                  and r["channel"] == channel and r["split"] == "holdout"
                                  and r["delay_s"] == delay]) for delay in DELAYS]
                ax.plot(DELAYS, values, "o-", label=config)
            ax.set(title=f"{group}: {channel}", xlabel="Delay (model s)", ylabel="Mean paired RMS (raw units)")
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out / "paired_state_difference.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    assert not (out / "probe_parameters.npz").exists(), "Do not refit a completed batch"
    sequences = read_csv(out / "sequences.csv")
    samples = read_csv(out / "samples.csv")
    catalog = json.loads((out / "feature_catalog.json").read_text(encoding="utf-8"))
    validation = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    raw = np.load(out / "features.npz")
    by_id = {r["sequence_id"]: r for r in sequences}
    metadata = [dict(by_id[r["sequence_id"]], delay_s=float(r["delay_s"])) for r in samples]
    y = np.array([int(r["label"]) for r in metadata])
    delay = np.array([r["delay_s"] for r in metadata])
    split = np.array([r["split"] for r in metadata])
    configs = np.array([r["config"] for r in metadata])
    # Pair and all five times stay together; no frame-level split.
    pairs = {(r["config"], r["pair_id"]) for r in sequences}
    assert len(pairs) == 48
    for config, pair in pairs:
        members = [r for r in sequences if r["config"] == config and r["pair_id"] == pair]
        assert len(members) == 2 and {int(r["label"]) for r in members} == {-1, 1}
        assert len({r["split"] for r in members}) == 1
    metrics, predictions, differences, conditions, fit_info = [], [], [], [], []
    parameters = {}
    fits = 0
    for config in ("full", "none"):
        fit = (configs == config) & (split == "fit")
        holdout = (configs == config) & (split == "holdout")
        assert fit.sum() == holdout.sum() == 120
        for group in GROUPS:
            x = raw[group]
            mean, sd, keep, weight, intercept = fit_probe(x[fit], y[fit], x[fit & (delay == 0)])
            fits += 1
            z = transform(x, mean, sd, keep)
            score = z @ weight + intercept
            prediction = np.where(score >= 0, 1, -1)
            prefix = f"{config}_{group}"
            parameters.update({prefix + "_mean": mean, prefix + "_sd": sd,
                               prefix + "_keep": keep, prefix + "_weight": weight,
                               prefix + "_intercept": np.array(intercept)})
            fit_info.append(dict(config=config, group=group, original_features=x.shape[1],
                                 retained_features=int(keep.sum()), fit_rows=120,
                                 standardization_rows=24, quantization_step=0.01, ridge_lambda=1.0,
                                 intercept=intercept, weight_l2=float(np.linalg.norm(weight))))
            for t in DELAYS:
                selected = holdout & (delay == t)
                margin = y[selected] * score[selected]
                distinct_pairs = 0
                for pair in sorted({r["pair_id"] for r in metadata if r["config"] == config}):
                    indices = [i for i, r in enumerate(metadata)
                               if r["config"] == config and r["pair_id"] == pair and r["delay_s"] == t]
                    assert len(indices) == 2
                    a, b = indices
                    # Reverse to +1 minus -1, so raw difference direction is defined.
                    positive, negative = (a, b) if y[a] == 1 else (b, a)
                    if metadata[a]["split"] == "holdout":
                        distinct_pairs += int(np.any(z[a] != z[b]))
                    for channel in CHANNELS[group]:
                        columns = [j for j, column in enumerate(catalog[group]) if column["channel"] == channel]
                        delta = x[positive, columns] - x[negative, columns]
                        scale = float(np.max(np.abs(delta)))
                        rms = scale * np.sqrt(np.mean((delta / scale) ** 2)) if scale else 0.0
                        differences.append(dict(config=config, group=group, channel=channel,
                                                pair_id=pair, split=metadata[a]["split"], delay_s=t,
                                                rms_difference=float(rms), max_abs_difference=scale))
                metrics.append(dict(config=config, group=group, delay_s=t,
                                    correct=int(np.sum(prediction[selected] == y[selected])), total=24,
                                    signed_margin_mean=float(margin.mean()),
                                    signed_margin_min=float(margin.min()), signed_margin_max=float(margin.max()),
                                    score_zero_count=int(np.sum(score[selected] == 0)),
                                    quantized_distinct_pairs=distinct_pairs, holdout_pairs=12))
                for i in np.flatnonzero(selected):
                    predictions.append(dict(config=config, group=group, sequence_id=metadata[i]["sequence_id"],
                                            theta_deg=metadata[i]["theta_deg"], amplitude=metadata[i]["amplitude"],
                                            delay_s=t, label=int(y[i]), score=float(score[i]),
                                            signed_margin=float(y[i] * score[i]), prediction=int(prediction[i])))
                for theta in range(45, 96, 10):
                    for amp in (0.6, 1.0):
                        idx = [i for i in np.flatnonzero(selected) if int(metadata[i]["theta_deg"]) == theta
                               and float(metadata[i]["amplitude"]) == amp]
                        conditions.append(dict(config=config, group=group, theta_deg=theta, amplitude=amp,
                                               delay_s=t, correct=int(np.sum(prediction[idx] == y[idx])), total=2,
                                               signed_margin_min=float(np.min(y[idx] * score[idx]))))
    assert fits == 6
    np.savez_compressed(out / "probe_parameters.npz", **parameters)
    write_csv(out / "holdout_metrics.csv", metrics)
    write_csv(out / "holdout_predictions.csv", predictions)
    write_csv(out / "condition_metrics.csv", conditions)
    write_csv(out / "pair_differences.csv", differences)
    write_json(out / "probe_fits.json", fit_info)
    validation["analysis"] = dict(probe_fits=fits, pair_partition_checked=True,
                                 fit_only_0s_standardization=True, fixed_quantization=0.01,
                                 pooled_five_times=True, hyperparameter_search=False,
                                 tie_rule="score >= 0 predicts +1; balanced exact ties yield 12/24")
    write_json(out / "validation.json", validation)
    plots(out, metrics, differences)
    lines = ["# Q1 offline diagnostic results", "",
             "96 planned offline sequences completed. Six fixed diagnostic ridge fits; no network/policy training. Robot runs: 0.",
             "", "Accuracy below uses 24 holdout sequences at each time (12 paired conditions). Times are repeated observations, not independent experiments.", "",
             "| Configuration | Observation | 0 s | 0.1 s | 0.3 s | 1.0 s (primary) | 3.0 s |", "|---|---|---|---|---|---|---|"]
    for config in ("full", "none"):
        for group in GROUPS:
            subset = [r for r in metrics if r["config"] == config and r["group"] == group]
            lines.append(f"| {config} | {group} | " + " | ".join(f"{r['correct']}/24" for r in subset) + " |")
    lines += ["", "Complete signed margins: holdout_metrics.csv; per-sequence scores: holdout_predictions.csv; every theta/amplitude pair: condition_metrics.csv.",
              "Raw pair differences by channel/time/condition: pair_differences.csv. Exact-zero SD features were excluded using fit-set 0 s only; probe_fits.json records retained dimensions.",
              "", "![History readability](history_readability.png)", "", "![Raw paired state differences](paired_state_difference.png)", ""]
    (out / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:15]))
    print("Six final probes saved. Review numerical results and write the contextual report.")


if __name__ == "__main__":
    main()
