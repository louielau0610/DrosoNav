"""Six fixed CX-W H/D probes, with the previously saved O reference."""
import argparse
import json
from pathlib import Path

import numpy as np

from history_q1_run import DELAYS, write_csv, write_json
from history_q1_analyze import fit_probe, transform, read_csv
from history_q2_cx_analyze import rms, load_probe

CONFIGS = ("O", "W1", "W2", "W3")
CHANNELS = ("v", "I", "a")


def figures(out, metrics, differences):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, labels = np.arange(5), ["0", "0.1", "0.3", "1", "3"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.3))
    for row, group in enumerate(("H", "D")):
        margins = [r[k] for r in metrics if r["group"] == group for k in ("signed_margin_mean", "signed_margin_min")]
        low, high = min(margins), max(margins)
        pad = max((high-low)*0.05, 0.01)
        for col, name in enumerate(CONFIGS):
            chosen = [r for r in metrics if r["group"] == group and r["config"] == name]
            ax = axes[row, col]
            ax.plot(x, [r["correct"]/24 for r in chosen], "s-", color="tab:blue", label="accuracy")
            ax.axhline(.5, color="gray", linestyle=":")
            ax.set(title=f"{group}: {name}" + (" (reused)" if name == "O" else ""), ylim=(0, 1.05),
                xticks=x, xticklabels=labels, xlabel="Sampled delay (model s)", ylabel="Holdout accuracy")
            other = ax.twinx()
            other.plot(x, [r["signed_margin_mean"] for r in chosen], "o-", color="tab:orange", label="mean margin")
            other.plot(x, [r["signed_margin_min"] for r in chosen], "--", color="tab:orange", label="min margin")
            other.set(ylim=(low-pad, high+pad), ylabel="Signed score")
            ax.grid(alpha=.2)
            if col == 0:
                ax.legend(loc="upper right", fontsize=7)
                other.legend(loc="center right", fontsize=7)
    fig.suptitle("Q2-CX-W: equal-count swaps; H primary / D secondary; equally spaced sampled times")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / "cx_weight_readability.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 11))
    styles = {"O": "o-", "W1": "s--", "W2": "^--", "W3": "v--"}
    for g, group in enumerate(("H", "D")):
        for c, channel in enumerate(CHANNELS):
            for name in CONFIGS:
                chosen = [r for r in differences if r["group"] == group and r["channel"] == channel and r["config"] == name and r["split"] == "holdout"]
                raw, relative = [], []
                for t in DELAYS:
                    at = [r for r in chosen if r["delay_s"] == t]
                    raw.append(np.mean([r["rms_difference"] for r in at]))
                    ratios = [r["relative_to_0s"] for r in at if r["relative_to_0s"] is not None]
                    relative.append(np.mean(ratios) if ratios else np.nan)
                axes[g*2, c].plot(x, raw, styles[name], label=name)
                axes[g*2+1, c].plot(x, relative, styles[name], label=name)
            axes[g*2, c].set(title=f"{group}: {channel}, raw", ylabel="Mean paired RMS (raw units)")
            axes[g*2+1, c].set(title=f"{group}: {channel}, relative", ylabel="Mean per-pair d(t)/d(0)")
            if not any(r["relative_to_0s"] is not None for r in differences if r["group"] == group and r["channel"] == channel and r["split"] == "holdout"):
                axes[g*2+1, c].text(.5, .5, "Undefined: all d(0)=0", ha="center", va="center", transform=axes[g*2+1, c].transAxes)
            for ax in axes[g*2:g*2+2, c]:
                ax.set(xticks=x, xticklabels=labels, xlabel="Sampled delay (model s)")
                ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Q2-CX-W raw/relative native differences; O reused; equally spaced sampled times")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(out / "cx_weight_state_retention.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    records, samples = read_csv(out / "branches.csv"), read_csv(out / "samples.csv")
    lookup = {r["branch_id"]: r for r in records}
    meta = [dict(lookup[s["branch_id"]], delay_s=float(s["delay_s"])) for s in samples]
    with np.load(out / "features.npz") as saved:
        data = {k: saved[k].copy() for k in saved.files}
    cfg, split, times = (np.array([r[k] for r in meta]) for k in ("config", "split", "delay_s"))
    y = np.array([int(r["label"]) for r in meta])
    index = {(r["config"], r["pair_id"], r["delay_s"], int(r["label"])): i for i, r in enumerate(meta)}
    probes, fit_info = {}, []
    for name in CONFIGS:
        pairs = {r["pair_id"] for r in records if r["config"] == name}
        assert len(pairs) == 24
        for pair in pairs:
            members = [r for r in records if r["config"] == name and r["pair_id"] == pair]
            assert len(members) == 2 and len({r["split"] for r in members}) == 1 and {int(r["label"]) for r in members} == {-1, 1}
        fit = (cfg == name) & (split == "fit")
        assert fit.sum() == 120 and (fit & (times == 0)).sum() == 24
        for group in ("H", "D"):
            path = out / f"probe_{name}_{group}.npz"
            if path.exists():
                probes[name, group] = load_probe(path)
            else:
                assert name != "O"
                with (out / "execution_ledger.jsonl").open("a") as f:
                    f.write(json.dumps(dict(event="probe_solve_started", config=name, group=group)) + "\n")
                try:
                    probes[name, group] = fit_probe(data[group][fit], y[fit], data[group][fit & (times == 0)])
                except np.linalg.LinAlgError as error:
                    with (out / "execution_ledger.jsonl").open("a") as f:
                        f.write(json.dumps(dict(event="probe_solve_failed", config=name, group=group, reason=str(error))) + "\n")
                    raise
                np.savez_compressed(path, **dict(zip(("mean", "sd", "keep", "weight", "intercept"), probes[name, group])))
                with (out / "execution_ledger.jsonl").open("a") as f:
                    f.write(json.dumps(dict(event="probe_solve_completed", config=name, group=group)) + "\n")
            mean, sd, keep, w, intercept = probes[name, group]
            fit_info.append(dict(config=name, group=group, origin="reused" if name == "O" else "new",
                retained_features=int(keep.sum()), scale_rows=24, fit_rows=120, ridge_lambda=1.0,
                quantization_step=.01, intercept=float(intercept), weight_l2=float(np.linalg.norm(w))))
    write_json(out / "probe_fits.json", fit_info)
    metrics, predictions, conditions, differences, common = [], [], [], [], []
    for name in CONFIGS:
        pairs = sorted({r["pair_id"] for r in records if r["config"] == name})
        for group in ("H", "D"):
            x = data[group]
            mean, sd, keep, w, intercept = probes[name, group]
            z = transform(x, mean, sd, keep)
            oz = transform(x, *probes["O", group][:3])
            score = z @ w + intercept
            pred = np.where(score >= 0, 1, -1)
            for t in DELAYS:
                chosen = (cfg == name) & (split == "holdout") & (times == t)
                margin = y[chosen] * score[chosen]
                metrics.append(dict(config=name, group=group, delay_s=t, correct=int(np.sum(pred[chosen] == y[chosen])),
                    total=24, distinct_pairs=sum(np.any(z[index[name, p, t, 1]] != z[index[name, p, t, -1]]) for p in pairs if p.startswith("holdout_")),
                    total_pairs=12, signed_margin_mean=float(margin.mean()), signed_margin_min=float(margin.min()), signed_margin_max=float(margin.max())))
                for i in np.flatnonzero(chosen):
                    r = meta[i]
                    predictions.append(dict(config=name, group=group, branch_id=r["branch_id"], theta_deg=r["theta_deg"],
                        amplitude=r["amplitude"], delay_s=t, label=int(y[i]), score=float(score[i]),
                        signed_margin=float(y[i]*score[i]), prediction=int(pred[i])))
                for theta in range(45, 96, 10):
                    for amp in (.6, 1.0):
                        ix = [i for i in np.flatnonzero(chosen) if int(meta[i]["theta_deg"]) == theta and float(meta[i]["amplitude"]) == amp]
                        conditions.append(dict(config=name, group=group, theta_deg=theta, amplitude=amp, delay_s=t,
                            correct=int(np.sum(pred[ix] == y[ix])), total=2, signed_margin_min=float(np.min(y[ix]*score[ix]))))
            for pair in pairs:
                for t in DELAYS:
                    p, n = index[name, pair, t, 1], index[name, pair, t, -1]
                    common.append(dict(config=name, group=group, pair_id=pair, split=meta[p]["split"], delay_s=t,
                        own_quantized_distinct=bool(np.any(z[p] != z[n])), O_scale_quantized_distinct=bool(np.any(oz[p] != oz[n])),
                        own_quantized_rms=rms(z[p]-z[n]), O_scale_quantized_rms=rms(oz[p]-oz[n])))
        for group, channels in (("H", CHANNELS), ("D", CHANNELS), ("E", CHANNELS), ("E_rho", ("rho",)), ("H_observer", ("v_observer", "I_readout"))):
            x = data[group]
            width = x.shape[1] // len(channels)
            for pair in pairs:
                for c, channel in enumerate(channels):
                    cols = slice(c*width, (c+1)*width)
                    d0 = rms(x[index[name, pair, 0., 1], cols] - x[index[name, pair, 0., -1], cols])
                    for t in DELAYS:
                        p, n = index[name, pair, t, 1], index[name, pair, t, -1]
                        delta = x[p, cols] - x[n, cols]
                        value = rms(delta)
                        differences.append(dict(config=name, group=group, channel=channel, pair_id=pair, split=meta[p]["split"],
                            delay_s=t, rms_difference=value, max_abs_difference=float(np.max(np.abs(delta))), d0=d0,
                            relative_to_0s=value/d0 if d0 else None, ratio_status="defined" if d0 else "提示末无该通道差异"))
    for filename, rows in (("holdout_metrics", metrics), ("holdout_predictions", predictions), ("condition_metrics", conditions),
        ("state_pair_differences", differences), ("common_scale_pairs", common)):
        write_csv(out / f"{filename}.csv", rows)
    events = [json.loads(s) for s in (out / "execution_ledger.jsonl").read_text().splitlines()]
    counts = json.loads((out / "execution_counts.json").read_text())
    counts.update(new_probe_solves=sum(e["event"] == "probe_solve_started" for e in events),
        completed_probe_solves=sum(e["event"] == "probe_solve_completed" for e in events),
        failed_probe_solves=sum(e["event"] == "probe_solve_failed" for e in events))
    assert counts["new_probe_solves"] == counts["completed_probe_solves"] == 6
    write_json(out / "execution_counts.json", counts)
    validation = json.loads((out / "validation.json").read_text())
    validation["counts"] = counts
    validation["analysis"] = dict(paired_split_checked=True, fit_zero_time_only=True, fixed_quantization_and_ridge=True,
        O_refitted=False, new_probes=6, no_E_or_filtered_probes=True)
    write_json(out / "validation.json", validation)
    figures(out, metrics, differences)
    lines = ["# Q2-CX-W measured results", "", "O is the reused Q2-CX reference; W1/W2/W3 are new.", "",
        "| Group | Config | 0 s | 0.1 s | 0.3 s | 1 s | 3 s |", "|---|---|---|---|---|---|---|"]
    for group in ("H", "D"):
        for name in CONFIGS:
            rs = [r for r in metrics if r["config"] == name and r["group"] == group]
            lines.append(f"| {group} | {name} | " + " | ".join(f"{r['correct']}/24" for r in rs) + " |")
    (out / "metrics.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"New solves {counts['new_probe_solves']}; O reused without refitting.")


if __name__ == "__main__":
    main()
