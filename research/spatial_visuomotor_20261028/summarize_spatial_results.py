"""Summarize saved A/B tables and draw figures, without generating any stimuli."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def summarize(batch):
    b = batch / "b_01"
    metrics = pd.read_csv(b / "condition_metrics.csv")
    pooled = metrics.groupby(["condition", "model"], sort=False)[["mae", "sign_error_rate", "no_signal_rate"]].mean().reset_index()
    pooled.to_csv(b / "conditions_bilateral_mean.csv", index=False)
    primary = pd.read_csv(b / "primary_metrics.csv")
    clean = pooled[pooled.condition == "complete"][["model", "mae"]].rename(columns={"mae": "complete_mae"})
    primary.merge(clean, on="model").to_csv(b / "model_summary.csv", index=False)
    bands = metrics[metrics.condition.str.startswith("band")]
    bands.groupby(["visual_side", "model"], sort=False)[["mae", "sign_error_rate", "no_signal_rate"]].mean().reset_index().to_csv(b / "band_metrics_by_side.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind, title in zip(axes, ("band", "scatter"), ("Continuous band loss", "Random scattered loss")):
        for name, color in zip(("BIO", "MOMENT", "SMOOTH", "RIDGE"), ("#3366aa", "#228844", "#cc8822", "#8866aa")):
            values = [float(pooled.loc[(pooled.model == name) & (pooled.condition == condition), "mae"].iloc[0]) for condition in ("complete", f"{kind}_10", f"{kind}_25", f"{kind}_50")]
            ax.plot([0, 10, 25, 50], values, "o-", label=name, color=color)
        ax.set(xlabel="missing columns (%)", ylabel="held-out MAE", title=title, ylim=(0, .27))
        ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(b / "missing_input_mae.png", dpi=160); plt.close(fig)
    contrast = pd.read_csv(b / "paired_contrasts.csv")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.errorbar(contrast.mae_difference, range(len(contrast)),
                xerr=[contrast.mae_difference-contrast.ci_low, contrast.ci_high-contrast.mae_difference], fmt="o", capsize=4)
    ax.set_yticks(range(len(contrast)), contrast.comparison)
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(-.02, color="gray", linestyle=":"); ax.axvline(.02, color="gray", linestyle=":")
    ax.set(xlabel="BIO minus comparator MAE (negative favors BIO)", title="Paired base-stimulus differences; exploratory 95% intervals")
    fig.tight_layout(); fig.savefig(b / "paired_contrasts.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.batch)
