"""A2 readiness and gated B. CLI paths are explicit; old controllers are not imported."""
import argparse
import json
import platform
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr

from spatial_models import (MODELS, CONDITIONS, build_weights, make_stimuli,
                            fit_models, predict, paired_endpoint)

HERE = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def prepare(a1, coordinate_file, column_file, out):
    out.mkdir(parents=True, exist_ok=False)
    definition = json.loads(coordinate_file.read_text(encoding="utf-8"))
    missing = []
    for name in ("lc4_input_columns.csv", "lc4_input_coverage.csv", "body_annotation_comparison.csv", "access_status.json"):
        if not (a1 / name).exists():
            missing.append(f"A1/{name}")
    if definition.get("status") != "ready":
        missing.append("Independent coordinate definition is not ready")
    if definition.get("dataset") != "male-cns:v1.0":
        missing.append("Coordinate dataset must be male-cns:v1.0")
    if not column_file.exists():
        missing.append("Column coordinate table: visual_side, roi, hex1, hex2, q")
    reference_keys = ["anterior_reference", "posterior_reference", "central_meridian_reference",
                      "anterior_boundary", "posterior_boundary", "transform_formula", "side_relationship", "units"]
    for side in ("L", "R"):
        for key in reference_keys:
            if not definition.get("sides", {}).get(side, {}).get(key):
                missing.append(f"Coordinate side {side}: {key}")
    if missing:
        write_json(out / "readiness.json", dict(ready=False, stage="A", missing=missing, formal_B_generated=False))
        print("A2/B paused: input data or independently oriented coordinates missing.")
        return
    access = json.loads((a1 / "access_status.json").read_text(encoding="utf-8"))
    if access["dataset"] != definition["dataset"] or access["status"] != "acquired":
        raise ValueError("A1 source is not the acquired frozen dataset.")
    cols = pd.read_csv(a1 / "lc4_input_columns.csv")
    totals = pd.read_csv(a1 / "lc4_input_coverage.csv")
    annotations = pd.read_csv(a1 / "body_annotation_comparison.csv")
    if (annotations["_merge"] != "both").any() or not annotations.annotation_matches.all():
        write_json(out / "readiness.json", dict(ready=False, stage="A", missing=["Resolve and document body/annotation discrepancies; no silent intersection"], formal_B_generated=False))
        return
    coords = pd.read_csv(column_file)
    key = ["visual_side", "roi", "hex1", "hex2"]
    assert not coords.duplicated(key).any()
    assert np.isfinite(coords.q).all() and coords.q.between(-1, 1).all()
    cols = cols.merge(coords[key + ["q"]], on=key, how="left", validate="many_to_one")
    if cols.q.isna().any():
        raise ValueError("Some real input columns have no independent coordinate; no intersection permitted.")
    cells = pd.read_csv(HERE / "data/cells.csv")
    cells = cells[cells.type == "LC4"]
    weights = pd.read_csv(HERE / "data/lc4_dn_weights.csv")
    side_reports, coverage_rows, gradients = {}, [], []
    for side in ("L", "R"):
        # Historical instance, checked against queried annotation, identifies the eye.
        ids = cells.loc[cells.instance == f"LC4_{side}", "bodyId"].astype(int).to_numpy()
        t = totals[(totals.visual_side == side) & (totals.roi == f"LO({side})")].set_index("body_id").reindex(ids)
        if t.all_lo_input_synapses.isna().any():
            raise ValueError("A1 lacks an expected body's LO input total.")
        eligible = (t.coverage >= 0.8) & (t.tagged_lo_input_synapses > 0)
        selected = ids[eligible.to_numpy()]
        c = cols[(cols.visual_side == side) & cols.body_id.isin(ids)]
        column_grid = c[key + ["q"]].drop_duplicates().sort_values(["hex1", "hex2"]).reset_index(drop=True)
        matrix = c.pivot(index="body_id", columns=["hex1", "hex2"], values="input_synapses").reindex(
            index=selected, columns=pd.MultiIndex.from_frame(column_grid[["hex1", "hex2"]])).fillna(0).to_numpy(float)
        kernel = matrix / matrix.sum(axis=1, keepdims=True)
        q_col = column_grid.q.to_numpy()
        q_i = kernel @ q_col
        wt = weights[(weights.lc4_soma_side == side) & (weights.dn_soma_side == side)].pivot(
            index="lc4_body_id", columns="dn_type", values="synapses").reindex(index=ids)
        lost = {dn: float(wt.loc[ids[~eligible.to_numpy()], dn].sum() / wt[dn].sum()) for dn in ("DNp02", "DNp11")}
        represented = kernel.sum(axis=0) > 0
        region_lost = any(np.any(q_col * sign > 0) and not np.any((q_col * sign > 0) & represented) for sign in (-1, 1))
        # Coverage cannot certify orientation: source references remain required above.
        usable = len(selected) >= 0.9 * len(ids) and not region_lost
        side_reports[side] = dict(total_cells=len(ids), eligible_cells=len(selected), ready=bool(usable),
                                  excluded_body_ids=ids[~eligible.to_numpy()].tolist(), excluded_weight_fraction=lost,
                                  coverage_quantiles={str(p): None if t.coverage.dropna().empty else float(t.coverage.quantile(p)) for p in (0, .1, .5, .9, 1)},
                                  whole_front_or_back_region_lost=bool(region_lost))
        t = t.reset_index(); t["eligible"] = eligible.to_numpy()
        coverage_rows.append(t)
        if len(selected) == 0:
            continue
        raw = wt.loc[selected, ["DNp02", "DNp11"]].to_numpy(float)
        np.savez_compressed(out / f"prepared_{side}.npz", body_ids=selected, kernel=kernel, column_q=q_col, cell_q=q_i,
                            hex1=column_grid.hex1.to_numpy(), hex2=column_grid.hex2.to_numpy(), raw_weights=raw)
        column_grid.to_csv(out / f"column_coordinates_{side}.csv", index=False)
        centers = pd.DataFrame({"body_id": selected, "visual_side": side, "q_i": q_i})
        centers["input_planar_x"] = kernel @ (column_grid.hex2 - column_grid.hex1).to_numpy()
        centers["input_planar_y"] = kernel @ ((column_grid.hex1 + column_grid.hex2) / np.sqrt(3)).to_numpy()
        for dn in ("DNp01", "DNp02", "DNp04", "DNp11"):
            w = wt.loc[selected, dn].to_numpy(float)
            centers[dn] = w
            rho = spearmanr(q_i, w).statistic
            gradients.append(dict(visual_side=side, target=dn, spearman=None if not np.isfinite(rho) else float(rho), zero_edges=int((w == 0).sum())))
        centers["normalized_difference"] = raw[:, 1] / raw[:, 1].sum() - raw[:, 0] / raw[:, 0].sum()
        rho = spearmanr(q_i, centers.normalized_difference).statistic
        gradients.append(dict(visual_side=side, target="normalized_difference", spearman=None if not np.isfinite(rho) else float(rho), zero_edges=None))
        centers.to_csv(out / f"cell_coordinates_weights_{side}.csv", index=False)
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
        for ax, dn in zip(axes[:2], ("DNp02", "DNp11")):
            ax.scatter(q_i, centers[dn], s=12); ax.set(xlabel="independent q_i", ylabel="synapses", title=f"{side}: {dn}")
        axes[2].scatter(centers.input_planar_x, centers.input_planar_y, c=centers.normalized_difference, s=15, cmap="coolwarm")
        axes[2].set(xlabel="input-kernel planar x", ylabel="input-kernel planar y", title=f"{side}: LC4 normalized weight difference")
        axes[3].scatter(column_grid.hex2 - column_grid.hex1, (column_grid.hex1 + column_grid.hex2) / np.sqrt(3), c=q_col, s=8, cmap="coolwarm", vmin=-1, vmax=1)
        axes[3].set(xlabel="hex2-hex1", ylabel="(hex1+hex2)/sqrt(3)", title=f"{side}: independent column q")
        fig.tight_layout(); fig.savefig(out / f"spatial_gradients_{side}.png", dpi=160); plt.close(fig)
    pd.concat(coverage_rows).to_csv(out / "eligible_coverage.csv", index=False)
    pd.DataFrame(gradients).to_csv(out / "gradient_correlations.csv", index=False)
    shutil.copy2(coordinate_file, out / "coordinate_definition.json")
    write_json(out / "readiness.json", dict(ready=all(s["ready"] for s in side_reports.values()), stage="A2", sides=side_reports,
                                            population="localizable subgroup" if any(s["excluded_body_ids"] for s in side_reports.values()) else "all cached LC4",
                                            formal_B_generated=False))


def run(prepared, config_file, out):
    readiness = json.loads((prepared / "readiness.json").read_text(encoding="utf-8"))
    if not readiness["ready"]:
        raise ValueError("A is not ready; B stimulus generation is forbidden.")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    side_data = {s: dict(np.load(prepared / f"prepared_{s}.npz")) for s in ("L", "R")}
    shutil.copytree(prepared, out / "frozen_A")
    shutil.copy2(config_file, out / "config.json")
    code = out / "code"; code.mkdir()
    for name in ("run_spatial_readout.py", "spatial_models.py", "collect_input_columns.py", "check_spatial_implementation.py", "public_inputs.py", "prepare_public_mapping.py"):
        shutil.copy2(HERE / name, code / name)
    write_json(out / "versions.json", dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__))
    weights, fits, checks = {}, {}, {}
    for side_index, side in enumerate(("L", "R")):
        d = side_data[side]
        weights[side], permutations, degenerate = build_weights(d["raw_weights"], d["cell_q"], side_index)
        np.testing.assert_allclose(d["kernel"].sum(axis=1), 1)
        np.testing.assert_allclose(weights[side]["BIO"].sum(axis=0), 1)
        for name, perm in permutations.items():
            assert not np.array_equal(perm, np.arange(len(perm)))
            np.testing.assert_allclose(weights[side][name], weights[side]["BIO"][perm])
            np.testing.assert_allclose(np.sort(weights[side][name], axis=0), np.sort(weights[side]["BIO"], axis=0))
        np.savez_compressed(out / f"model_weights_{side}.npz", **weights[side], **{k + "_permutation": v for k, v in permutations.items()}, body_ids=d["body_ids"])
        checks[side] = {"smooth_degenerate_columns": degenerate.tolist()}
    # Development and calibration exist before a held-out array is generated.
    for split in ("development", "calibration"):
        spec = config["splits"][split]
        stimuli = make_stimuli(spec["n"], spec["seed"], side_data, config)
        for side, stimulus in stimuli.items():
            np.savez_compressed(out / f"{split}_{side}.npz", **stimulus)
            np.testing.assert_allclose(stimulus["x"][:, 0], stimulus["fields"] @ side_data[side]["kernel"].T)
            checks[side][split + "_x_range"] = [float(stimulus["x"].min()), float(stimulus["x"].max())]
            if split == "calibration":
                fits[side] = fit_models(stimulus["x"][:, 0], stimulus["parameters"][:, 0], side_data[side]["cell_q"], weights[side], config)
                np.testing.assert_array_equal(predict(np.zeros_like(stimulus["x"][:1]), side_data[side]["cell_q"], weights[side], fits[side]), 0)
    write_json(out / "calibration.json", fits)
    write_json(out / "development_ranges.json", checks)
    # The only held-out generation call. Re-running requires a new, absent output directory.
    spec = config["splits"]["heldout"]
    heldout = make_stimuli(spec["n"], spec["seed"], side_data, config)
    predictions, rows = [], []
    for side in ("L", "R"):
        stimulus = heldout[side]
        np.savez_compressed(out / f"heldout_{side}.npz", **stimulus)
        pred = predict(stimulus["x"], side_data[side]["cell_q"], weights[side], fits[side])
        predictions.append(pred)
        target = stimulus["parameters"][:, 0]
        for base_id in range(len(target)):
            for ci, condition in enumerate(CONDITIONS):
                for mi, model in enumerate(MODELS):
                    y = float(pred[base_id, ci, mi])
                    rows.append(dict(base_id=base_id, visual_side=side, condition=condition, model=model, target=float(target[base_id]),
                                     prediction=y, absolute_error=abs(y-target[base_id]), sign_error=bool(np.sign(y) != np.sign(target[base_id])),
                                     no_signal=bool(stimulus["x"][base_id, ci].sum() == 0)))
    predictions = np.stack(predictions, axis=1)
    primary, contrasts, draws = paired_endpoint(predictions, target, config)
    pd.DataFrame(primary, columns=MODELS).rename_axis("base_id").to_csv(out / "primary_per_base.csv")
    pd.DataFrame(contrasts).to_csv(out / "paired_contrasts.csv", index=False)
    np.save(out / "bootstrap_base_ids.npy", draws)
    table = pd.DataFrame(rows); table.to_csv(out / "predictions.csv", index=False)
    summary = table.groupby(["visual_side", "condition", "model"]).agg(mae=("absolute_error", "mean"), sign_error_rate=("sign_error", "mean"), no_signal_rate=("no_signal", "mean")).reset_index()
    summary.to_csv(out / "condition_metrics.csv", index=False)
    pd.DataFrame({"model": MODELS, "primary_mae": primary.mean(axis=0)}).to_csv(out / "primary_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(MODELS, primary.mean(axis=0)); ax.set(ylabel="held-out band MAE", title="All prespecified models"); fig.tight_layout(); fig.savefig(out / "primary_mae.png", dpi=160); plt.close(fig)
    write_json(out / "run_status.json", dict(status="completed", independent_base_stimuli=spec["n"], deterministic_readouts=len(table),
                                             coordinate_scope=readiness["population"], model_names=MODELS, no_closed_loop=True))
    write_json(out / "file_record.json", [{"file": str(p.relative_to(out)), "date": "2026-10-28", "size_bytes": p.stat().st_size}
                                           for p in out.rglob("*") if p.is_file()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("prepare"); a.add_argument("--a1", type=Path, required=True)
    a.add_argument("--coordinates", type=Path, required=True); a.add_argument("--column-coordinates", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = commands.add_parser("run"); b.add_argument("--prepared", type=Path, required=True)
    b.add_argument("--config", type=Path, required=True); b.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.a1, args.coordinates, args.column_coordinates, args.out)
    else:
        run(args.prepared, args.config, args.out)


if __name__ == "__main__":
    main()
