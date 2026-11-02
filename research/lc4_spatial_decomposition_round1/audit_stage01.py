"""Stages 0–1 only: deterministic local inventory and consistency, with no fits."""
import argparse
import gzip
import importlib.metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/spatial_visuomotor_20261028_02"
A0 = ROOT / "research/spatial_visuomotor_20261028/data"
ATOL = 1e-12
EXPECTED = {"L": [-.7533, .7382, .8004], "R": [-.8516, .7888, .8890]}
sys.dont_write_bytecode = True


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(out):
    out.mkdir(parents=True, exist_ok=False)
    checks, inventory, statistics, correlations = [], [], [], []

    def require(condition, name, detail=None):
        checks.append(dict(check=name, status="PASS" if bool(condition) else "FAIL", detail=detail))
        if not condition:
            raise ValueError(name)

    def close(actual, expected, name):
        error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        require(np.isfinite(error) and error <= ATOL, name, dict(max_absolute_difference=error, tolerance=ATOL))
        return error

    def record(path, role):
        require(path.is_file(), "required_file: " + str(path.relative_to(ROOT)))
        inventory.append(dict(file=path.relative_to(ROOT).as_posix(), role=role, size_bytes=path.stat().st_size, observed_date="2026-10-28"))

    try:
        for rel, role in [
            ("report.md", "original complete report"), ("config.json", "batch configuration"),
            ("coordinate_definition.json", "independent coordinate definition"),
            ("metadata_correction.json", "documented unknown-value correction"),
            ("provenance.json", "source and execution scope"), ("source_record.json", "source inventory"),
            ("b_01/config.json", "configuration frozen for the formal run"),
            ("b_01/versions.json", "formal numerical environment"), ("versions.json", "full acquisition environment"),
            ("sources/project_experiment_plan.md", "archived original protocol"),
            ("a1_public/lc4_input_columns.csv", "native per-cell per-column counts"),
            ("a1_public/lc4_input_coverage.csv", "coverage and unknown metadata"),
            ("a1_public/lc4_lo_input_sites.csv", "real LO input sites, 8 nm units"),
            ("a1_public/body_annotation_comparison.csv", "complete body/side comparison"),
            ("a1_public/post_count_comparison.csv", "complete native post-site comparison"),
            ("a1_public/sources/synapses_info.json", "binary source schema / ROI labels"),
            ("b_01/frozen_A/coordinate_definition.json", "coordinate definition consumed by B"),
            ("b_01/frozen_A/eligible_coverage.csv", "corrected frozen coverage"),
            ("sources/body-annotations-male-cns-v1.0-minconf-0.5.feather", "official v1.0 identity annotation"),
        ]:
            record(BASE / rel, role)
        for name in ["spatial_models.py", "run_spatial_readout.py", "public_inputs.py", "prepare_public_mapping.py"]:
            record(BASE / "b_01/code" / name, "executed source snapshot (not executed in this audit)")
        for path in [A0 / "cells.csv", A0 / "lc4_dn_weights.csv", ROOT / "connectome/malecns_subgraph.json",
                     ROOT / "research/spatial_visuomotor_20261028/experiment_plan.md", ROOT / "pyproject.toml"]:
            record(path, "existing source / current declaration")
        for side, eye in [("L", "left"), ("R", "right")]:
            for rel in [f"preparation/prepared_{side}.npz", f"b_01/frozen_A/prepared_{side}.npz",
                        f"preparation/cell_coordinates_weights_{side}.csv", f"preparation/column_coordinates_{side}.csv",
                        f"b_01/model_weights_{side}.npz", f"independent_grid_{side}.csv",
                        f"a1_public/sources/LO_{side}_column_properties.json",
                        f"sources/eyemap_archive_pqxyztp_{eye}.xlsx"]:
                record(BASE / rel, "side-specific inputs / coordinates / weights")
        cells = pd.read_csv(A0 / "cells.csv")
        lc4 = cells[cells.type == "LC4"]
        weights = pd.read_csv(A0 / "lc4_dn_weights.csv")
        columns = pd.read_csv(BASE / "a1_public/lc4_input_columns.csv")
        coverage = pd.read_csv(BASE / "a1_public/lc4_input_coverage.csv")
        sites = pd.read_csv(BASE / "a1_public/lc4_lo_input_sites.csv")
        official = pd.read_feather(BASE / "sources/body-annotations-male-cns-v1.0-minconf-0.5.feather")
        arrays = {s: dict(np.load(BASE / f"b_01/frozen_A/prepared_{s}.npz", allow_pickle=False)) for s in ("L", "R")}
        shapes = {s: {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in d.items()} for s, d in arrays.items()}
        environment = dict(python=platform.python_version(), **{p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandas", "matplotlib", "pyarrow", "openpyxl", "mmh3")})
        (out / "stage0_inventory.json").write_text(json.dumps(dict(status="PASS", files=inventory, shapes=shapes, environment=environment, missing_files=[], new_models_run=0), indent=2), encoding="utf-8")
        print("Stage 0 PASS: real data and frozen source located; no model fit.", flush=True)

        require(len(lc4) == 126 and lc4.somaSide.value_counts().to_dict() == {"L": 71, "R": 55}, "126 LC4, L=71, R=55")
        require(cells.bodyId.is_unique, "unique body IDs")
        require(set(lc4.instance) == {"LC4_L", "LC4_R"} and (lc4.instance == "LC4_" + lc4.somaSide).all(), "instance and side agree")
        live = official[official.type == "LC4"].set_index("bodyId")
        require(set(live.index) == set(lc4.bodyId), "complete official identity set, no intersection")
        for field in ("instance", "somaSide"):
            require(np.array_equal(live.loc[lc4.bodyId, field], lc4[field]), "official " + field + " agrees")
        require(set(columns.body_id) == set(lc4.bodyId) == set(sites.body_id), "all raw input identities retained")
        require(not columns.duplicated(["body_id", "visual_side", "roi", "hex1", "hex2"]).any(), "unique body-column records")
        require((columns.input_synapses > 0).all() and (columns.input_synapses % 1 == 0).all(), "positive integer input counts")
        require(not sites.duplicated(["body_id", "x", "y", "z"]).any(), "native input sites unique by body and xyz")
        require((sites[["conf_pre", "conf_post"]] >= .5).all().all(), "published confidence selection preserved")
        require(coverage.tagged_without_author_partner.isna().all(), "native partner-predicate metadata stays unknown")
        require(not coverage.duplicated(["body_id", "visual_side", "roi"]).any(), "coverage keys unique")
        require(read_json(BASE / "coordinate_definition.json") == read_json(BASE / "b_01/frozen_A/coordinate_definition.json"), "batch and frozen coordinate definitions equal")
        require(read_json(BASE / "config.json") == read_json(BASE / "b_01/config.json"), "batch and frozen B configurations equal")
        old_env = read_json(BASE / "b_01/versions.json")
        require(all(environment[k] == v for k, v in old_env.items()), "numerical environment matches formal run", old_env)
        dn_cells = cells[cells.type.isin(["DNp01", "DNp02", "DNp04", "DNp11"])]
        require(len(dn_cells) == 8 and len(weights) == 126*8 and not weights.duplicated(["lc4_body_id", "dn_body_id"]).any(), "complete unique 126 by 8 historical weights")
        require(set(zip(weights.lc4_body_id, weights.dn_body_id)) == {(i, j) for i in lc4.bodyId for j in dn_cells.bodyId}, "no missing weight pairs; no zero imputation")
        graph = read_json(ROOT / "connectome/malecns_subgraph.json")
        require(graph["dataset"] == "male-cns:v1.0", "raw weight dataset version")
        nodes = {r["bodyId"]: r for r in graph["neurons"]}
        edges = {(r["pre"], r["post"]): r["weight"] for r in graph["connections"]}
        absent_edges = 0
        for row in weights.itertuples():
            pair = (row.lc4_body_id, row.dn_body_id)
            if pair in edges:
                if row.synapses != edges[pair]:
                    raise ValueError(f"Source weight mismatch for {pair}")
            else:
                if row.synapses != 0:
                    raise ValueError(f"Unrecorded source pair was not zero: {pair}")
                absent_edges += 1
            if not (nodes[row.lc4_body_id]["type"] == "LC4" and nodes[row.dn_body_id]["type"] == row.dn_type
                    and nodes[row.lc4_body_id]["somaSide"] == row.lc4_soma_side
                    and nodes[row.dn_body_id]["somaSide"] == row.dn_soma_side):
                raise ValueError(f"Source direction or side mismatch for {pair}")
        require((weights.synapses >= 0).all() and (weights.synapses % 1 == 0).all(), "all 1008 counts, directions, sides and historical zeros match source")
        info = read_json(BASE / "a1_public/sources/synapses_info.json")
        prop = next(p for p in info["properties"] if p["id"] == "primary_roi")
        roi_ids = dict(zip(prop["enum_labels"], prop["enum_values"]))
        # Only call this pure decoder, never the module's reader.get() or CLI.
        spec = importlib.util.spec_from_file_location("lc4_frozen_native_decoder", BASE / "b_01/code/public_inputs.py")
        decoder = importlib.util.module_from_spec(spec); spec.loader.exec_module(decoder)
        post_counts = pd.read_csv(BASE / "a1_public/post_count_comparison.csv").set_index("body_id")
        require(set(post_counts.index) == set(lc4.bodyId), "complete post-count identities")
        frozen_coverage = pd.read_csv(BASE / "b_01/frozen_A/eligible_coverage.csv")
        require(frozen_coverage.tagged_without_author_partner.isna().all(), "corrected frozen unknown metadata preserved")
        lc4_by_id = lc4.set_index("bodyId")
        for side, eye, count, ncol in [("L", "left", 71, 867), ("R", "right", 55, 875)]:
            d = arrays[side]; ids = d["body_ids"]
            require(np.array_equal(ids, lc4.loc[lc4.somaSide == side, "bodyId"]), side + ": frozen body identities and order")
            require(d["kernel"].shape == (count, ncol) and d["raw_weights"].shape == (count, 2), side + ": matrix shapes")
            require(all(np.isfinite(v).all() for v in d.values()) and (d["kernel"] >= 0).all(), side + ": finite arrays and nonnegative K")
            with np.load(BASE / f"preparation/prepared_{side}.npz", allow_pickle=False) as current:
                require(all(np.array_equal(v, current[k]) for k, v in d.items()), side + ": preparation equals every frozen array")
            norm_error = close(d["kernel"].sum(axis=1), np.ones(count), side + ": row-normalized K")
            h = d["hex2"] - d["hex1"] - 1
            q_column = np.where(h < 0, h / 16, h / 18)
            q_error = close(d["column_q"], q_column, side + ": historical column q formula")
            require(q_column.min() == -1 and q_column.max() == 1, side + ": unchanged full grid boundaries")
            qi_error = close(d["cell_q"], d["kernel"] @ q_column, side + ": q_i equals K-weighted column q")
            old_grid = pd.read_csv(BASE / f"preparation/column_coordinates_{side}.csv")
            require(np.array_equal(old_grid[["hex1", "hex2"]], np.column_stack([d["hex1"], d["hex2"]])), side + ": ordered column identities")
            close(old_grid.q, q_column, side + ": coordinate CSV agrees")
            c = columns[columns.visual_side == side]
            require(set(c.body_id) == set(ids) and (c.roi == f"LO({side})").all(), side + ": input side and ROI")
            rows = pd.Index(ids).get_indexer(c.body_id)
            cols = pd.MultiIndex.from_arrays([d["hex1"], d["hex2"]]).get_indexer(pd.MultiIndex.from_frame(c[["hex1", "hex2"]]))
            require((rows >= 0).all() and (cols >= 0).all(), side + ": every observed bin matches K")
            t = coverage[(coverage.visual_side == side) & (coverage.roi == f"LO({side})")].set_index("body_id").loc[ids]
            total = c.groupby("body_id").input_synapses.sum().loc[ids].to_numpy()
            require(np.array_equal(total, t.all_lo_input_synapses) and np.array_equal(total, t.tagged_lo_input_synapses), side + ": native totals and coverage agree")
            k_error = close(d["kernel"][rows, cols], c.input_synapses.to_numpy() / total[rows], side + ": K equals native input fractions")
            require(np.count_nonzero(d["kernel"]) == len(c), side + ": exact observed support; no invented bins")
            props = read_json(BASE / f"a1_public/sources/LO_{side}_column_properties.json")["inline"]
            labels = next(p["values"] for p in props["properties"] if p["id"] == "label")
            label_map = {int(i): tuple(map(int, text.split(","))) for i, text in zip(props["ids"], labels)}
            ss = sites[sites.visual_side == side].copy()
            require(set(ss.body_id) == set(ids) and (ss.roi_id == roi_ids[f"LO({side})"]).all(), side + ": native site side and ROI")
            require(ss.column_label.isin(label_map).all(), side + ": all native column labels identified")
            ss["hex1"] = ss.column_label.map(lambda x: label_map[x][0]); ss["hex2"] = ss.column_label.map(lambda x: label_map[x][1])
            raw_counts = ss.groupby(["body_id", "hex1", "hex2"]).size().rename("site_count").reset_index()
            joined = c.merge(raw_counts, how="outer", on=["body_id", "hex1", "hex2"], indicator=True, validate="one_to_one")
            require((joined["_merge"] == "both").all() and (joined.input_synapses == joined.site_count).all(), side + ": every column count reproduced from native sites")
            for body in ids:
                path = BASE / f"a1_public/body_post_cache/{int(body)}.bin.gz"
                record(path, "original compressed per-body native input")
                native, _ = decoder.decode_lines(gzip.decompress(path.read_bytes()), info)
                if not (native["body_post_u32"] == body).all():
                    raise ValueError(f"Native target mismatch for {body}")
                native = native[(native["conf_pre"] >= .5) & (native["conf_post"] >= .5)]
                _, first = np.unique(native["post_xyz"], axis=0, return_index=True)
                native = native[np.sort(first)]
                if len(native) != int(lc4_by_id.loc[body, "post"]) or len(native) != int(post_counts.loc[body, "public_unique_post_sites"]):
                    raise ValueError(f"Full native input count mismatch for {body}")
                native = native[native["primary_roi"] == roi_ids[f"LO({side})"]]
                exported = ss[ss.body_id == body]
                a = np.column_stack([native["post_xyz"], native["optic_column"], native["body_pre_u32"]])
                b = exported[["x", "y", "z", "column_label", "body_pre"]].to_numpy()
                order = lambda x: np.lexsort((x[:, 2], x[:, 1], x[:, 0]))
                if len(a) != len(b) or not np.array_equal(a[order(a)], b[order(b)]):
                    raise ValueError(f"Native/exported LO sites mismatch for {body}")
            require(True, side + ": all original payload targets, post counts, xyz, column and upstream IDs match exports")
            table = pd.read_csv(BASE / f"preparation/cell_coordinates_weights_{side}.csv").set_index("body_id").loc[ids]
            require((table.visual_side == side).all(), side + ": cell-coordinate table side labels")
            close(table.q_i, d["cell_q"], side + ": cell CSV q agrees")
            raw = weights[(weights.lc4_soma_side == side) & (weights.dn_soma_side == side) & weights.dn_type.isin(["DNp02", "DNp11"])].pivot(index="lc4_body_id", columns="dn_type", values="synapses").loc[ids, ["DNp02", "DNp11"]].to_numpy()
            require(np.array_equal(raw, d["raw_weights"]) and np.array_equal(raw, table[["DNp02", "DNp11"]]), side + ": raw weights equal body-linked historical counts")
            bio = raw / raw.sum(axis=0, keepdims=True)
            with np.load(BASE / f"b_01/model_weights_{side}.npz", allow_pickle=False) as saved:
                require(np.array_equal(saved["body_ids"], ids), side + ": BIO source identities")
                close(saved["BIO"], bio, side + ": BIO same-side per-target column normalization")
            difference = bio[:, 1] - bio[:, 0]
            close(table.normalized_difference, difference, side + ": historical normalized difference")
            grid = pd.read_csv(BASE / f"independent_grid_{side}.csv")
            atlas = pd.read_excel(BASE / f"sources/eyemap_archive_pqxyztp_{eye}.xlsx")
            require((atlas.hex1 == atlas.q + 18).all() and (atlas.hex2 == atlas.p + 19).all(), side + ": author lattice offsets unchanged")
            has_vector = pd.MultiIndex.from_frame(grid[["hex1", "hex2"]]).isin(pd.MultiIndex.from_frame(atlas[["hex1", "hex2"]]))
            require(np.array_equal(has_vector, grid.direct_viewing_vector_available), side + ": peripheral missing viewing vectors preserved")
            flags = grid.set_index(["hex1", "hex2"]).direct_viewing_vector_available.loc[pd.MultiIndex.from_frame(c[["hex1", "hex2"]])].to_numpy()
            for index, target in enumerate(["DNp02", "DNp11", "normalized_difference"]):
                observed = float(spearmanr(d["cell_q"], raw[:, index] if index < 2 else difference).statistic)
                require(abs(observed - EXPECTED[side][index]) <= .00005 + ATOL, side + ": historical rounded Spearman " + target)
                correlations.append(dict(visual_side=side, target=target, observed=observed, historical_rounded=EXPECTED[side][index], difference=observed-EXPECTED[side][index]))
            statistics.append(dict(visual_side=side, cells=count, columns=ncol, nonzero_kernel_bins=len(c), native_lo_sites=int(total.sum()),
                                   kernel_sum_max_error=norm_error, kernel_from_counts_max_error=k_error, column_q_max_error=q_error, cell_q_max_error=qi_error,
                                   w02_total=int(raw[:, 0].sum()), w11_total=int(raw[:, 1].sum()), w02_zero_edges=int((raw[:, 0] == 0).sum()), w11_zero_edges=int((raw[:, 1] == 0).sum()),
                                   peripheral_columns_without_viewing_vector=int((~has_vector).sum()), peripheral_input_sites_without_viewing_vector=int(c.loc[~flags, "input_synapses"].sum())))
        pd.DataFrame(correlations).to_csv(out / "spearman_consistency.csv", index=False)
        pd.DataFrame(statistics).to_csv(out / "data_consistency.csv", index=False)
        (out / "source_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
        status = dict(stage0="PASS", stage1="PASS", status="waiting_for_continue_stage_2", can_prepare_stage2=True,
                      new_fits=0, new_random_operations=0, new_stimuli=0, new_permutations=0, historical_absent_weight_pairs_verified=absent_edges,
                      tolerance_absolute=ATOL, historical_rounded_correlation_tolerance=.00005 + ATOL, environment=environment)
        print(json.dumps(dict(**status, data=statistics, correlations=correlations), indent=2), flush=True)
    except (ValueError, AssertionError) as exc:
        status = dict(stage0="PASS" if (out / "stage0_inventory.json").exists() else "FAIL", stage1="FAIL", reason=str(exc), can_prepare_stage2=False)
        print(json.dumps(status), flush=True)
    (out / "stage1_checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out / "audit_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out)
    raise SystemExit(0 if result.get("stage1") == "PASS" else 1)
