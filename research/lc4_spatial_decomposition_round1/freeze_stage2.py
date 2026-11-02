"""Freeze data, splits, q-only graph and fixed correspondence nulls before fitting."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def freeze(batch):
    config = json.loads((batch / "stage2/config.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / config["audit_source"]).read_text(encoding="utf-8"))
    if audit["stage0"] != "PASS" or audit["stage1"] != "PASS":
        raise ValueError("Required stage 0-1 audit did not pass.")
    data_dir = batch / "data"; data_dir.mkdir(exist_ok=False)
    plan_dir = batch / "stage2/design"; plan_dir.mkdir(exist_ok=False)
    assignment_rows, records = [], []
    for side_index, side in enumerate(config["sides"]):
        source = ROOT / config["data_source"] / f"prepared_{side}.npz"
        with np.load(source, allow_pickle=False) as saved:
            d = dict(saved)
        ids, q = d["body_ids"], d["cell_q"]
        n = len(ids)
        assert n == {"L": 71, "R": 55}[side] and len(np.unique(ids)) == n
        assert np.isfinite(q).all() and (d["raw_weights"] >= 0).all()
        np.testing.assert_allclose(d["kernel"].sum(axis=1), 1, atol=1e-12, rtol=0)
        # Exact array copy preserves all pre-existing input contracts.
        shutil.copy2(source, data_dir / source.name)
        folds = config["cv"]["folds"]
        repeat_count = config["cv"]["random_repeats"]
        random_folds = np.empty((repeat_count, n), dtype=int)
        for repeat in range(repeat_count):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([config["cv"]["random_seed"], side_index, repeat])))
            for fold, idx in enumerate(np.array_split(rng.permutation(n), folds)):
                random_folds[repeat, idx] = fold
        order = np.lexsort((ids, q))
        spatial_folds = np.empty(n, dtype=int)
        bins = np.empty(n, dtype=int)
        for fold, idx in enumerate(np.array_split(order, folds)):
            spatial_folds[idx] = fold
        for bin_id, idx in enumerate(np.array_split(order, config["permutations"]["spatial_bins"])):
            bins[idx] = bin_id
        count = config["permutations"]["per_type_per_side"]
        global_maps = np.empty((count, n), dtype=int)
        local_maps = np.empty((count, n), dtype=int)
        for i in range(count):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([config["permutations"]["global_seed"], side_index, i])))
            global_maps[i] = rng.permutation(n)
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([config["permutations"]["within_bin_seed"], side_index, i])))
            local_maps[i] = np.arange(n)
            for bin_id in range(config["permutations"]["spatial_bins"]):
                idx = np.flatnonzero(bins == bin_id)
                local_maps[i, idx] = rng.permutation(idx)
        distances = np.abs(q[:, None] - q[None, :])
        np.fill_diagonal(distances, np.inf)
        adjacency = np.zeros((n, n), dtype=np.uint8)
        for i in range(n):
            nearest = np.lexsort((ids, distances[i]))[:config["residual_graph"]["nearest_neighbors"]]
            adjacency[i, nearest] = 1
        adjacency = np.maximum(adjacency, adjacency.T)
        # These validate the new design, not the already audited raw data again.
        for mapping in (global_maps, local_maps):
            assert np.all(np.sort(mapping, axis=1) == np.arange(n))
        assert np.all(bins[local_maps] == bins[None, :])
        assert np.array_equal(adjacency, adjacency.T) and not np.diag(adjacency).any()
        assert (adjacency.sum(axis=1) >= config["residual_graph"]["nearest_neighbors"]).all()
        for scheme, repeats in [("random", random_folds), ("spatial", spatial_folds[None, :])]:
            for repeat, fold_ids in enumerate(repeats):
                assert set(fold_ids) == set(range(folds))
                test_seen = np.zeros(n, dtype=int)
                for fold in range(folds):
                    test = fold_ids == fold; train = ~test
                    assert not np.any(test & train) and test.any() and train.sum() >= 4
                    test_seen[test] += 1
                assert np.all(test_seen == 1)
                for i, body_id in enumerate(ids):
                    assignment_rows.append(dict(visual_side=side, body_id=int(body_id), q=float(q[i]), scheme=scheme, repeat=repeat, fold=int(fold_ids[i]), spatial_bin=int(bins[i])))
        np.savez_compressed(plan_dir / f"design_{side}.npz", body_ids=ids, q=q, random_folds=random_folds,
                            spatial_folds=spatial_folds, spatial_bins=bins, adjacency=adjacency,
                            global_permutations=global_maps, within_bin_permutations=local_maps)
        records.append(dict(visual_side=side, cells=n, random_repeats=repeat_count, folds=folds,
                            global_permutations=count, within_bin_permutations=count,
                            graph_directed_edge_sum=int(adjacency.sum()),
                            source=source.relative_to(ROOT).as_posix(), source_size_bytes=source.stat().st_size))
    pd.DataFrame(assignment_rows).to_csv(plan_dir / "fold_assignments.csv", index=False)
    status = dict(date="2026-10-28", stage2="PASS", config_frozen_before_real_weight_fits=True,
                  actual_design_arrays_saved=True, real_weight_fits=0, sides=records,
                  authorization="Latest user instruction authorizes continuous stages 2-4; no additional routine pause.")
    (batch / "stage2/freeze_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.batch)
