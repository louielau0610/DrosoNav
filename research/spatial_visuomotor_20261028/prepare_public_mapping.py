"""Certify native public A1 and independently define normalized column-grid q.

This file intentionally does not open LC4->DN weights. Author eyemap p/q are
lattice coordinates, distinct from this experiment's scalar q.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    batch = args.batch
    a1 = batch / "a1_public"
    sources = batch / "sources"
    counts = pd.read_csv(a1 / "post_count_comparison.csv")
    assert len(counts) == 126 and (counts.difference == 0).all()
    annotations = pd.read_feather(sources / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    current = annotations[annotations.type == "LC4"][["bodyId", "type", "instance", "somaSide"]].rename(columns={"bodyId": "body_id", "somaSide": "soma_side"})
    cached = pd.read_csv(HERE / "data/cells.csv")
    cached = cached[cached.type == "LC4"].rename(columns={"bodyId": "body_id", "instance": "cached_instance", "somaSide": "cached_soma_side"})
    comparison = cached[["body_id", "cached_instance", "cached_soma_side"]].merge(current, how="outer", on="body_id", indicator=True)
    comparison["annotation_matches"] = (comparison.cached_instance == comparison.instance) & (comparison.cached_soma_side == comparison.soma_side)
    assert (comparison["_merge"] == "both").all() and comparison.annotation_matches.all()
    comparison.to_csv(a1 / "body_annotation_comparison.csv", index=False)
    current.to_csv(a1 / "queried_neurons.csv", index=False)
    status = json.loads((a1 / "access_status.json").read_text(encoding="utf-8"))
    status.update(status="acquired", equivalence="All 126 complete unique post-site totals and LC4 body/instance/soma annotations match the frozen source. Input columns come from the official v1.0 native annotation index.",
                  partner_definition="Native input sites retained regardless of upstream annotation; author m:Neuron partner filter is not applied. These are real additional inputs, not inferred sites; upstream annotation coverage is reported separately.")
    status.pop("unresolved", None)
    (a1 / "access_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    column_rows, side_definitions, orientation = [], {}, []
    actual_inputs = pd.read_csv(a1 / "lc4_input_columns.csv")
    for side, eye in (("L", "left"), ("R", "right")):
        atlas = pd.read_excel(sources / f"eyemap_archive_pqxyztp_{eye}.xlsx")
        assert (atlas.hex1 == atlas.q + 18).all()
        assert (atlas.hex2 == atlas.p + 19).all()
        assert not atlas.duplicated(["hex1", "hex2"]).any()
        np.testing.assert_allclose(np.linalg.norm(atlas[["x", "y", "z"]], axis=1), 1, atol=1e-12)
        # Published centered lattice: V/central meridian is p=q. Its numerical
        # realization is now bridged to MaleCNS olHex by the author's own table.
        atlas["grid_h"] = atlas.p - atlas.q
        atlas["same_side_azimuth_deg"] = atlas.phi * (-1 if side == "L" else 1)
        equatorial = atlas[atlas.z.abs() < .15]
        anterior = equatorial.loc[equatorial.grid_h < 0, "same_side_azimuth_deg"].median()
        posterior = equatorial.loc[equatorial.grid_h > 0, "same_side_azimuth_deg"].median()
        # Verify a predeclared anatomical sign; never choose or reverse it using W.
        assert posterior > anterior
        rho = float(spearmanr(equatorial.grid_h, equatorial.same_side_azimuth_deg).statistic)
        properties = json.loads((a1 / "sources" / f"LO_{side}_column_properties.json").read_text(encoding="utf-8"))["inline"]
        labels = next(p["values"] for p in properties["properties"] if p["id"] == "label")
        grid = pd.DataFrame([list(map(int, label.split(","))) for label in labels], columns=["hex1", "hex2"])
        grid["grid_h"] = grid.hex2 - grid.hex1 - 1
        low, high = int(grid.grid_h.min()), int(grid.grid_h.max())
        assert low < 0 < high
        grid["q"] = np.where(grid.grid_h < 0, grid.grid_h / -low, grid.grid_h / high)
        grid["visual_side"] = side; grid["roi"] = f"LO({side})"
        # Retain atlas missing directions explicitly. q is the independently
        # oriented normalized grid axis, not an interpolated viewing angle.
        grid["direct_viewing_vector_available"] = pd.MultiIndex.from_frame(grid[["hex1", "hex2"]]).isin(pd.MultiIndex.from_frame(atlas[["hex1", "hex2"]]))
        grid.to_csv(batch / f"independent_grid_{side}.csv", index=False)
        column_rows.append(grid)
        atlas["visual_side"] = side
        atlas.rename(columns={"q": "author_lattice_q"}).to_csv(batch / f"author_viewing_map_{side}.csv", index=False)
        inputs = actual_inputs[actual_inputs.visual_side == side].merge(grid, on=["hex1", "hex2", "visual_side", "roi"], validate="many_to_one")
        missing_direction_sites = int(inputs.loc[~inputs.direct_viewing_vector_available, "input_synapses"].sum())
        orientation.append(dict(visual_side=side, independent_equatorial_points=len(equatorial), grid_h_vs_same_side_azimuth_spearman=rho,
                                anterior_half_median_azimuth_deg=float(anterior), posterior_half_median_azimuth_deg=float(posterior),
                                official_lo_columns=len(grid), direct_viewing_vector_columns=int(grid.direct_viewing_vector_available.sum()),
                                native_input_sites_without_direct_viewing_vector=missing_direction_sites,
                                all_input_columns_have_independently_oriented_grid_q=bool(inputs.q.notna().all())))
        side_definitions[side] = dict(roi=f"LO({side})", anterior_reference=f"Author MaleCNS {eye} viewing table: negative p-q points have smaller same-eye azimuth than positive p-q points; verified in the equatorial band without output weights.",
                                     posterior_reference="Positive p-q follows posterior viewing locations in the independent table.",
                                     central_meridian_reference="Centered anatomical grid meridian p=q (V axis through p=q=0), bridged by author table hex1=q_lattice+18, hex2=p+19; grid meridian, not a geographical longitude or 90-degree body meridian.",
                                     anterior_boundary=low, posterior_boundary=high,
                                     transform_formula=f"h=hex2-hex1-1; q=h/{-low} if h<0 else h/{high}",
                                     side_relationship="Separate author left/right tables share p/q-to-hex offsets. Viewing azimuth changes sign across eyes; increasing grid h is posterior on both. No body-coordinate mirroring assumed.",
                                     units="normalized anatomical column-grid position; not degrees",
                                     eye_map_dataset="eyemap_mcns_f20240701", eye_map_date="2024-07-01",
                                     optical_map_limit="No physiological RF, no individual MaleCNS eye scan, and no viewing-vector imputation for atlas-unmatched peripheral columns; only established grid h applies there.")
    pd.concat(column_rows).to_csv(batch / "column_coordinates.csv", index=False)
    pd.DataFrame(orientation).to_csv(batch / "independent_orientation_checks.csv", index=False)
    definition = dict(date="2026-10-28", dataset="male-cns:v1.0", status="ready", coordinate_kind="independently oriented normalized anatomical grid; optical mapping remains an approximation",
                      column_coordinate_definition="Official LO(L) v3 / LO(R) v8 labeled hex grids; p=hex2-19 and q_lattice=hex1-18 confirmed rowwise against author MaleCNS atlas.",
                      independent_sources=["https://github.com/artxz/eyemap-archive", "https://www.nature.com/articles/s41586-025-09276-5", "https://github.com/reiserlab/male-drosophila-visual-system-connectome-code/blob/main/docs/coordinate-systems.md"],
                      normalization="Separate anterior/posterior boundaries from all official LO columns on each side, independent of LC4->DN weights or performance.",
                      central_reference="Anatomical grid central meridian, not front sagittal plane; central meridian differs from a geographical eye meridian as Zhao et al. explain.",
                      sources_frozen_before_output_weight_analysis=True, sides=side_definitions)
    (batch / "coordinate_definition.json").write_text(json.dumps(definition, indent=2), encoding="utf-8")
    print(json.dumps(dict(A1=status["status"], coordinate_definition=definition["status"], orientation=orientation), indent=2))


if __name__ == "__main__":
    main()
