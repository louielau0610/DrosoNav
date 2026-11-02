"""Bounded structural design measurements; no graph mutation or model advance."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import re
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def swap_feasibility(raw, effective, source, target, mode):
    """Count legal one-switch proposals in the specified block, without switching."""
    i, j = np.nonzero(raw[np.ix_(source, target)])
    edges = [(int(source[a]), int(target[b])) for a, b in zip(i, j)]
    buckets = defaultdict(list)
    for n, (u, v) in enumerate(edges):
        key = ((float(raw[u, v]),) if mode == "raw" else
               (float(effective[u, v]),) if mode == "effective" else
               (float(raw[u, v]), float(effective[u, v])))
        buckets[key].append(n)
    proposals, movable = 0, set()
    for members in buckets.values():
        for p, a in enumerate(members):
            u, v = edges[a]
            for b in members[p + 1:]:
                x, y = edges[b]
                if u != x and v != y and raw[x, v] == 0 and raw[u, y] == 0:
                    proposals += 1
                    movable.update((a, b))
    return dict(mode=mode, legal_single_swaps=proposals, movable_block_edges=len(movable),
                block_edges=len(edges), buckets=len(buckets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), out / "structure_candidate_probe.py")
    data = json.loads((ROOT / "connectome/malecns_subgraph.json").read_text())
    neurons = data["neurons"]
    with np.load(ROOT / "results/malecns_history_v1/q2_cx_20261026_02/graph_O.npz") as graph:
        types, sides, signs = graph["type"], graph["side"], graph["sign"]
        assert np.array_equal([n["bodyId"] for n in neurons], graph["body_id"])
        assert np.array_equal([n["type"] for n in neurons], types)
        raw = np.zeros((len(neurons), len(neurons)))
        effective = np.zeros_like(raw)
        raw[graph["pre"], graph["post"]] = graph["raw_count"]
        effective[graph["pre"], graph["post"]] = graph["effective_weight"]
    def indices(t):
        return np.flatnonzero(types == t)
    epg, delta, pfl = indices("EPG"), indices("Delta7"), indices("PFL3")
    dn_l = np.flatnonzero((types == "DNa02") & (sides == "L"))
    dn_r = np.flatnonzero((types == "DNa02") & (sides == "R"))
    mapping = []
    phase = []
    for i in epg:
        match = re.search(r"_([LR])(\d+)", neurons[i]["instance"])
        assert match
        value = 2 * np.pi * ((int(match[2]) - 1) / 8) + (np.pi / 8 if match[1] == "R" else 0)
        phase.append(value)
        mapping.append(dict(index=int(i), body_id=neurons[i]["bodyId"], instance=neurons[i]["instance"],
                            phase_rad=float(value), phase_source="existing PB-label input convention"))
    phase = np.array(phase)
    direct = raw[np.ix_(epg, pfl)]
    direct_normalized = direct / np.maximum(direct.sum(axis=0), 1)
    epg_delta = raw[np.ix_(epg, delta)]
    delta_pfl = raw[np.ix_(delta, pfl)]
    a = epg_delta / np.maximum(epg_delta.sum(axis=0), 1)
    b = delta_pfl / np.maximum(delta_pfl.sum(axis=0), 1)
    via_delta = a @ b
    vec = (direct_normalized * np.exp(1j * phase[:, None])).sum(axis=0)
    indirect_vec = -(via_delta * np.exp(1j * phase[:, None])).sum(axis=0)
    roles = []
    for j, i in enumerate(pfl):
        match = re.search(r"_([LR])(\d+)_C(\d+)", neurons[i]["instance"])
        left, right = float(raw[i, dn_l].sum()), float(raw[i, dn_r].sum())
        role = "L" if left > right else "R" if right > left else "tie" if left else "none"
        denominator = raw[:, i].sum()
        roles.append(dict(index=int(i), body_id=neurons[i]["bodyId"], instance=neurons[i]["instance"],
            soma_side=neurons[i]["somaSide"] or "?", PB_side=match[1] if match else "?",
            PB_column=int(match[2]) if match else "", FB_column=int(match[3]) if match else "",
            irregular="irreg" in neurons[i]["instance"], DN_projection_side=role,
            DNa02_L_raw=left, DNa02_R_raw=right,
            EPG_input_fraction=float(direct[:, j].sum() / denominator),
            Delta7_input_fraction=float(delta_pfl[:, j].sum() / denominator),
            direct_input_centroid_deg=float(np.rad2deg(np.angle(vec[j]))),
            direct_concentration=float(abs(vec[j])),
            signed_twohop_centroid_deg=float(np.rad2deg(np.angle(indirect_vec[j]))),
            twohop_concentration=float(abs(indirect_vec[j]))))
    write_csv(out / "PFL3_roles.csv", roles)
    write_csv(out / "EPG_input_coordinates.csv", mapping)
    pairs = [("EPG", "PFL3"), ("Delta7", "PFL3"), ("PFNd", "hDeltaB"),
             ("PFNv", "hDeltaB"), ("PFNd", "hDeltaC"), ("PFNv", "hDeltaC"),
             ("hDeltaB", "PFL3"), ("hDeltaC", "PFL3"), ("LC4", "DNp01"), ("LPLC2", "DNp01")]
    blocks = []
    for source, target in pairs:
        src, dst = indices(source), indices(target)
        values = raw[np.ix_(src, dst)]
        denom = raw[:, dst].sum(axis=0)
        fraction = values.sum(axis=0) / np.maximum(denom, 1)
        blocks.append(dict(source=source, target=target, raw_weight_sum=float(values.sum()),
            target_cells=len(dst), targets_with_input=int(np.count_nonzero(values.sum(axis=0))),
            target_input_fraction_min=float(fraction.min()), target_input_fraction_max=float(fraction.max()),
            model_source_signs="/".join(str(x) for x in np.unique(signs[src]))))
    write_csv(out / "candidate_blocks.csv", blocks)
    feasible = [dict(source=t, target="PFL3", **swap_feasibility(raw, effective, indices(t), pfl, mode))
                for t in ("EPG", "Delta7") for mode in ("raw", "effective", "joint")]
    write_csv(out / "targeted_null_feasibility.csv", feasible)
    recurrent = []
    for t in ("PEN_a(PEN1)", "PEN_b(PEN2)"):
        pen = indices(t)
        forward = raw[np.ix_(epg, pen)]
        backward = raw[np.ix_(pen, epg)].T
        recurrent.append(dict(type=t, reciprocal_cell_pairs=int(np.count_nonzero((forward > 0) & (backward > 0))),
                              EPG_cells_in_reciprocal_pairs=int(np.count_nonzero(np.any((forward > 0) & (backward > 0), axis=1)))))
    write_csv(out / "reciprocal_EPEN.csv", recurrent)
    q = effective[np.ix_(pfl, dn_r)].sum(axis=1) - effective[np.ix_(pfl, dn_l)].sum(axis=1)
    np.savez_compressed(out / "anatomical_templates.npz", epg_indices=epg, pfl3_indices=pfl,
        direct_input_distribution=direct_normalized, normalized_twohop_distribution=via_delta,
        EPG_phase=phase, PFL3_output_contrast=q, direct_effective=effective[np.ix_(epg, pfl)])
    summary = dict(dataset=data["dataset"], source_graph="q2_cx_20261026_02/graph_O.npz",
        PFL3_cells=len(pfl), PFL3_soma_PB_disagreements=sum(r["soma_side"] != r["PB_side"] for r in roles),
        PFL3_FB_column_labels=sorted({r["FB_column"] for r in roles}),
        PFL3_output_groups={k:sum(r["DN_projection_side"] == k for r in roles) for k in ("L", "R", "tie", "none")},
        EPG_PFL3_raw_sum=float(direct.sum()), Delta7_PFL3_raw_sum=float(delta_pfl.sum()),
        Delta7_fraction_within_two_source_classes=float(delta_pfl.sum() / (delta_pfl.sum() + direct.sum())),
        absent_types=[t for t in ("FC2", "DNa03", "PFNa") if len(indices(t)) == 0],
        scoped_blocks=blocks, reciprocal=recurrent, null_feasibility=feasible,
        model_advances=0, generated_graphs=0,
        limitations=["selected subgraph only", "soma/PB/output sides are different labels",
                     "no validated FB-column-to-angle mapping", "twohop distribution is anatomical, not latency or dynamic gain",
                     "transmitter signs are existing model assumptions", "no motif enrichment test or topology superiority claim"])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
