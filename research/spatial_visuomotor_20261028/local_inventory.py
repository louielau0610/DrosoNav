"""Describe saved LC4-to-DN connectivity; no model or robot experiment."""
from pathlib import Path
import csv
import json

from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data"
TARGETS = ("DNp01", "DNp02", "DNp04", "DNp11")


def write_csv(name, rows):
    """Write the descriptive tables with explicit column names."""
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Extract local cells, dense zero-filled weights and descriptive summaries."""
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "connectome/malecns_subgraph.json"
    graph = json.loads(source.read_text(encoding="utf-8"))
    neurons = {row["bodyId"]: row for row in graph["neurons"]}
    lc4 = sorted((n for n in neurons.values() if n["type"] == "LC4"),
                 key=lambda n: (n["somaSide"], n["bodyId"]))
    dns = sorted((n for n in neurons.values() if n["type"] in TARGETS),
                 key=lambda n: (n["somaSide"], n["type"]))
    edges = {(e["pre"], e["post"]): e["weight"] for e in graph["connections"]}
    cells = [{k: n.get(k) for k in ("bodyId", "type", "instance", "somaSide",
                                    "pre", "post")} for n in lc4 + dns]
    dense = [{"lc4_body_id": n["bodyId"], "lc4_soma_side": n["somaSide"],
              "dn_body_id": d["bodyId"], "dn_type": d["type"],
              "dn_soma_side": d["somaSide"],
              "synapses": edges.get((n["bodyId"], d["bodyId"]), 0)}
             for n in lc4 for d in dns]
    totals = []
    correlations = []
    for side in ("L", "R"):
        inputs = [n for n in lc4 if n["somaSide"] == side]
        side_dns = {n["type"]: n for n in dns if n["somaSide"] == side}
        for dtype in TARGETS:
            dn = side_dns[dtype]
            values = [edges.get((n["bodyId"], dn["bodyId"]), 0) for n in inputs]
            totals.append({"lc4_soma_side": side, "lc4_cells": len(inputs),
                           "dn_type": dtype, "dn_body_id": dn["bodyId"],
                           "nonzero_pairs": sum(v > 0 for v in values),
                           "synapses": sum(values),
                           "dn_all_post_sites_snapshot": dn["post"],
                           "lc4_fraction_of_dn_post_sites": sum(values) / dn["post"]})
        a = [edges.get((n["bodyId"], side_dns["DNp02"]["bodyId"]), 0) for n in inputs]
        b = [edges.get((n["bodyId"], side_dns["DNp11"]["bodyId"]), 0) for n in inputs]
        correlations.append({"side": side, "lc4_cells": len(inputs),
                             "spearman_dnp02_dnp11": float(spearmanr(a, b).statistic)})
    cross = sum(r["synapses"] for r in dense if r["lc4_soma_side"] != r["dn_soma_side"])
    write_csv("cells.csv", cells)
    write_csv("lc4_dn_weights.csv", dense)
    write_csv("dn_input_summary.csv", totals)
    write_csv("weight_correlations.csv", correlations)
    summary = {
        "analysis_date": "2026-10-28", "dataset": graph["dataset"],
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_neurons": len(neurons), "source_edges": len(graph["connections"]),
        "lc4_cells": len(lc4), "dn_cells": len(dns), "dense_weight_rows": len(dense),
        "lc4_to_selected_dn_synapses": sum(r["synapses"] for r in dense),
        "opposite_soma_side_synapses": cross,
        "coordinate_status": "No independently validated retinal coordinates in these extracted tables.",
        "interpretation": "Weight correlation is descriptive within one specimen, not a spatial-gradient or behavioral test.",
        "zero_definition": "No edge in the supplied selected-type snapshot is represented as zero; no live completeness confirmation."
    }
    (OUT / "inventory_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "correlations": correlations}, ensure_ascii=False))


if __name__ == "__main__":
    main()
