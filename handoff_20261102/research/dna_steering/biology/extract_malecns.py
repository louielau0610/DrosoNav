"""Small, read-only live query. Preserve raw responses and unknown signs."""
import argparse
import csv
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import urllib.request
import urllib.error

URL = "https://neuprint-cns.janelia.org/api/custom/custom"
DATASET = "male-cns:v1.0"
TYPES = ["DNa01", "DNa02", "PFL2", "PFL3", "DNa03"]


def query(cypher):
    req = urllib.request.Request(URL, data=json.dumps({"dataset": DATASET, "cypher": cypher}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.load(response)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    queries = {}
    status = {"dataset": DATASET, "url": URL,
              "queried_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
              "controller_uses_connectome": False}
    fields = ["body_id", "type_original", "instance", "hemisphere", "nt_prediction", "pre", "post"]
    queries["neurons"] = (f"MATCH (n:Neuron) WHERE n.type IN {json.dumps(TYPES)} "
        "RETURN n.bodyId,n.type,n.instance,n.somaSide,n.predictedNt,n.pre,n.post ORDER BY n.bodyId")
    try:
        raw = query(queries["neurons"])
        (args.out / "neurons_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        rows = [dict(zip(fields, row)) for row in raw["data"]]
        for row in rows:
            row.update(dataset_version=DATASET, canonical_type=row["type_original"],
                       mapping_evidence="live official type annotation", confidence="unknown",
                       source_url_or_query=URL + " ; queries.json:neurons")
            row["hemisphere"] = row["hemisphere"] or "unknown"
        write_csv(args.out / "connectome_manifest.csv", rows, fields + ["dataset_version", "canonical_type", "mapping_evidence", "confidence", "source_url_or_query"])
        ids = [r["body_id"] for r in rows if r["canonical_type"] in ("DNa01", "DNa02")]
        status["dna_cells"] = [r for r in rows if r["body_id"] in ids]
        status["identity_status"] = "official annotation found" if ids else "not found"
        if ids:
            queries["adjacency"] = ("MATCH (a:Neuron)-[w:ConnectsTo]->(b:Neuron) "
                f"WHERE a.bodyId IN {ids} OR b.bodyId IN {ids} "
                "RETURN a.bodyId,b.bodyId,w.weight,a.type,b.type,a.predictedNt ORDER BY a.bodyId,b.bodyId")
            raw = query(queries["adjacency"])
            (args.out / "adjacency_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
            ef = ["pre_id", "post_id", "synapse_count", "pre_type", "post_type", "nt_prediction"]
            edges = [dict(zip(ef, r)) for r in raw["data"]]
            write_csv(args.out / "connectome_subgraph.csv", edges, ef)
            status.update(adjacency_status="live one-hop Neuron edges retrieved", edges=len(edges),
                          synapse_count=sum(r["synapse_count"] for r in edges))
            # Type-level view of confirmed cells; full one-hop data stays in CSV.
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
            matrix = np.zeros((len(TYPES), len(TYPES)))
            for e in edges:
                if e["pre_type"] in TYPES and e["post_type"] in TYPES:
                    matrix[TYPES.index(e["pre_type"]), TYPES.index(e["post_type"])] += e["synapse_count"]
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(np.log1p(matrix), cmap="Blues")
            for i in range(len(TYPES)):
                for j in range(len(TYPES)):
                    # Only edges incident to DNa01/02 queried: unqueried is not zero.
                    ax.text(j, i, str(int(matrix[i,j])) if i < 2 or j < 2 else "not queried", ha="center", va="center", fontsize=8)
            ax.set(xticks=range(5), yticks=range(5), xticklabels=TYPES, yticklabels=TYPES,
                   xlabel="Postsynaptic type", ylabel="Presynaptic type", title="male-cns:v1.0 | unsigned synapse counts")
            fig.tight_layout(); fig.savefig(args.out / "connectome_subgraph.png", dpi=160); plt.close(fig)
    except (urllib.error.URLError, TimeoutError, KeyError) as exc:
        status["query_failure"] = str(exc)
        status["alternative"] = "Proceed with Level A mechanism-only simulation; no fabricated cells or weights."
    (args.out / "queries.json").write_text(json.dumps(queries, indent=2), encoding="utf-8")
    (args.out / "query_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False))


if __name__ == "__main__":
    main()
