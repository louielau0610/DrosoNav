"""A1: targeted, authenticated LC4 input-column export; never queries anonymously."""
import argparse
import json
import os
import platform
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
DATASET = "male-cns:v1.0"


def queries(cells):
    """Include cached bodies even if current annotations changed; retain extra LC4s."""
    ids = cells.loc[cells.type == "LC4", "bodyId"].astype(int).tolist()
    select = f"(n.instance IN ['LC4_L','LC4_R'] OR n.bodyId IN {ids})"
    result = {"neurons": f"""MATCH (n:Neuron) WHERE {select}
RETURN n.bodyId AS body_id, n.type AS type, n.instance AS instance,
       n.somaSide AS soma_side ORDER BY body_id"""}
    for side in ("L", "R"):
        # Native post sites are counted once, including sites without a hex label.
        # The partner-existence count separately permits comparison to the author method.
        base = f"""MATCH (n:Neuron) WHERE {select}
OPTIONAL MATCH (n)-[:Contains]->(:SynapseSet)-[:Contains]->(ns:Synapse)
WHERE ns.type = 'post' AND ns['LO({side})'] = true"""
        result[f"totals_{side}"] = base + f"""
RETURN n.bodyId AS body_id, '{side}' AS visual_side, 'LO({side})' AS roi,
 count(DISTINCT ns) AS all_lo_input_synapses,
 count(DISTINCT CASE WHEN ns.olHex1 IS NOT NULL AND ns.olHex2 IS NOT NULL
                    THEN ns END) AS native_tagged_lo_post_sites,
 count(DISTINCT CASE WHEN ns.olHex1 IS NOT NULL AND ns.olHex2 IS NOT NULL
 AND EXISTS {{(m:Neuron)-[:Contains]->(:SynapseSet)-[:Contains]->(:Synapse)-[:SynapsesTo]->(ns)}}
 THEN ns END) AS tagged_lo_input_synapses ORDER BY body_id"""
        result[f"columns_{side}"] = base.replace("OPTIONAL MATCH", "MATCH") + f"""
 AND ns.olHex1 IS NOT NULL AND ns.olHex2 IS NOT NULL
 AND EXISTS {{(m:Neuron)-[:Contains]->(:SynapseSet)-[:Contains]->(:Synapse)-[:SynapsesTo]->(ns)}}
RETURN n.bodyId AS body_id, '{side}' AS visual_side, 'LO({side})' AS roi,
 ns.olHex1 AS hex1, ns.olHex2 AS hex2,
 count(DISTINCT ns) AS input_synapses ORDER BY body_id, hex1, hex2"""
    return result


def fetch(server, token, query):
    payload = json.dumps({"dataset": DATASET, "cypher": query}).encode()
    request = Request(server.rstrip("/") + "/api/custom/custom", data=payload,
                      headers={"Authorization": "Bearer " + token,
                               "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=180) as response:
            data = json.load(response)
    except HTTPError as exc:
        # Do not print server bodies, request headers, or credential-bearing exceptions.
        raise RuntimeError(f"Authenticated neuPrint request returned HTTP {exc.code}; no retry.") from None
    except URLError:
        raise RuntimeError("neuPrint transport failed; no retry; credentials were not logged.") from None
    return pd.DataFrame(data["data"], columns=data["columns"])


def export_tables(tables, cells, out):
    neurons = tables["neurons"]
    totals = pd.concat([tables[f"totals_{s}"] for s in ("L", "R")], ignore_index=True)
    cols = pd.concat([tables[f"columns_{s}"] for s in ("L", "R")], ignore_index=True)
    key = ["body_id", "visual_side", "roi"]
    assert not totals.duplicated(key).any()
    assert not cols.duplicated(key + ["hex1", "hex2"]).any()
    assert (totals.tagged_lo_input_synapses <= totals.all_lo_input_synapses).all()
    actual = cols.groupby(key).input_synapses.sum().rename("column_sum")
    check = totals.join(actual, on=key).fillna({"column_sum": 0})
    assert (check.column_sum == check.tagged_lo_input_synapses).all()
    cols = cols.merge(totals, on=key, validate="many_to_one")
    cols["source_dataset"] = DATASET
    totals["untagged_lo_input_synapses"] = totals.all_lo_input_synapses - totals.native_tagged_lo_post_sites
    totals["tagged_without_author_partner"] = totals.native_tagged_lo_post_sites - totals.tagged_lo_input_synapses
    totals["native_tag_coverage"] = totals.native_tagged_lo_post_sites.div(totals.all_lo_input_synapses.where(totals.all_lo_input_synapses > 0))
    totals["coverage"] = totals.tagged_lo_input_synapses.div(totals.all_lo_input_synapses.where(totals.all_lo_input_synapses > 0))
    # Eye assignment comes from the queried LO ROI, never from the soma coordinate.
    expected = cells[cells.type == "LC4"].rename(columns={"bodyId": "body_id", "instance": "cached_instance", "somaSide": "cached_soma_side"})
    mismatch = expected[["body_id", "cached_instance", "cached_soma_side"]].merge(neurons, how="outer", on="body_id", indicator=True)
    mismatch["annotation_matches"] = (mismatch.cached_instance == mismatch.instance) & (mismatch.cached_soma_side == mismatch.soma_side)
    for name, table in {"lc4_input_columns": cols, "lc4_input_coverage": totals,
                        "body_annotation_comparison": mismatch, "queried_neurons": neurons}.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return {"column_rows": len(cols), "queried_bodies": len(neurons),
            "body_or_annotation_discrepancies": int(((mismatch['_merge'] != 'both') | ~mismatch.annotation_matches).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", default="https://neuprint.janelia.org")
    parser.add_argument("--token-env", default="NEUPRINT_APPLICATION_CREDENTIALS")
    parser.add_argument("--offline", type=Path, help="Directory containing the five query result CSVs and source.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cells = pd.read_csv(HERE / "data/cells.csv")
    cql = queries(cells)
    for name, query in cql.items():
        (args.out / f"{name}.cypher").write_text(query + "\n", encoding="utf-8")
    record = {"date": "2026-10-28", "dataset": DATASET, "python": platform.python_version(),
              "server": args.server, "anonymous_requests": 0,
              "input_definition": "K counts unique tagged post sites with the author's presynaptic-Neuron partner condition. Denominator is all native LO post sites; coverage is a conservative usable fraction. Native tag coverage, genuinely untagged sites, and tagged sites lacking that partner condition are also separate."}
    if args.offline:
        source = json.loads((args.offline / "source.json").read_text(encoding="utf-8"))
        if source["dataset"] != DATASET:
            raise ValueError("Offline dataset version differs from the frozen source.")
        tables = {name: pd.read_csv(args.offline / f"{name}.csv") for name in cql}
        record["offline_source"] = source
    else:
        token = os.environ.get(args.token_env) or os.environ.get("neuprint_token")
        if not token:
            record.update(status="blocked_access", reason="No credential in the selected process environment; no HTTP request made.")
            (args.out / "access_status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print("A1 blocked: no process credential. Queries saved; zero anonymous requests.")
            return
        try:
            tables = {name: fetch(args.server, token.strip(), query) for name, query in cql.items()}
        except RuntimeError as exc:
            record.update(status="blocked_access", reason=str(exc))
            (args.out / "access_status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(record["reason"])
            return
    for name, table in tables.items():
        table.to_csv(args.out / f"raw_{name}.csv", index=False)
    record.update(status="acquired", **export_tables(tables, cells, args.out))
    record["files"] = [{"file": p.name, "size_bytes": p.stat().st_size} for p in args.out.glob("*.csv")]
    (args.out / "access_status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("status", "column_rows", "queried_bodies", "body_or_annotation_discrepancies")}))


if __name__ == "__main__":
    main()
