"""Map exact official types; never collapse legacy hemibrain aliases."""
import argparse
import json
from pathlib import Path
import pandas as pd
from .extract_malecns import DATASET, TYPES, write_csv

SOURCE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-annotations-male-cns-v1.0-minconf-0.5.feather"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--annotations",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    d=pd.read_feather(args.annotations)
    selected=d[d.type.isin(TYPES)]
    fields=["dataset_version","body_id","type_original","canonical_type","instance","hemisphere", "hemibrain_type", "flywire_type", "mapping_evidence", "nt_prediction", "confidence", "source_url_or_query"]
    rows=[]
    for r in selected.itertuples():
        rows.append(dict(dataset_version=DATASET,body_id=int(r.bodyId),type_original=r.type,
            canonical_type=r.type,instance=r.instance,hemisphere=r.somaSide if pd.notna(r.somaSide) else "unknown",
            hemibrain_type=r.hemibrainType if pd.notna(r.hemibrainType) else "unknown",
            flywire_type=r.flywireType if pd.notna(r.flywireType) else "unknown",
            mapping_evidence="official v1.0 exact type annotation; somaSide is not axon laterality",
            nt_prediction="unknown: annotation file excludes neurotransmitters",confidence="unknown",source_url_or_query=SOURCE))
    write_csv(args.out/"connectome_manifest.csv",rows,fields)
    aliases=d[d.hemibrainType.eq("DNa01") & ~d.type.eq("DNa01")]
    aliases[["bodyId","type","instance","hemibrainType","flywireType","mancType"]].to_csv(args.out/"alias_ambiguities.csv",index=False)
    (args.out/"source.json").write_text(json.dumps(dict(dataset=DATASET,url=SOURCE,
        local_annotations=str(args.annotations),retrieved_date="2026-10-30",bytes=args.annotations.stat().st_size,
        selected_count=len(rows),adjacency_status="live API 401; not independently retrieved",controller_evidence="Level A only"),indent=2),encoding="utf-8")
    print(selected[["bodyId","type","instance","somaSide"]].to_string(index=False))


if __name__ == "__main__":
    main()
