"""Read official v1.0 per-body synaptic annotations with bounded HTTP ranges.

Format: google/neuroglancer src/datasource/precomputed/{annotations,sharded}.md.
No neuPrint endpoint, token, complete synapse table, or new output weights are used.
"""
import argparse
import gzip
import json
import struct
from pathlib import Path
from urllib.request import Request, urlopen

import mmh3
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = "https://storage.googleapis.com/flyem-male-cns/"
SYN = "v1.0/male-cns-v1.0-synapses-precomputed/"


def get_bytes(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end-1}"}
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if start is not None and response.status != 206:
            raise RuntimeError("Official object store did not honor bounded range.")
        data = response.read()
    if start is not None:
        assert len(data) == end - start
    return data


class RelatedReader:
    def __init__(self, base, relationship, cache):
        self.base, self.relationship, self.cache = base, relationship, cache
        self.indices = {}
        self.bytes = 0
        cache.mkdir(parents=True, exist_ok=True)

    def get(self, body_id):
        cached = self.cache / f"{body_id}.bin.gz"
        if cached.exists():
            return gzip.decompress(cached.read_bytes())
        spec = self.relationship["sharding"]
        # Used solely for official storage addressing; never recorded as a digest.
        encoded = mmh3.hash_bytes(struct.pack("<Q", body_id >> spec["preshift_bits"]), x64arch=False)
        address = struct.unpack("<Q", encoded[:8])[0]
        mini = address & ((1 << spec["minishard_bits"]) - 1)
        shard = (address >> spec["minishard_bits"]) & ((1 << spec["shard_bits"]) - 1)
        name = format(shard, f"0{(spec['shard_bits']+3)//4}x") + ".shard"
        url = self.base + self.relationship["key"] + "/" + name
        index_end = (1 << spec["minishard_bits"]) * 16
        if (shard, mini) not in self.indices:
            pair = get_bytes(url, mini * 16, mini * 16 + 16)
            lo, hi = struct.unpack("<QQ", pair)
            packed = get_bytes(url, index_end + lo, index_end + hi)
            self.bytes += 16 + len(packed)
            values = np.frombuffer(gzip.decompress(packed), dtype="<u8").reshape(3, -1)
            ids = np.cumsum(values[0])
            starts = index_end + np.cumsum(values[1]) + np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(values[2, :-1])])
            self.indices[(shard, mini)] = (ids, starts, values[2])
        ids, starts, sizes = self.indices[(shard, mini)]
        position = np.flatnonzero(ids == body_id)
        if not len(position):
            raise ValueError(f"No relationship data for body {body_id}")
        i = position[0]
        payload = get_bytes(url, int(starts[i]), int(starts[i] + sizes[i]))
        self.bytes += len(payload)
        cached.write_bytes(payload)
        return gzip.decompress(payload)


def decode_lines(data, info):
    names, formats, offsets = ["pre_xyz", "post_xyz"], [("<f4", 3), ("<f4", 3)], [0, 12]
    offset = 24
    type_map = {"float32": "<f4", "uint32": "<u4", "int32": "<i4", "uint16": "<u2", "int16": "<i2", "uint8": "u1", "int8": "i1"}
    for size in (4, 2, 1):
        for prop in info["properties"]:
            dtype = np.dtype(type_map[prop["type"]])
            if dtype.itemsize == size:
                names.append(prop["id"]); formats.append(dtype); offsets.append(offset)
                offset += size
    itemsize = (offset + 3) // 4 * 4
    dtype = np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=itemsize))
    count = struct.unpack_from("<Q", data)[0]
    assert len(data) == 8 + count * (itemsize + 8)
    lines = np.frombuffer(data, dtype=dtype, offset=8, count=count)
    annotation_ids = np.frombuffer(data, dtype="<u8", offset=8 + count*itemsize)
    return lines, annotation_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = args.out / "sources"; sources.mkdir(exist_ok=True)
    info_raw = get_bytes(BASE + SYN + "info")
    (sources / "synapses_info.json").write_bytes(info_raw)
    info = json.loads(info_raw)
    relationship = next(r for r in info["relationships"] if r["id"] == "body_post")
    reader = RelatedReader(BASE + SYN, relationship, args.out / "body_post_cache")
    roi_prop = next(p for p in info["properties"] if p["id"] == "primary_roi")
    roi_labels = dict(zip(roi_prop["enum_values"], roi_prop["enum_labels"]))
    column_maps = {}
    for side, version in (("L", "v3"), ("R", "v8")):
        raw = get_bytes(BASE + f"rois/LO({side})-columns-{version}/segment_properties/info")
        (sources / f"LO_{side}_column_properties.json").write_bytes(raw)
        props = json.loads(raw)["inline"]
        labels = next(p["values"] for p in props["properties"] if p["id"] == "label")
        column_maps[side] = {int(i): tuple(map(int, label.split(","))) for i, label in zip(props["ids"], labels)}
    cells = pd.read_csv(HERE / "data/cells.csv")
    cells = cells[cells.type == "LC4"]
    totals, rows, site_rows, counts = [], [], [], []
    for number, cell in enumerate(cells.itertuples(), 1):
        lines, ids = decode_lines(reader.get(int(cell.bodyId)), info)
        assert np.all(lines["body_post_u32"] == cell.bodyId)
        # A line is a partner pair. Native PostSyn locations, not partner-line counts,
        # define the unique-site denominator and K.
        frame = pd.DataFrame(dict(x=lines["post_xyz"][:, 0], y=lines["post_xyz"][:, 1], z=lines["post_xyz"][:, 2],
                                  roi_id=lines["primary_roi"], column_label=lines["optic_column"],
                                  conf_post=lines["conf_post"], conf_pre=lines["conf_pre"], body_pre=lines["body_pre_u32"]))
        frame = frame[(frame.conf_post >= .5) & (frame.conf_pre >= .5)]
        sites = frame.drop_duplicates(["x", "y", "z"])
        counts.append(dict(body_id=int(cell.bodyId), cached_post=int(cell.post), public_unique_post_sites=len(sites), difference=len(sites)-int(cell.post)))
        for side in ("L", "R"):
            roi = f"LO({side})"
            subset = sites[sites.roi_id.map(roi_labels) == roi].copy()
            mapping = column_maps[side]
            tagged = subset[subset.column_label.isin(mapping)].copy()
            tagged["hex1"] = tagged.column_label.map(lambda c: mapping[c][0])
            tagged["hex2"] = tagged.column_label.map(lambda c: mapping[c][1])
            total, usable = len(subset), len(tagged)
            totals.append(dict(body_id=int(cell.bodyId), visual_side=side, roi=roi,
                               all_lo_input_synapses=total, tagged_lo_input_synapses=usable,
                               native_tagged_lo_post_sites=usable, untagged_lo_input_synapses=total-usable,
                               tagged_without_author_partner=None, coverage=usable/total if total else None,
                               native_tag_coverage=usable/total if total else None))
            for (h1, h2), n in tagged.groupby(["hex1", "hex2"]).size().items():
                rows.append(dict(body_id=int(cell.bodyId), visual_side=side, roi=roi, hex1=int(h1), hex2=int(h2), input_synapses=int(n),
                                 all_lo_input_synapses=total, tagged_lo_input_synapses=usable, source_dataset="male-cns:v1.0"))
            subset["body_id"] = int(cell.bodyId); subset["visual_side"] = side
            site_rows.append(subset)
        if number % 15 == 0 or number == len(cells):
            print(json.dumps(dict(processed_cells=number, expected_cells=len(cells), range_bytes=reader.bytes)), flush=True)
    pd.DataFrame(rows).to_csv(args.out / "lc4_input_columns.csv", index=False)
    pd.DataFrame(totals).to_csv(args.out / "lc4_input_coverage.csv", index=False)
    pd.concat(site_rows).to_csv(args.out / "lc4_lo_input_sites.csv", index=False)
    pd.DataFrame(counts).to_csv(args.out / "post_count_comparison.csv", index=False)
    summary = dict(date="2026-10-28", dataset="male-cns:v1.0", source=BASE+SYN,
                   status="acquired_pending_equivalence", credential_required=False,
                   fetched_range_bytes=reader.bytes, cells=len(cells), column_rows=len(rows),
                   counting="Unique PostSyn xyz; only >=0.5 pre/post confidence partner lines. No output weights retrieved.",
                   unresolved="Relationship index excludes orphan post sites and may include unannotated upstream bodies; compare official flat-table/native counts before certifying A1 equivalence.")
    (args.out / "access_status.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
