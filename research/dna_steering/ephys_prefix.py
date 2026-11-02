"""Read fixed time prefixes of public MAT-v5 vectors using HTTP byte ranges.

This avoids downloading 4.47 GB to inspect 120 s per animal. Extracted arrays
remain observed data; byte ranges, original dimensions and source IDs are saved.
"""
import argparse
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import numpy as np
from .fetch_ephys import inventory, VERSION

# The publication's figure notebook comments out a2_s_07, a1_s_07, a1_a2_d_04.
# This list is taken from that source, not selected from our observed outcomes.
AUTHOR_RECORDS = {
    "a2_d_08": ["a2_l","a2_r"], "a2_d_12": ["a2_l","a2_r"],
    "a2_d_13": ["a2_l","a2_r"], "a2_d_14": ["a2_l","a2_r"],
    "a2_s_01": ["a2_l"], "a2_s_03": ["a2_l"], "a2_s_04": ["a2_l"],
    "a2_s_05": ["a2_l"], "a2_s_06": ["a2_l"], "a2_s_08": ["a2_l"],
    "a1_s_02": ["a1_l"], "a1_s_03": ["a1_l"], "a1_s_05": ["a1_l"],
    "a1_s_06": ["a1_l"], "a1_s_08": ["a1_l"],
    "a1_a2_d_01": ["a2_l","a1_l"], "a1_a2_d_02": ["a2_l","a1_l"],
    "a1_a2_d_03": ["a2_l","a1_l"],
    "a1_d_07": ["a1_l","a1_r"], "a1_d_09": ["a1_l","a1_r"],
}
DTYPES = {1:"i1",2:"u1",3:"<i2",4:"<u2",5:"<i4",6:"<u4",7:"<f4",9:"<f8",12:"<i8",13:"<u8"}


def element(data, offset):
    tag, size = struct.unpack_from("<II", data, offset)
    if tag >> 16:
        count, kind = tag >> 16, tag & 65535
        return kind, count, offset+4, offset+8
    return tag, size, offset+8, offset+8+(size+7)//8*8


def numeric_header(data):
    """Parse the numeric-vector header shared by compressed/uncompressed MAT-v5."""
    kind, _, _, pos = element(data, 8)  # array flags
    _, count, payload, pos = element(data, pos)
    dims = np.frombuffer(data[payload:payload+count], dtype="<i4").tolist()
    _, count, payload, pos = element(data, pos)
    name = data[payload:payload+count].decode("utf-8")
    dtype, count, payload, _ = element(data, pos)
    return dict(name=name, dims=dims, dtype=dtype, payload=payload, data_bytes=count)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class MatSource:
    def __init__(self, item, data_root):
        self.item = item
        self.root = Path(data_root)/str(item["id"])
        self.local = self.root/item["name"]
        if not self.local.exists():
            self.local = self.root/(item["name"]+".partial")
        self.url = None
        self.ranges = []
        self.download_bytes = 0

    def read(self, start, count):
        end = min(start+count, self.item["bytes"])
        if self.local.exists() and end <= self.local.stat().st_size:
            with self.local.open("rb") as stream:
                stream.seek(start)
                return stream.read(end-start)
        if self.url is None:
            url = f"https://dataverse.harvard.edu/api/access/datafile/{self.item['id']}"
            try:
                build_opener(NoRedirect).open(Request(url, method="HEAD", headers={"User-Agent":"Mozilla/5.0"}), timeout=30)
            except HTTPError as error:
                if error.code != 303:
                    raise
                self.url = error.headers["Location"]
        # Large single transfers stall on this connection. Bounded byte ranges
        # also allow reuse after a network interruption, without changing samples.
        if end-start > 1024*1024:
            parts = [(offset,min(1024*1024,end-offset)) for offset in range(start,end,1024*1024)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                return b"".join(pool.map(lambda part:self.read(*part),parts))
        self.root.mkdir(parents=True,exist_ok=True)
        cache = self.root/f"range_{start}_{end-1}.bin"
        if cache.exists() and cache.stat().st_size==end-start:
            return cache.read_bytes()
        request = Request(self.url, headers={"User-Agent":"Mozilla/5.0", "Range":f"bytes={start}-{end-1}"})
        with urlopen(request, timeout=60) as response:
            expected = f"bytes {start}-{end-1}/{self.item['bytes']}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Source did not honor the requested byte range")
            value = response.read()
        if len(value) != end-start:
            raise ValueError("Incomplete source byte range")
        self.ranges.append([start,end-1])
        self.download_bytes += len(value)
        cache.write_bytes(value)
        return value

    def headers(self):
        header = self.read(0, 128)
        if not header.startswith(b"MATLAB 5.0") or header[126:128] != b"IM":
            raise ValueError("Expected the source's little-endian MAT-v5 format")
        result, pos = {}, 128
        while pos+8 <= self.item["bytes"]:
            initial = self.read(pos, min(4096, self.item["bytes"]-pos))
            kind, count = struct.unpack_from("<II", initial)
            if kind == 15:
                decoded = zlib.decompressobj().decompress(initial[8:8+count], 2048)
                entry = numeric_header(decoded)
                entry.update(compressed=True, start=pos+8, bytes=count)
                pos += 8+count  # miCOMPRESSED is not padded to an 8-byte boundary.
            elif kind == 14:
                entry = numeric_header(initial)
                entry.update(compressed=False, start=pos, bytes=8+count)
                pos += 8+(count+7)//8*8
            else:
                raise ValueError(f"Unexpected top-level MAT element {kind}")
            result[entry["name"]] = entry
        return result

    def values(self, header, count):
        dtype = np.dtype(DTYPES[header["dtype"]])
        count = min(count, int(np.prod(header["dims"])))
        needed = header["payload"]+count*dtype.itemsize
        if not header["compressed"]:
            raw = self.read(header["start"]+header["payload"], count*dtype.itemsize)
            return np.frombuffer(raw,dtype=dtype).copy()
        estimate = min(header["bytes"], max(4096, int(header["bytes"]*needed/(header["data_bytes"]+header["payload"])*1.3)+4096))
        while True:
            compressed = self.read(header["start"], estimate)
            decoded = zlib.decompressobj().decompress(compressed, needed)
            if len(decoded) >= needed:
                return np.frombuffer(decoded[header["payload"]:needed],dtype=dtype).copy()
            if estimate == header["bytes"]:
                raise ValueError("Truncated MAT compressed variable")
            estimate = min(header["bytes"], estimate*2)


def extract_record(record, labels, item, data_root, destination, seconds):
    path = destination/(record+".npz")
    manifest_path = destination/(record+".json")
    if path.exists() and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    source = MatSource(item,data_root)
    headers = source.headers()
    rates = {key:float(source.values(headers[key],1)[0]) for key in ["ball_SR","ephys_SR"]}
    print(f"Reading {record}: original ephys {rates['ephys_SR']:g}Hz",flush=True)
    arrays = {key:np.array(value) for key,value in rates.items()}
    for key in ["fwd","yaw","lat","t_ball","t_ephys","stim","ephys_A"] + (["ephys_B"] if len(labels)==2 else []):
        rate = rates["ball_SR"] if key in ["fwd","yaw","lat","t_ball"] else rates["ephys_SR"]
        arrays[key] = source.values(headers[key], int(seconds*rate))
    np.savez_compressed(path,**arrays)
    manifest = dict(version=VERSION, record=record, labels=labels, source=item,
                    requested_prefix_s=seconds, rates=rates,
                    original_dimensions={key:h["dims"] for key,h in headers.items()},
                    extracted_samples={key:int(len(v)) for key,v in arrays.items() if v.ndim},
                    http_ranges=source.ranges, downloaded_bytes=source.download_bytes,
                    format="Observed numeric vector prefixes from original MAT-v5, no interpolation")
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Extracted {record}: {len(labels)} channel(s), {seconds}s prefix",flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--records", nargs="*", default=list(AUTHOR_RECORDS))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    metadata = inventory(args.data)
    by_record = {row["directory"].split("/ephys_data_")[-1]:row for row in metadata["files"] if "/ephys_data_" in row["directory"]}
    protocol = dict(version=VERSION,dataset=metadata["dataset"],dataset_version=metadata["dataset_version"],
                    records={r:AUTHOR_RECORDS[r] for r in args.records},prefix_s=args.seconds,
                    source_inclusion="author linear_filters_figure_panels.ipynb fly_dict; no outcome-based exclusions",
                    excluded_in_author_figure=["a2_s_07","a1_s_07","a1_a2_d_04"],
                    scope="Bounded data feasibility and physiology pilot, not full-paper replication or a final controller test")
    (args.out/"acquisition_protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(extract_record,r,AUTHOR_RECORDS[r],by_record[r],args.data,args.out,args.seconds):r for r in args.records}
        for future in as_completed(jobs):
            try:
                future.result()
            except Exception as error:
                row = dict(record=jobs[future],error=f"{type(error).__name__}: {error}")
                failures.append(row)
                print(json.dumps(row),flush=True)
    (args.out/"acquisition_failures.json").write_text(json.dumps(failures,indent=2),encoding="utf-8")
    if failures:
        raise SystemExit("Acquisition incomplete; retained successful observations and explicit failures")


if __name__ == "__main__":
    main()
