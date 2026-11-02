"""Acquire the author's public ephys inventory, retaining only factual metadata."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

VERSION = "dna-steering-structure-physiology-v1"
DATASET = "doi:10.7910/DVN/0NCLP1"
METADATA_URL = ("https://dataverse.harvard.edu/api/datasets/:persistentId/versions/:latest"
                "?persistentId=doi%3A10.7910%2FDVN%2F0NCLP1")


def read_url(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def inventory(destination):
    """Store dataset version and file IDs/labels/sizes; omit checksum fields."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "inventory.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = json.loads(read_url(METADATA_URL))["data"]
    files = []
    for item in data["files"]:
        file = item["dataFile"]
        files.append(dict(id=file["id"], name=file["filename"],
                          label=item.get("label", file["filename"]),
                          directory=item.get("directoryLabel", ""),
                          bytes=file["filesize"], restricted=item.get("restricted", False),
                          content_type=file.get("contentType"),
                          description=item.get("description", file.get("description", ""))))
    record = dict(version=VERSION, dataset=DATASET, metadata_url=METADATA_URL,
                  dataset_version=f"{data['versionNumber']}.{data['versionMinorNumber']}",
                  state=data["versionState"], fetched=datetime.now().astimezone().isoformat(),
                  files=files)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def download_file(item, destination):
    """Download one explicitly selected public file, keeping its recorded name."""
    path = Path(destination) / str(item["id"]) / item["name"]
    if path.exists() and path.stat().st_size == item["bytes"]:
        return path
    if item["restricted"]:
        raise ValueError(f"Restricted source file: {item['name']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://dataverse.harvard.edu/api/access/datafile/{item['id']}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    temporary = path.with_suffix(path.suffix + ".partial")
    with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    if temporary.stat().st_size != item["bytes"]:
        raise ValueError(f"Incomplete download: {item['name']}")
    temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="*", default=[])
    args = parser.parse_args()
    record = inventory(args.data)
    if args.ids:
        by_id = {f["id"]: f for f in record["files"]}
        for file_id in args.ids:
            path = download_file(by_id[file_id], args.data)
            print(f"Saved {file_id}: {path}", flush=True)
    else:
        print(f"Dataset {record['dataset_version']}: {len(record['files'])} files")
        for item in record["files"]:
            print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
