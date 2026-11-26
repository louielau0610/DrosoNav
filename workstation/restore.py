"""Restore the private RSS workstation release asset into a fresh checkout."""
import argparse
import json
from pathlib import Path, PureWindowsPath
import tempfile
from zipfile import ZipFile


def restore(archive, repo):
    runs = repo / "runs"
    runs.mkdir(exist_ok=True)
    targets = ("paper_v3", "rss_supplement")
    for name in targets:
        if (runs / name).exists():
            raise FileExistsError(f"Existing experiments at {runs / name}. Restore in a fresh checkout.")
    with tempfile.TemporaryDirectory(dir=runs) as tmp:
        stage = Path(tmp)
        with ZipFile(archive) as bundle:
            bundle.extractall(stage)
        relative = Path("runs/rss_supplement/p1/heldout100")
        heldout = stage / relative
        manifest = heldout / "manifest.json"

        def save(path, record):
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["models"] = str(repo / "runs/rss_supplement/p1/trained_models")
        data["bio_checkpoint"] = str(repo / "channel_competition/models/v37.pt")
        save(manifest, data)

        def rebase(row):
            episode = relative / row["preset"] / row["case"]
            for key in ("source", "neural_trace"):
                rel = episode / PureWindowsPath(row[key]).name
                if not (stage / rel).is_file():
                    raise FileNotFoundError(rel)
                row[key] = str(repo / rel)

        records = sorted(heldout.glob("*/*/paper_episode.json"))
        for path in records:
            row = json.loads(path.read_text(encoding="utf-8"))
            rebase(row)
            save(path, row)
        summary = heldout / "benchmark_summary.json"
        data = json.loads(summary.read_text(encoding="utf-8"))
        for row in data["episodes"]:
            rebase(row)
        save(summary, data)
        for name in targets:
            (stage / "runs" / name).rename(runs / name)
    print(f"Restored {len(records)} completed P1 episodes to {heldout.relative_to(stage)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    restore(args.archive, Path(__file__).resolve().parents[1])
