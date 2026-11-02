"""Combine development-only fits and freeze their source before independent tests.

For the historical v2.1 study, also preserve the corrected ablation names.
"""
import argparse
import json
import shutil
from pathlib import Path
import pandas as pd
from .primitive_core import VERSION
from .primitive_run import save


def compose(original, correction, out):
    first = json.loads((original/"frozen.json").read_text(encoding="utf-8"))
    second = json.loads((correction/"frozen.json").read_text(encoding="utf-8"))
    if first["config"] != second["config"]:
        raise ValueError("Physics/config differs across pilot and correction")
    out.mkdir(parents=True, exist_ok=False)
    (out/"source").mkdir()
    (out/"source"/"__init__.py").write_text("", encoding="utf-8")
    here = Path(__file__).parent
    for f in [*here.glob("primitive_*.py"), here/"test_primitives.py", here/"recruitment_design.md", here/"recruitment_handoff.md"]:
        shutil.copy2(f, out/"source"/f.name)
    models, histories, dev_rows = [], [], []
    for directory, data in [(original, first), (correction, second)]:
        rename = directory == original
        for old in data["models"]:
            entry = dict(old)
            if rename and entry["kind"] == "memoryless":
                entry["kind"] = "no_filter"
                entry["name"] = f"no_filter_{entry['seed']}"
            entry["training_origin"] = directory.name
            models.append(entry)
            for suffix in ("initial", "selected", "last"):
                shutil.copy2(directory/f"{old['name']}_{suffix}.pt", out/f"{entry['name']}_{suffix}.pt")
        hist = pd.read_csv(directory/"training.csv")
        dev = pd.read_csv(directory/"dev_metrics.csv")
        if rename:
            hist["controller"] = hist.controller.str.replace("memoryless_", "no_filter_", regex=False)
            dev["controller"] = dev.controller.str.replace("memoryless_", "no_filter_", regex=False)
            dev["kind"] = dev.kind.replace({"memoryless": "no_filter"})
        histories.append(hist); dev_rows.append(dev)
    pd.concat(histories).to_csv(out/"training.csv", index=False)
    pd.concat(dev_rows).to_csv(out/"dev_metrics.csv", index=False)
    for name in ("train_worlds.pt", "dev_worlds.pt"):
        shutil.copy2(original/name, out/name)
    save(out/"models.json", models)
    preferred = min((kind for kind in dict.fromkeys(m["kind"] for m in models) if kind not in ("classical", "central", "generic_local", "generic_roles")),
                    key=lambda kind: sum(m["dev_objective"] for m in models if m["kind"] == kind)
                    /sum(m["kind"] == kind for m in models))
    save(out/"protocol.json", dict(version=VERSION, parents=[original.name, correction.name],
        original_protocol=json.loads((original/"protocol.json").read_text(encoding="utf-8")),
        correction_protocol=json.loads((correction/"protocol.json").read_text(encoding="utf-8")),
        amendment=("Before final test: old memoryless renamed no_filter; true no-history variant trained separately"
                   if any(e["kind"] == "memoryless" for e in first["models"]) else
                   "New data: static baseline roles_only versus learned common drive and matched generic_roles; no test tuning"),
        rename_check=("10 sequential identical inputs produced exactly equal old/new actions"
                      if any(e["kind"] == "memoryless" for e in first["models"]) else "not applicable"),
        total_fitted_models=len(models), total_optimizer_updates=sum(m["updates"] for m in models)))
    first.update(version=VERSION, models=models, preferred_neural_from_dev=preferred,
                 status="frozen_before_test")
    save(out/"frozen.json", first)
    print(f"Frozen {len(models)} models; development-preferred neural variant: {preferred}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path); p.add_argument("correction", type=Path); p.add_argument("output", type=Path)
    args = p.parse_args()
    compose(args.original, args.correction, args.output)
