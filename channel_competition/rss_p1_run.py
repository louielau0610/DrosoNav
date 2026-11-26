"""Run the RSS P1 training queue or its single serial evaluation queue."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from channel_competition.paper_benchmark import P1_TRAINED, TRAIN_SEEDS


ROOT = Path("runs/rss_supplement/p1")
MODELS = ROOT / "trained_models"
GEOMETRIC = ["orca", "c3bf_qp"]


def run(module, arguments, log_name):
    command = [sys.executable, "-u", "-m", "channel_competition." + module, *map(str, arguments)]
    print(" ".join(command), flush=True)
    with (ROOT / log_name).open("a", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def train():
    for method in P1_TRAINED:
        for seed in TRAIN_SEEDS:
            if not (MODELS / f"{method}_s{seed}.pt").is_file():
                run("train_e2e", ["--models", method, "--seeds", seed, "--output", ROOT, "--device", "cuda", "--resume"],
                    f"train_{method}_s{seed}.log")


def evaluate():
    named = [f"{m}_s{s}" for m in P1_TRAINED for s in TRAIN_SEEDS]
    folder = ROOT / "heldout100"
    while True:
        ready = GEOMETRIC + [name for name in named if (MODELS / (name + ".pt")).is_file()]
        summary = folder / "benchmark_summary.json"
        previous = json.loads(summary.read_text(encoding="utf-8"))["controllers"] if summary.is_file() else []
        if set(previous) != set(ready):
            run("paper_benchmark", ["--suite", "heldout100", "--workers", 6, "--backend", "openvino",
                                    "--models", MODELS, "--output", folder, "--resume", "--controllers", *ready],
                "heldout_learned.log")
            run("rss_p1_summary", ["--partial"], "summary.log")
        if len(ready) == len(named) + len(GEOMETRIC):
            break
        time.sleep(30)
    latency = ROOT / "cpu_latency.json"
    if not latency.is_file():
        run("paper_latency", ["--models", MODELS, "--reference-models", "channel_competition/models/flynav_core",
                              "--workers", 1, "--pin-performance-core", "--backend", "openvino", "--output", latency,
                              "--controllers", "flynav_core", "flynav_core_s202", "flynav_core_s303", *ready],
            "pilot24.log")
    run("rss_p1_summary", [], "summary.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    (train if args.phase == "train" else evaluate)()
