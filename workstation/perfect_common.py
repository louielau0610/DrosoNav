"""Shared supplement paths, strict JSON and calibrated benchmark entry points."""
import json
import os
from pathlib import Path
import subprocess
import sys

from common.experiment import save_json

ROOT = Path("runs/drosonav_v2_2_perfect")
FROZEN = Path("runs/drosonav_v2_2")
MODELS = FROZEN / "trained_models"
SEEDS = (101, 202, 303, 404, 505)
RNN = ("gru_m2_matched", "cfc_m2_matched", "gru_m2_large", "gru_m2_maxpool_large")
BLIND = (6000311, 6000419, 6000523)
HELD = 4000079
CLASSICAL = ("astar_dynamic_mppi", "astar_dynamic_mppi_64", "astar_dwa", "apf")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".pending")
    save_json(staged, value)
    staged.replace(path)


def seeded(method, seeds=SEEDS):
    return [f"{method}_s{s}" for s in seeds]


def launch(module, args, log):
    path = ROOT / "logs" / f"{log}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    with path.open("a", buffering=1) as stream:
        subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)],
                       stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)


def benchmark(folder, seed, names, delay=0, models=MODELS, tuning=None):
    args = ["--suite","heldout100","--layout-seed",seed,"--workers",6,"--resume",
            "--command-delay-steps",delay,"--backend","openvino","--output",ROOT / folder,
            "--models",models,"--controllers",*names]
    if models == ROOT / "trained_models":
        args.extend(["--comparison-group", "supplementary_controlled_comparisons"])
    if tuning:
        args.extend(["--planner-tuning",json.dumps(tuning)])
    launch("channel_competition.paper_benchmark", args, str(folder).replace("/", "_"))
