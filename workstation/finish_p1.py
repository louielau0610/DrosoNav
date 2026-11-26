"""Finish the paused P1 cohort after all twelve trained endpoints exist."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("heldout", "timing"))
    args = parser.parse_args()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
    from channel_competition.paper_benchmark import P1_TRAINED, TRAIN_SEEDS
    from channel_competition.rss_p1_run import GEOMETRIC, MODELS, ROOT

    learned = [f"{method}_s{seed}" for method in P1_TRAINED for seed in TRAIN_SEEDS]
    missing = [name for name in learned if not (MODELS / f"{name}.pt").is_file()]
    if missing:
        parser.error(f"Finish rss_p1_run train first. Missing endpoints: {', '.join(missing)}")
    if args.phase == "heldout":
        heldout = ROOT / "heldout100"
        for method in GEOMETRIC:
            if len(list((heldout / method).glob("*/paper_episode.json"))) != 100:
                parser.error(f"Restore the 100 archived P1 {method} cases before resuming")
        subprocess.run([sys.executable, "-m", "channel_competition.paper_benchmark",
                        "--suite","heldout100","--workers","6","--resume","--backend","openvino",
                        "--models",str(MODELS),"--output",str(heldout),"--controllers",*GEOMETRIC,*learned], check=True)
        subprocess.run([sys.executable, "-m", "channel_competition.rss_p1_summary", "--partial"], check=True)
    else:
        from unittest.mock import patch
        from channel_competition import modern_baselines, paper_latency
        # Timing must use the same historical geometry as the 200 restored P1 episodes.
        legacy_path = ROOT.parent / "local_audit/p1_geometry_reference.py"
        spec = importlib.util.spec_from_file_location("p1_geometry_reference", legacy_path)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        latency = ROOT / "cpu_latency.json"
        if not latency.exists():
            with patch.object(modern_baselines, "ModernNavigator", legacy.ModernNavigator):
                paper_latency.measure(MODELS, latency, pin_core=True, backend="openvino",
                                      controllers=["flynav_core","flynav_core_s202","flynav_core_s303",*GEOMETRIC,*learned],
                                      reference_models=Path("channel_competition/models/flynav_core"))
        subprocess.run([sys.executable, "-m", "channel_competition.rss_p1_summary"], check=True)


if __name__ == "__main__":
    main()
