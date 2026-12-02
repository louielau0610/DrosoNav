"""Five frozen 912-parameter policies on the paired historical Go2-W reconstruction."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing as mp
import os
from zipfile import ZipFile

import torch

from channel_competition.eval_go2w_sensitivity import conditions, statistics
from channel_competition.eval_go2w_pure_neural import (
    PACKAGE, PERTURBATION_SEEDS, closed_loop, far_edge, make_shadow, reconstruct, traversal_site,
)
from channel_competition.flynav_core import load_core
from channel_competition.policy_runtime import export_policy
from workstation.perfect_common import MODELS, ROOT, SEEDS, read, write
from pathlib import Path

SCAN = ROOT / "go2w_scan"
CAPTURE = "four_obstacles_jWXKJ1"
CASES = [(k, 0) for k in ("lock", "narrow", "wide")] + [
    (k, n) for k in ("narrow", "wide") for n in PERTURBATION_SEEDS]
capture = lru_cache(maxsize=1)(reconstruct)


def initialize():
    torch.set_num_threads(1)
    cores = sorted(os.sched_getaffinity(0))
    # One physical performance core per evaluation worker on the 3090 workstation.
    slot = (mp.current_process()._identity[-1] - 1) % 6
    os.sched_setaffinity(0, {cores[(2 * slot) % len(cores)]})


def run_condition(job):
    s, condition, delta, scale = job
    site, lock, layouts, starts, _, _, response = capture(SCAN / CAPTURE)
    _, pose, velocity = starts[0.0]
    plant = response.copy()
    plant[:, 1] *= scale
    model = f"flynav_core_v2_s{s}"
    folder = SCAN / model / condition
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for layout, noise in CASES:
        path = folder / f"{layout}_{noise}.json"
        trajectory = path.with_suffix(".npz")
        if path.is_file() and trajectory.is_file():
            row = read(path)
        else:
            estimate = layouts[layout]
            truth = estimate.copy()
            truth[:, :4] += delta
            shadow = make_shadow(traversal_site(site, max(lock, far_edge(estimate))), "flynav_core",
                                 noise, MODELS / f"{model}.pt", SCAN / f"{model}.onnx", False, "openvino")
            sensor = "occlusion_noise" if noise else "occlusion"
            metrics = closed_loop(shadow, truth, pose, velocity, plant, trajectory, seed=noise,
                                  sensor=sensor, estimated_boxes=estimate, clearance_finish=max(lock, far_edge(truth)))
            row = dict(layout=layout, seed=noise, sensor=sensor, **metrics)
            write(path, row)
        if (row["params"], row["layout"], row["seed"]) != (912, layout, noise):
            raise ValueError(path)
        rows.append(row)
    return s, condition, dict(**statistics(rows), episodes=rows)


def main():
    historical = read(Path("runs/rss_supplement/p0/go2w_sensitivity.json"))
    SCAN.mkdir(parents=True, exist_ok=True)
    with ZipFile(PACKAGE / "data/go2w_region_02.zip") as source:
        for name in ("commands", "frames", "proposals"):
            source.extract(f"{CAPTURE}/{name}.jsonl", SCAN)
    for seed in SEEDS:
        name = f"flynav_core_v2_s{seed}"
        model, _ = load_core(MODELS / f"{name}.pt")
        assert model.config.dynamic_v2 and model.budget()["deployment_parameters"] == 912
        graph = SCAN / f"{name}.onnx"
        if not graph.is_file():
            staged = graph.with_suffix(".pending.onnx")
            export_policy(model, staged)
            staged.replace(graph)
    results = {}
    jobs = []
    for condition, delta, scale in conditions():
        old = historical["conditions"][condition]["flynav_core"]
        assert old["n"] == len(CASES) and all(r["params"] == 905 for r in old["episodes"])
        assert list(delta) == old["delta_xy_half_length_half_width_m"] and scale == old["delay_scale"]
        results[condition] = dict(delta_xy_half_length_half_width_m=delta, delay_scale=scale,
                                  flynav_core_s101=statistics(old["episodes"]))
        jobs.extend((s, condition, delta, scale) for s in SEEDS)
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn"), initializer=initialize) as pool:
        for s, condition, record in pool.map(run_condition, jobs):
            print(condition, s, record["passed"], "/", record["n"], flush=True)
            results[condition][f"flynav_core_v2_s{s}"] = record
    write(ROOT / "t1_go2w_sensitivity_v2.json", dict(protocol=historical["protocol"], backend="openvino",
          native_threads=1, workers=6, cases_per_condition=11, n_conditions=25, seeds=SEEDS,
          historical_source="runs/rss_supplement/p0/go2w_sensitivity.json", conditions=results))


if __name__ == "__main__":
    main()
