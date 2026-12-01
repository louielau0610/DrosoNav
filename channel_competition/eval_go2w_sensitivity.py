"""Paired offline sensitivity to reconstruction errors and actuator delay."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from channel_competition.eval_go2w_pure_neural import (
    PACKAGE, PERTURBATION_SEEDS, closed_loop, far_edge, make_shadow, reconstruct, traversal_site,
)
from channel_competition.flynav_core import load_core
from channel_competition.policy_runtime import export_policy
from common.experiment import save_json


ROOT = Path("runs/rss_supplement/p0")
ARCHIVE = Path("runs/paper_v3/go2w_region_eval/four_obstacles_jWXKJ1")


def conditions():
    yield "nominal", (0, 0, 0, 0), 1.0
    for axis, label in enumerate(("x", "y", "half_length", "half_width")):
        changes = (-6, -4, -2, 2, 4, 6) if axis < 2 else (1, 2, 3)
        for cm in changes:
            delta = [0.0] * 4
            delta[axis] = cm / 100
            yield f"{label}_{cm:+d}cm", delta, 1.0
    for cm in (1, 2, 3):
        yield f"both_halves_+{cm}cm", (0, 0, cm / 100, cm / 100), 1.0
    for factor in (0.8, 1.2, 1.5):
        yield f"delay_{factor:.1f}", (0, 0, 0, 0), factor


def statistics(rows):
    gaps = np.array([r["min_axis_gap_m"] for r in rows])
    passed = sum(r["passed"] for r in rows)
    return dict(n=len(rows), passed=passed, pass_rate=passed / len(rows),
                outcomes=dict(Counter(r["outcome"] for r in rows)), min_gap_m=float(gaps.min()),
                mean_min_gap_m=float(gaps.mean()), median_min_gap_m=float(np.median(gaps)),
                p05_min_gap_m=float(np.quantile(gaps, 0.05)),
                min_boundary_gap_m=min(r["min_boundary_gap_m"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--pilot-checkpoint", type=Path, help="One final v2 checkpoint for the offline Stage-1 comparison")
    parser.add_argument("--baseline-summary", type=Path, help="Archived 905-parameter sensitivity JSON for the paired comparison")
    args = parser.parse_args()
    if bool(args.pilot_checkpoint) != bool(args.baseline_summary):
        parser.error("Supply --pilot-checkpoint and --baseline-summary together")
    torch.set_num_threads(1)
    pilot = args.pilot_checkpoint is not None
    folder = args.output / ("go2w_v22_scan" if pilot else "go2w_scan")
    folder.mkdir(parents=True, exist_ok=True)
    site, lock, layouts, starts, _, _, response = reconstruct(args.archive)
    checkpoint = args.pilot_checkpoint or PACKAGE / "models/flynav_core/flynav_core_s101.pt"
    model, training = load_core(checkpoint)
    if pilot:
        budget = model.budget()
        seed = training["seed"]
        if (seed not in (101, 202, 303, 404, 505) or checkpoint.name != f"flynav_core_v2_s{seed}.pt" or
            not model.config.dynamic_v2 or (budget["deployment_parameters"], budget["dynamic_scalars"]) != (912, 81)):
            parser.error("Expected a final dynamic v2 model (912 parameters, 81 dynamic scalars)")
        training_seed = seed
        baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
    runtime = folder / checkpoint.with_suffix(".onnx").name
    export_policy(model, runtime)
    _, pose, velocity = starts[0.0]
    cases = [(layout, 0) for layout in ("lock", "narrow", "wide")]
    cases += [(layout, seed) for layout in ("narrow", "wide") for seed in PERTURBATION_SEEDS]
    results, comparisons = {}, {}
    for condition, delta, scale in conditions():
        results[condition] = {}
        for method in (("flynav_core",) if pilot else ("flynav_core", "v37_region")):
            sub = folder / condition / method
            sub.mkdir(parents=True, exist_ok=True)
            case_file = sub / "episodes.json"
            if not pilot and case_file.is_file():
                rows = json.loads(case_file.read_text(encoding="utf-8"))
            else:
                rows = []
                plant = response.copy()
                plant[:, 1] *= scale
                for layout, seed in cases:
                    estimate = layouts[layout]
                    truth = estimate.copy()
                    truth[:, :4] += delta
                    nominal_finish = max(lock, far_edge(estimate))
                    scene = traversal_site(site, nominal_finish)
                    core = method == "flynav_core"
                    shadow = make_shadow(scene, method, seed, checkpoint if core else None,
                                         runtime if core else None, False, "openvino")
                    sensor = "occlusion_noise" if seed else "occlusion"
                    metrics = closed_loop(shadow, truth, pose, velocity, plant, sub / f"{layout}_{seed}.npz",
                                          seed=seed, sensor=sensor, estimated_boxes=estimate,
                                          clearance_finish=max(lock, far_edge(truth)))
                    rows.append(dict(layout=layout, seed=seed, sensor=sensor, **metrics))
                save_json(case_file, rows)
            results[condition][method] = dict(delta_xy_half_length_half_width_m=delta, delay_scale=scale,
                                               **statistics(rows), episodes=rows)
            if pilot:
                old = baseline["conditions"][condition][method]
                if (sorted((r["layout"], r["seed"], r["sensor"]) for r in rows) !=
                    sorted((r["layout"], r["seed"], r["sensor"]) for r in old["episodes"]) or
                    any(r["params"] != 905 for r in old["episodes"]) or
                    old["delta_xy_half_length_half_width_m"] != list(delta) or old["delay_scale"] != scale or
                    not np.array_equal(response, baseline["response_tau_delay_gain"])):
                    raise ValueError(f"Historical protocol differs at {condition}")
                results[condition] = dict(delta_xy_half_length_half_width_m=list(delta), delay_scale=scale,
                                          **statistics(rows), passed_905=old["passed"])
            elif condition == "nominal":
                archive = Path("runs/paper_v3/round35/field") / method / "go2w_episodes.json"
                prior = {(r["layout"], r["seed"]): r for r in json.loads(archive.read_text(encoding="utf-8"))["episodes"]
                         if r["task"] == "four_obstacles_causal_traverse"}
                pairs = [(r, prior[r["layout"], r["seed"]]) for r in rows]
                comparisons[method] = dict(n=len(pairs), identical_outcomes=sum(a["outcome"] == b["outcome"] for a,b in pairs),
                                           max_abs_min_gap_difference_m=max(abs(a["min_axis_gap_m"]-b["min_axis_gap_m"]) for a,b in pairs))
            print(condition, method, statistics(rows), flush=True)
    if pilot:
        save_json(args.output / "go2w_v22_sensitivity.json", dict(
            protocol=baseline["protocol"], evidence_type="kinematic_closed_loop_from_archived_MID360",
            capture=args.archive.name, checkpoint=checkpoint.name, deployment_parameters=912, dynamic_scalars=81,
            training_seeds=[training_seed], backend="openvino_fp32_cpu", episodes_per_condition=len(cases),
            conditions_evaluated=len(results), total_episodes=sum(row["n"] for row in results.values()),
            baseline_source=args.baseline_summary.name, baseline_checkpoint="flynav_core_s101.pt",
            response_tau_delay_gain=response.tolist(), conditions=results,
        ))
        return
    save_json(args.output / "go2w_sensitivity.json", dict(
        protocol="Four-obstacle causal traverse from t=0. All four physical boxes share the indicated systematic error relative to their nominal estimated centers and local half sizes. Visibility and collisions use the perturbed truth; detected visible boxes retain the nominal reconstruction plus the original paired noise. The controller reference and arena remain nominal; scoring requires the rear to clear the physical far edge and recorded lock. Delay scales both command delay axes only. One factor at a time except the explicitly joint inflation. Nominal is also the 1.0 delay condition.",
        response_tau_delay_gain=response.tolist(), nominal_replication=comparisons, conditions=results))


if __name__ == "__main__":
    main()
