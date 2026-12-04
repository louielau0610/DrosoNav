"""Unified five-family legged Go2 benchmark for paper evaluation and ablations.

Runs end-to-end closed-loop MuJoCo episodes from t=0 with zero external cue gates,
zero monkey-patches and identical causal perception/localization across all neural
and classical controllers.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from channel_competition.paper_worlds import HELDOUT_LAYOUT_SEED, VALIDATION_LAYOUT_SEED, heldout_suite, validation_suite
from common.experiment import save_json

DATA_DIR = Path(__file__).with_name("data")


def _mirror_spec(spec, name, sign):
    out = deepcopy(spec)
    out["name"] = name
    out["mirror"] = sign
    out["start"] = [out["start"][0], sign * out["start"][1], sign * out["start"][2]]
    out["goal"] = [out["goal"][0], sign * out["goal"][1], sign * out["goal"][2]]
    for obj in out["objects"]:
        obj["center"] = [obj["center"][0], sign * obj["center"][1]]
        obj["yaw"] = sign * obj.get("yaw", 0.0)
        if "motion" in obj:
            obj["motion"]["offsets"] = [[dx, sign * dy] for dx, dy in obj["motion"]["offsets"]]
    return out


def _phase_shift_spec(spec, name, shift_s):
    out = deepcopy(spec)
    out["name"] = name
    for obj in out["objects"]:
        if "motion" not in obj:
            continue
        times = np.asarray(obj["motion"]["times"], dtype=float)
        offsets = np.asarray(obj["motion"]["offsets"], dtype=float)
        repeat = obj["motion"].get("repeat", False)
        period = times[-1]
        sample_t = (shift_s % period) if repeat else min(shift_s, period)
        base = np.array([np.interp(sample_t, times, offsets[:, k]) for k in range(2)])
        obj["center"] = [obj["center"][0] + float(base[0]), obj["center"][1] + float(base[1])]
        shifted_times = [0.0]
        shifted_offsets = [[0.0, 0.0]]
        for t, off in zip(times, offsets):
            if t > sample_t + 1e-6:
                shifted_times.append(float(t - sample_t))
                shifted_offsets.append([float(off[0] - base[0]), float(off[1] - base[1])])
        if repeat:
            for t, off in zip(times, offsets):
                if 0.0 < t <= sample_t + 1e-6:
                    shifted_times.append(float(period - sample_t + t))
                    shifted_offsets.append([float(off[0] - base[0]), float(off[1] - base[1])])
        obj["motion"]["times"] = shifted_times
        obj["motion"]["offsets"] = shifted_offsets
    return out


def _build_return_case(name, family, pattern, x, y, hx, hy, yaw, walls, times, dx, dy, seed, intent_seed, sign):
    objs = [
        dict(name=f"wall_{i + 1}", center=[wx, sign * wy], half_size=[whx, why], yaw=0.0)
        for i, (wx, wy, whx, why) in enumerate(walls)
    ]
    objs.append(
        dict(
            name="crossing",
            center=[x, sign * y],
            half_size=[hx, hy],
            yaw=0.0,
            motion=dict(times=times, offsets=[[ox, sign * oy] for ox, oy in zip(dx, dy)]),
        )
    )
    return dict(
        family=family,
        seed=seed,
        intent_seed=intent_seed,
        deadline_s=40.0,
        spec=dict(
            name=name,
            family=family,
            pattern=pattern,
            mirror=sign,
            start=[0.0, 0.0, sign * yaw],
            goal=[9.0, 0.0, 0.0],
            length=9.0,
            limits=[-1.5, 11.0, -3.1, 3.1],
            occlusion=True,
            objects=objs,
        ),
    )


def benchmark_suite():
    """24-episode, 5-family, mirror-balanced legged Go2 benchmark suite."""
    cases = []

    # 1. Static Clutter & Staggered Passages (4 cases)
    four_walls = json.loads((DATA_DIR / "four_walls.json").read_text(encoding="utf-8"))
    for label, sign, s_off in (("R", 1, 0), ("L", -1, 1)):
        spec = _mirror_spec(four_walls["spec"], f"four_walls_{label}", sign)
        spec["family"] = "static_clutter"
        cases.append(
            dict(
                family="static_clutter",
                seed=four_walls["seed"] + s_off,
                intent_seed=four_walls["intent_seed"] + s_off,
                deadline_s=55.0,
                spec=spec,
            )
        )
    for label, sign, s_off in (("L", 1, 0), ("R", -1, 1)):
        objs = [
            dict(name="wall_1", center=[2.65, sign * (-0.44)], half_size=[0.19, 0.86], yaw=0.0),
            dict(name="wall_2", center=[5.35, sign * 0.60], half_size=[0.17, 0.78], yaw=0.0),
        ]
        cases.append(
            dict(
                family="static_clutter",
                seed=24152 + s_off,
                intent_seed=9412 + s_off,
                deadline_s=40.0,
                spec=dict(
                    name=f"offset_walls_{label}",
                    family="static_clutter",
                    pattern="offset_walls",
                    mirror=sign,
                    start=[0.0, 0.0, sign * 0.12],
                    goal=[9.0, 0.0, 0.0],
                    length=9.0,
                    limits=[-1.5, 11.0, -3.1, 3.1],
                    occlusion=True,
                    objects=objs,
                ),
            )
        )

    # 2. Competing / Symmetric Deadlock Walls (4 cases — v37 timed out 16/16 here)
    for label, sign, s_off in (("L", 1, 0), ("R", -1, 1)):
        objs = [
            dict(name="wall_1", center=[2.72, sign * (-0.08)], half_size=[0.18, 0.85], yaw=0.0),
            dict(name="wall_2", center=[4.95, sign * 0.57], half_size=[0.19, 0.88], yaw=0.0),
        ]
        cases.append(
            dict(
                family="competing_walls",
                seed=24153 + s_off,
                intent_seed=9413 + s_off,
                deadline_s=40.0,
                spec=dict(
                    name=f"contest_wall_{label}",
                    family="competing_walls",
                    pattern="competing_wall",
                    mirror=sign,
                    start=[0.0, 0.0, sign * 0.04],
                    goal=[9.0, 0.0, 0.0],
                    length=9.0,
                    limits=[-1.5, 11.0, -3.1, 3.1],
                    occlusion=True,
                    objects=objs,
                ),
            )
        )
    for label, sign, s_off in (("L", 1, 0), ("R", -1, 1)):
        objs = [
            dict(name="wall_1", center=[2.80, sign * (-0.03)], half_size=[0.18, 0.90], yaw=0.0),
            dict(name="wall_2", center=[5.40, sign * 0.75], half_size=[0.18, 0.82], yaw=0.0),
        ]
        cases.append(
            dict(
                family="competing_walls",
                seed=24201 + s_off,
                intent_seed=9501 + s_off,
                deadline_s=40.0,
                spec=dict(
                    name=f"symmetric_blocker_{label}",
                    family="competing_walls",
                    pattern="symmetric_blocker",
                    mirror=sign,
                    start=[0.0, 0.0, sign * 0.02],
                    goal=[9.0, 0.0, 0.0],
                    length=9.0,
                    limits=[-1.5, 11.0, -3.1, 3.1],
                    occlusion=True,
                    objects=objs,
                ),
            )
        )

    # 3. Dynamic Crossing & Stationary-Hold Stress (4 cases)
    for label, sign, s_off in (("L", 1, 0), ("R", -1, 1)):
        objs = [
            dict(
                name="crossing_1",
                center=[2.4, sign * (-1.6)],
                half_size=[0.24, 0.30],
                yaw=0.0,
                motion=dict(times=[0.0, 1.0, 7.0, 13.0], offsets=[[0.0, 0.0], [0.0, 0.0], [0.0, sign * 3.2], [0.0, 0.0]], repeat=True),
            ),
            dict(name="wall_1", center=[4.6, sign * 0.75], half_size=[0.18, 0.85], yaw=0.0),
            dict(
                name="crossing_2",
                center=[6.6, sign * 1.5],
                half_size=[0.24, 0.30],
                yaw=0.0,
                motion=dict(times=[0.0, 2.0, 8.5, 15.0], offsets=[[0.0, 0.0], [0.0, 0.0], [0.0, sign * (-3.0)], [0.0, 0.0]], repeat=True),
            ),
        ]
        cases.append(
            dict(
                family="dynamic_crossing",
                seed=26101 + s_off,
                intent_seed=11101 + s_off,
                deadline_s=45.0,
                spec=dict(
                    name=f"steady_cross_{label}",
                    family="dynamic_crossing",
                    pattern="steady_cross",
                    mirror=sign,
                    start=[0.0, 0.0, sign * 0.04],
                    goal=[9.5, 0.0, 0.0],
                    length=9.5,
                    limits=[-1.5, 11.0, -3.1, 3.1],
                    occlusion=True,
                    objects=objs,
                ),
            )
        )
    for label, sign, s_off in (("L", 1, 0), ("R", -1, 1)):
        # Stationary-in-lane crosser (never moves) + follow-up wall
        objs = [
            dict(name="stalled_crosser", center=[2.6, sign * 0.05], half_size=[0.28, 0.42], yaw=0.0),
            dict(name="wall_1", center=[5.0, sign * (-0.70)], half_size=[0.18, 0.85], yaw=0.0),
        ]
        cases.append(
            dict(
                family="dynamic_crossing",
                seed=26201 + s_off,
                intent_seed=11201 + s_off,
                deadline_s=40.0,
                spec=dict(
                    name=f"stationary_hold_{label}",
                    family="dynamic_crossing",
                    pattern="stationary_hold",
                    mirror=sign,
                    start=[0.0, 0.0, sign * 0.03],
                    goal=[9.0, 0.0, 0.0],
                    length=9.0,
                    limits=[-1.5, 11.0, -3.1, 3.1],
                    occlusion=True,
                    objects=objs,
                ),
            )
        )

    # 4. Returning / Oblique Reversals & Rear Pursuit (8 cases — mechanism_11 unseen layouts, end-to-end!)
    mech11 = [
        (
            "arc",
            "return",
            2.0, -1.34, 0.255, 0.30, 0.032,
            [(4.18, -0.45, 0.17, 0.78), (5.94, 0.50, 0.16, 0.76)],
            [0.0, 0.75, 2.94, 4.37, 6.20, 7.84, 32.0],
            [0.0, 0.0, 0.13, 0.22, -0.09, -0.22, -0.22],
            [0.0, 0.0, 1.53, 1.95, 0.18, -0.40, -0.40],
            30151, 15151,
        ),
        (
            "inset",
            "return",
            1.85, -1.29, 0.27, 0.29, 0.048,
            [(3.88, -0.47, 0.18, 0.68), (5.61, 0.43, 0.17, 0.79)],
            [0.0, 0.91, 3.06, 4.01, 5.74, 7.45, 32.0],
            [0.0, 0.0, 0.07, 0.13, -0.04, -0.14, -0.14],
            [0.0, 0.0, 1.42, 1.84, 0.15, -0.42, -0.42],
            30152, 15152,
        ),
        (
            "sweep",
            "lateral",
            1.46, -1.76, 0.22, 0.27, 0.015,
            [(4.54, -0.49, 0.15, 0.66), (6.08, 0.51, 0.18, 0.71)],
            [0.0, 1.48, 3.65, 5.24, 32.0],
            [0.0, 0.0, 0.03, 0.06, 0.06],
            [0.0, 0.0, 1.85, 3.02, 3.02],
            30153, 15153,
        ),
        (
            "rear",
            "following",
            -0.89, -0.10, 0.18, 0.22, 0.021,
            [(4.42, -0.48, 0.16, 0.75), (6.02, 0.57, 0.17, 0.71)],
            [0.0, 0.30, 2.15, 2.45, 32.0],
            [0.0, 0.0, 1.70, 1.82, 1.82],
            [0.0, 0.0, 0.085, 0.095, 0.095],
            30154, 15154,
        ),
    ]
    for base_name, pat, x, y, hx, hy, yaw, walls, times, dx, dy, seed, iseed in mech11:
        for side, sign in (("L", 1), ("R", -1)):
            cases.append(
                _build_return_case(
                    f"{base_name}_{side}",
                    "returning_and_rear",
                    pat,
                    x, y, hx, hy, yaw, walls, times, dx, dy,
                    seed, iseed, sign,
                )
            )

    # 5. Dense Interleaved Mixed (5 static + 3 dynamic, 4 cases)
    crossing = json.loads((DATA_DIR / "crossing.json").read_text(encoding="utf-8"))
    for label, sign, s_off in (("R", 1, 0), ("L", -1, 1)):
        spec = _mirror_spec(crossing["spec"], f"interleaved_5s3d_{label}", sign)
        spec["family"] = "dense_mixed"
        cases.append(
            dict(
                family="dense_mixed",
                seed=crossing["seed"] + s_off,
                intent_seed=crossing["intent_seed"] + s_off,
                deadline_s=85.0,
                spec=spec,
            )
        )
    for label, sign, s_off in (("R", 1, 10), ("L", -1, 11)):
        spec = _mirror_spec(crossing["spec"], f"interleaved_5s3d_phase2_{label}", sign)
        spec = _phase_shift_spec(spec, f"interleaved_5s3d_phase2_{label}", 2.0)
        spec["family"] = "dense_mixed"
        cases.append(
            dict(
                family="dense_mixed",
                seed=crossing["seed"] + s_off,
                intent_seed=crossing["intent_seed"] + s_off,
                deadline_s=85.0,
                spec=spec,
            )
        )

    return cases


CONTROLLER_PRESETS = {
    "orca_3dlp": dict(controller="orca_3dlp"),
    "c3bf_qp_cal": dict(controller="c3bf_qp_cal"),
    "orca": dict(controller="orca"),
    "c3bf_qp": dict(controller="c3bf_qp"),
    "v37": dict(controller="bio_direct", controller_label="v37"),
    "v38_yield": dict(
        controller="bio_v38",
        controller_label="v38_yield",
        v38_config=dict(fix_yield_write=True, fix_upstream_withdrawal=True, fix_wall_commitment=False),
    ),
    "v38_full": dict(
        controller="bio_v38",
        controller_label="v38_full",
        v38_config=dict(fix_yield_write=True, fix_upstream_withdrawal=True, fix_wall_commitment=True),
    ),
    "ablation_global_clamp": dict(
        controller="bio_v38",
        controller_label="ablation_global_clamp",
        v38_config=dict(
            fix_yield_write=True,
            fix_upstream_withdrawal=False,
            fix_wall_commitment=True,
            ablate_global_clamp=True,
        ),
    ),
    "ablation_no_yield_mem": dict(
        controller="bio_v38",
        controller_label="ablation_no_yield_mem",
        v38_config=dict(
            fix_yield_write=True,
            fix_upstream_withdrawal=True,
            fix_wall_commitment=True,
            ablate_no_yield_memory=True,
        ),
    ),
    "ablation_unit_pop": dict(
        controller="bio_v38",
        controller_label="ablation_unit_pop",
        v38_config=dict(
            fix_yield_write=True,
            fix_upstream_withdrawal=True,
            fix_wall_commitment=True,
            ablate_unit_population=True,
        ),
    ),
    "astar_dynamic_mppi": dict(controller="astar_dynamic_mppi", controller_label="astar_dynamic_mppi"),
    "astar_dynamic_mppi_64": dict(controller="astar_dynamic_mppi", controller_label="astar_dynamic_mppi_64",
                                 classical_parameters=dict(mppi_samples=64)),
    "astar_dwa": dict(controller="astar_dwa", controller_label="astar_dwa"),
    "apf": dict(controller="apf", controller_label="apf"),
}

CORE_ABLATIONS = {
    "core_global_clamp": dict(source_aware_withdrawal=False, global_clamp_ablation=True),
    "core_veto_yield": dict(non_veto_yield_write=False),
    "core_no_yield_memory": dict(retain_yield_memory=False),
    "core_no_intent": dict(no_intent_ablation=True),
    "core_unit_population": dict(unit_population_ablation=True),
    "core_single_timescale": dict(single_timescale_ablation=True),
    "core_fixed_release": dict(fixed_release_gate=0.24),
}
CONTROLLER_PRESETS["core_no_intent"] = dict(controller="flynav_core", controller_label="core_no_intent",
                                           controller_checkpoint=str(Path(__file__).with_name("models") /
                                                                     "flynav_core/flynav_core_s101.pt"),
                                           core_config=CORE_ABLATIONS["core_no_intent"])
TRAIN_SEEDS = (101, 202, 303)
TRAINED = ("flynav_core", "gru_matched", "gru_large")
P1_TRAINED = ("flynav_core_retrain_undirected_yield", "gru_m2_matched", "flynav_core_retrain_single_timescale",
              "cfc_m2_matched")
SUPPLEMENT_TRAINED = (
    "flynav_core_v2_randinit", "flynav_core_v2_randinit_round0", "track_attn_gru_m2",
    "gru_m2_matched_bc_only", "gru_m2_maxpool_large_bc_only",
    "gru_m2_matched_bc_ppo", "gru_m2_maxpool_large_bc_ppo",
    "gru_m2_matched_bc_ppo_ft", "gru_m2_maxpool_large_bc_ppo_ft",
)
V2_TRAINED = (
    "flynav_core_v2",
    "flynav_core_v2_retrain_undirected_yield",
    "flynav_core_v2_retrain_no_retreat_turn",
    "flynav_core_v2_retrain_single_timescale",
    "gru_m2_maxpool_large",
)
P0_INITIAL = tuple(f"{method}_init_s101" for method in TRAINED)
P0_ABLATIONS = {
    "core_mask_only_yield": dict(mask_only_yield_ablation=True),
    "core_undirected_yield": dict(mask_only_yield_ablation=True, undirected_yield_trigger=True),
    "core_m2_single_scale": dict(m2_single_scale_ablation=True),
    "core_m2_no_aperture_corridor": dict(m2_no_aperture_corridor_ablation=True),
}
BIO_ABLATIONS = {
    "core_no_pfl3": dict(no_pfl3_ablation=True),
    "core_no_mutual_inhib": dict(no_mutual_inhibition_ablation=True),
    "core_no_self_excit": dict(no_self_excitation_ablation=True),
    "core_no_intent_no_mutual_inhib": dict(no_intent_ablation=True, no_mutual_inhibition_ablation=True),
}
V2_ABLATIONS = {
    "core_v2_undirected_yield": dict(mask_only_yield_ablation=True, undirected_yield_trigger=True),
    "core_v2_no_retreat": dict(no_yield_retreat_ablation=True),
    "core_v2_no_yield_steer": dict(no_yield_steering_ablation=True),
    "core_v2_no_retreat_turn": dict(no_yield_retreat_ablation=True, no_yield_steering_ablation=True),
    "core_v2_single_timescale": dict(single_timescale_ablation=True),
}
SUPPLEMENT_LESIONS = {
    "v2_no_aperture_corridor": dict(m2_no_aperture_corridor_ablation=True),
    "v2_undirected_yield": dict(mask_only_yield_ablation=True, undirected_yield_trigger=True),
    "v2_global_clamp": dict(global_clamp_ablation=True),
    "v2_no_intent_no_mutual_inhib": dict(no_intent_ablation=True, no_mutual_inhibition_ablation=True),
    "v2_no_pfl3": dict(no_pfl3_ablation=True),
    "v2_no_mutual_inhib": dict(no_mutual_inhibition_ablation=True),
    "v2_no_self_excit": dict(no_self_excitation_ablation=True),
}
SEEDED_ABLATIONS = {
    f"{name}_s{seed}": (seed, flags)
    for name, flags in (CORE_ABLATIONS | P0_ABLATIONS | BIO_ABLATIONS | V2_ABLATIONS).items() for seed in TRAIN_SEEDS
}
SEEDED_ABLATIONS.update({
    f"{method}_s{seed}": (seed, flags) for method, flags in SUPPLEMENT_LESIONS.items()
    for seed in (*TRAIN_SEEDS, 404, 505)
})
CAPACITIES = ("flynav_core_u4", "flynav_core_u16")
FORMAL_BASELINES = ("v38_full", "v37", "astar_dynamic_mppi", "astar_dynamic_mppi_64", "astar_dwa", "apf")
FORMAL_METHODS = (
    *(f"{method}_s{seed}" for method in TRAINED for seed in TRAIN_SEEDS),
    *FORMAL_BASELINES, *CORE_ABLATIONS, *(f"{method}_s101" for method in CAPACITIES),
)


def resolve_controller(name, models, runtime_dir, reuse_graphs, *, telemetry=True, backend="onnxruntime"):
    """Resolve frozen interventions against their named seed (101 when omitted)."""
    if name in CONTROLLER_PRESETS and name not in CORE_ABLATIONS:
        return CONTROLLER_PRESETS[name]
    import torch
    from channel_competition.flynav_core import load_core
    from channel_competition.gru_navigation import load_gru
    from channel_competition.policy_runtime import export_policy

    torch.set_num_threads(1)
    seed, options = SEEDED_ABLATIONS.get(name, (101, (CORE_ABLATIONS | P0_ABLATIONS | BIO_ABLATIONS | V2_ABLATIONS).get(name)))
    base_name = name.rsplit("_s", 1)[0] if name in SEEDED_ABLATIONS else name
    if options is not None:
        selected = f"flynav_core_v2_s{seed}" if base_name in V2_ABLATIONS or base_name in SUPPLEMENT_LESIONS else f"flynav_core_s{seed}"
    else:
        selected = name
    path = models / f"{selected}.pt"
    graph = runtime_dir / f"{name}.onnx"
    controller = "flynav_core" if selected.startswith("flynav_core") else "gru"
    if not reuse_graphs or not graph.is_file():
        model, _ = load_core(path, options) if controller == "flynav_core" else load_gru(path)
        pending = graph.with_suffix(".pending.onnx")
        export_policy(model, pending, telemetry=telemetry)
        pending.replace(graph)
    return dict(
        controller=controller, controller_label=name, controller_checkpoint=str(path.resolve()),
        controller_runtime=str(graph.resolve()), controller_backend=backend, core_config=options,
    )


def _run_one(args):
    from channel_competition.bio_simulation import navigate, protocol
    folder, case, preset_name, checkpoint, preset = args
    plan = protocol("object_axis")
    plan.update(
        deadline_s=case["deadline_s"],
        stop_on_contact=True,
        align_start_after_warmup=True,
        intent_seed=case["intent_seed"],
        bio_checkpoint=str(Path(checkpoint).resolve()),
        paper_schedule=True,
        stop_on_unsafe="pair" in case,
        **preset,
    )
    from channel_competition.policy_runtime import CORE_ACTIVITY

    pattern = case["spec"].get("pattern", "legacy")
    keep_mechanism = (
        pattern == "symmetric_wall"
        or pattern in ("arc", "rear")
    )
    trace_mask_probe = pattern in ("arc", "rear") and preset_name in ("core_mask_only_yield", "core_undirected_yield")
    plan["trace_activity"] = CORE_ACTIVITY if trace_mask_probe or (keep_mechanism and preset_name in (
        "flynav_core_s101", "core_global_clamp")) else ()
    if "supplement_trace" in preset:
        plan["trace_activity"] = preset["supplement_trace"]
    ep_dir = Path(folder) / preset_name / case["spec"]["name"]
    ep_dir.mkdir(parents=True, exist_ok=True)
    row = navigate((ep_dir, case["spec"], case["seed"], plan, False))
    result = dict(
        preset=preset_name,
        family=case["family"],
        pattern=pattern,
        case=case["spec"]["name"],
        layout_pair=case.get("pair"),
        physics_seed=case["seed"],
        intent_seed=case["intent_seed"],
        safe_completed=bool(row["physical_event_free_completed"]),
        collision=bool(row["collision"]),
        boundary=bool(row["footprint_boundary_violation"]),
        tilt=bool(row["tilt_violation"]),
        fallen=bool(row["fallen"]),
        timeout=bool(not row["completed"] and row["elapsed_s"] >= case["deadline_s"]
                     and not row["collision"] and not row["fallen"]),
        elapsed_s=float(row["elapsed_s"]),
        completion_time_s=row["completion_time_s"],
        min_clearance_m=float(row["min_clearance_m"]),
        mean_ms=float(row["controller_mean_ms"]),
        p95_ms=float(row["controller_p95_ms"]),
        state_neural_mean_ms=float(row["state_neural_mean_ms"]),
        state_neural_p95_ms=float(row["state_neural_p95_ms"]),
        decisions=row["controller_decisions"],
        decisions_over_100_ms=row["controller_decisions_over_100_ms"],
        params=int(row["controller_budget"].get("deployment_parameters", row["controller_budget"].get("trainable_parameters", 0))),
        source=row["source"], neural_trace=row["controller"]["trace"], contact_events=row["contact_events"],
        actual_initial_pose=row["actual_initial_pose"],
    )
    if "comparison_group" in preset:
        result["comparison_group"] = preset["comparison_group"]
    staged = ep_dir / "paper_episode.pending"
    for field in ("infeasible_decisions", "slack_active", "hard_satisfied"):
        if field in row["controller_budget"]:
            result[field] = row["controller_budget"][field]
    save_json(staged, result)
    staged.replace(ep_dir / "paper_episode.json")
    return result


def summarize(rows, presets):
    families = list(dict.fromkeys(r["family"] for r in rows))
    table = {}
    for p in presets:
        sub = [r for r in rows if r["preset"] == p]
        passed = [r for r in sub if r["safe_completed"]]
        by_fam = {}
        for f in families:
            fsub = [r for r in sub if r["family"] == f]
            by_fam[f] = dict(
                n=len(fsub),
                passed=sum(r["safe_completed"] for r in fsub),
                contacts=sum(r["collision"] for r in fsub),
                timeouts=sum(r["timeout"] for r in fsub),
            )
        table[p] = dict(
            n=len(sub),
            passed=len(passed),
            pass_rate=len(passed) / max(1, len(sub)),
            contacts=sum(r["collision"] for r in sub),
            timeouts=sum(r["timeout"] for r in sub),
            boundary=sum(r["boundary"] for r in sub),
            mean_pass_s=float(np.mean([r["completion_time_s"] for r in passed])) if passed else None,
            mean_ms=float(np.mean([r["mean_ms"] for r in sub])) if sub else None,
            p95_ms=float(np.mean([r["p95_ms"] for r in sub])) if sub else None,
            params=sub[0]["params"] if sub else 0,
            by_family=by_fam,
        )
    return table


def physical_validation_suite():
    cases, _ = validation_suite()
    return [dict(family=spec["family"], pair=spec["name"].rsplit("_", 1)[0],
                 seed=VALIDATION_LAYOUT_SEED+10+i//2, intent_seed=VALIDATION_LAYOUT_SEED+100+i//2,
                 deadline_s=54.0, spec=spec) for i, spec in enumerate(cases)]


def compatible_extension(previous, requested):
    keys = ("comparison_group", "planner_tuning", "suite", "cases", "models", "bio_checkpoint", "protocol_round", "layout_seed")
    return (all(previous.get(k) == requested.get(k) for k in keys)
            and previous.get("onnx_backend", "onnxruntime") == requested.get("onnx_backend", "onnxruntime")
            and previous.get("command_delay_steps", 0) == requested.get("command_delay_steps", 0)
            and set(previous["controllers"]).issubset(requested["controllers"]))


def main():
    from channel_competition.bio_navigation import DEFAULT_CHECKPOINT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("pilot24", "heldout100", "calibration100", "validation40"), default="pilot24")
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=(*CONTROLLER_PRESETS, *P0_INITIAL, *P0_ABLATIONS, *BIO_ABLATIONS, *V2_ABLATIONS, *SEEDED_ABLATIONS,
                 *(m for m in FORMAL_METHODS if m not in CONTROLLER_PRESETS),
                 *(f"{m}_s{s}" for m in (*P1_TRAINED, "gru_m2_large", *V2_TRAINED, *SUPPLEMENT_TRAINED) for s in (*TRAIN_SEEDS, 404, 505)),
                 "flynav_core_egress_s101", "flynav_core_contours_s101", "flynav_core_coupled_s101",
                 "flynav_core_domain_s101"),
    )
    parser.add_argument("--layout-seed", type=int, default=None,
                        help="Override layout seed for heldout100 suite (e.g. blind confirmation seeds)")
    parser.add_argument("--command-delay-steps", type=int, default=0,
                        help="Extra 50 Hz command delay steps for closed-loop delay stress testing (5=100ms, 10=200ms)")
    parser.add_argument("--comparison-group", choices=("supplementary_controlled_comparisons",))
    parser.add_argument("--planner-tuning", type=json.loads, default={},
                        help="JSON mapping of geometric controller names to calibration settings")
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--patterns", nargs="+", help="Restrict a diagnostic run to selected geometry patterns")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--backend", choices=("onnxruntime", "openvino"), default="onnxruntime")
    parser.add_argument("--models", type=Path,
                        default=Path(__file__).with_name("models") / "flynav_core")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.workers <= 6:
        parser.error("--workers must be between 1 and 6")
    generators = dict(pilot24=benchmark_suite, validation40=physical_validation_suite,
                      calibration100=lambda: heldout_suite(3_870_011),
                      heldout100=lambda: heldout_suite(HELDOUT_LAYOUT_SEED if args.layout_seed is None else args.layout_seed))
    cases = generators[args.suite]()
    if args.families:
        cases = [c for c in cases if c["family"] in set(args.families)]
    if args.patterns:
        cases = [c for c in cases if c["spec"].get("pattern") in set(args.patterns)]
    if not cases:
        parser.error("No scenarios match the requested families and patterns")
    preset_names = args.controllers or (FORMAL_METHODS if args.suite == "heldout100" else
                                       ["v37", "v38_yield", "v38_full", "ablation_global_clamp", "astar_dynamic_mppi"])
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = args.output / "runtime"
    runtime.mkdir(exist_ok=True)
    manifest = args.output / "manifest.json"
    plan = dict(suite=args.suite, cases=cases, controllers=list(preset_names), models=str(args.models.resolve()),
                bio_checkpoint=str(args.checkpoint.resolve()))
    if args.command_delay_steps > 0:
        plan["command_delay_steps"] = args.command_delay_steps
    if args.comparison_group:
        plan["comparison_group"] = args.comparison_group
    if args.planner_tuning:
        plan["planner_tuning"] = args.planner_tuning
    if args.backend != "onnxruntime":
        plan["onnx_backend"] = args.backend
    if args.suite != "pilot24":
        plan.update(protocol_round=3, layout_seed={
            "heldout100": HELDOUT_LAYOUT_SEED if args.layout_seed is None else args.layout_seed,
            "calibration100": 3_870_011,
            "validation40": VALIDATION_LAYOUT_SEED,
        }[args.suite])
    if args.resume and manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        previous.setdefault("bio_checkpoint", str(DEFAULT_CHECKPOINT.resolve()))
        if not compatible_extension(previous, plan):
            parser.error("The benchmark manifest differs from the prior run")
        plan = dict(previous, **plan)
    old_rows = {}
    summary_path = args.output / "benchmark_summary.json"
    if args.resume and manifest.is_file() and summary_path.is_file():
        published = json.loads(summary_path.read_text(encoding="utf-8"))
        for row in published["episodes"]:
            old_rows[row["preset"], row["case"]] = Path(row["source"]).with_name("paper_episode.json")
    staged_manifest = manifest.with_suffix(".pending")
    save_json(staged_manifest, plan)
    staged_manifest.replace(manifest)
    presets = {}
    jobs, rows = [], []
    # Interleave controller families so each receives the full range of wall-clock load.
    for case in cases:
        for p in preset_names:
            key = (p, case["spec"]["name"])
            previous = old_rows.get(key, args.output / p / key[1] / "paper_episode.json")
            if args.resume and previous.is_file():
                row = json.loads(previous.read_text(encoding="utf-8"))
                if (row["preset"], row["case"]) != key:
                    raise ValueError(f"Episode identity differs from manifest at {previous}")
                rows.append(row)
            else:
                if key in old_rows:
                    raise FileNotFoundError(previous)
                if p not in presets:
                    presets[p] = resolve_controller(p, args.models, runtime, args.resume, backend=args.backend)
                    if args.comparison_group:
                        presets[p] = dict(presets[p], comparison_group=args.comparison_group)
                    if p in args.planner_tuning:
                        presets[p] = dict(presets[p], planner_tuning=args.planner_tuning[p])
                    if args.command_delay_steps > 0:
                        presets[p] = dict(presets[p], command_delay_steps=args.command_delay_steps)
                jobs.append((str(args.output), case, p, str(args.checkpoint), presets[p]))
    print(f"Reused {len(rows)} completed episodes; scheduled {len(jobs)} new episodes", flush=True)
    t0 = time.perf_counter()
    if args.workers <= 1:
        rows.extend(_run_one(j) for j in jobs)
    elif jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_run_one, job) for job in jobs]
            for i, done in enumerate(as_completed(futures), 1):
                rows.append(done.result())
                if i % 50 == 0:
                    print(f"{args.suite} {i}/{len(jobs)} new episodes complete", flush=True)
    rows.sort(key=lambda row: (row["preset"], row["case"]))
    summary = summarize(rows, preset_names)
    staged = summary_path.with_suffix(".pending")
    save_json(
        staged,
        dict(suite=args.suite, layout_seed=plan.get("layout_seed"), protocol_round=plan.get("protocol_round"),
             workers=args.workers, backend=args.backend,
             wall_seconds=time.perf_counter() - t0, controllers=list(preset_names),
             summary=summary, episodes=rows, **({"comparison_group": args.comparison_group} if args.comparison_group else {})),
    )
    staged.replace(summary_path)
    print("\n=== BENCHMARK SUMMARY ===")
    for p, s in summary.items():
        fam_str = " | ".join(f"{f}:{v['passed']}/{v['n']}" for f, v in s["by_family"].items())
        t_str = f"{s['mean_pass_s']:.2f}s" if s["mean_pass_s"] is not None else "-"
        print(
            f"{p:22s} total={s['passed']:2d}/{s['n']:2d} ({100*s['pass_rate']:5.1f}%) "
            f"col={s['contacts']:2d} to={s['timeouts']:2d} bnd={s['boundary']:2d} "
            f"t={t_str:>6s} lat={s['mean_ms']:5.2f}ms params={s['params']:5d} | {fam_str}"
        )


if __name__ == "__main__":
    main()
