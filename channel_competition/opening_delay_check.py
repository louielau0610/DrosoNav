"""Check the fixed one-second sensory release and its timing controls on new mirrored seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from channel_competition.handoff_release import DT, EVIDENCE, ROOT, event_samples, first_reverse, physical, read, save_json
from channel_competition.opening_motor import REPORT as MOTOR_REPORT

RUN = ROOT / "results/opening_delay_01"
REPORT = EVIDENCE / "opening_delay_01.json"
PATHS = EVIDENCE / "opening_delay_01_paths.npz"
SEEDS = (143711, 143712)
OFFSETS = (0, 25, 50, 100)


def trajectory(row):
    with np.load(row["source"]) as trace:
        ticks = np.rint(trace["time"] / DT).astype(int)
        return np.column_stack((ticks, trace["pose"], trace["command"], trace["measured"][:, 0]))


def run_case(item):
    key, case = item
    native = physical(key + "_native", case, 0, 0, RUN)
    reverse = first_reverse(native, case["spec"])
    rows = {"native": native}
    sources = {mode: "native" for mode in ("hold", *(str(n) for n in OFFSETS))}
    opening = None
    if reverse is not None:
        held = physical(key + "_hold", case, reverse, 5500, RUN)
        rows["hold"] = held
        track = trajectory(held)
        _, events = event_samples(dict(case, reverse=reverse), track[:, 0].astype(int), track[:, 1:4], track[:, 6])
        opening = events["opening"]
        sources = {mode: "hold" for mode in sources}
        for ticks in OFFSETS:
            if opening is not None and opening + ticks <= track[-1, 0]:
                mode = str(ticks)
                rows[mode] = physical(key + "_" + mode, case, reverse, opening + ticks, RUN)
                sources[mode] = mode
    return key, dict(case=case, reverse=reverse, opening=opening, episodes=rows, sources=sources)


def verify(cases, paths):
    for key, result in cases.items():
        reverse, opening = result["reverse"], result["opening"]
        if reverse is None:
            continue
        native, held = (paths[key + "_" + mode] for mode in ("native", "hold"))
        np.testing.assert_array_equal(native[native[:, 0] < reverse], held[held[:, 0] < reverse])
        _, events = event_samples(dict(result["case"], reverse=reverse), held[:, 0].astype(int), held[:, 1:4], held[:, 6])
        if events["opening"] != opening:
            raise ValueError(f"Archived opening event differs in {key}")
        for n in OFFSETS:
            if result["sources"][str(n)] != str(n):
                continue
            end = opening + n
            track = paths[f"{key}_{n}"]
            np.testing.assert_array_equal(track[track[:, 0] < end], held[held[:, 0] < end])


def run(workers):
    motor = read(MOTOR_REPORT)
    cases = {}
    for seed in SEEDS:
        for side in (1, -1):
            ref = motor["references"][f"142101_{side}_B"]
            cases[f"{seed}_{side}_B"] = dict(seed=seed, side=side, layout="B", spec=ref["spec"],
                                              observed_rear_limit=ref["observed_rear_limit"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(run_case, cases.items()))
    paths = {key + "_" + mode: trajectory(row) for key, case in results.items() for mode, row in case["episodes"].items()}
    verify(results, paths)
    np.savez_compressed(PATHS, **paths)
    safe = {mode: sum(c["episodes"][c["sources"].get(mode, mode)]["safe"] for c in results.values())
            for mode in ("native", "hold", *(str(n) for n in OFFSETS))}
    save_json(REPORT, dict(cases=results, safe=safe, total=len(cases), new_physical_episodes=len(paths),
                           primary_offset_seconds=1, offset_unit_seconds=DT, gradient_updates=0,
                           checkpoint=motor["checkpoint"], paths=PATHS.as_posix(),
                           columns=["command_tick","post_step_x_m","post_step_y_m","post_step_yaw_rad",
                                    "forward_mps","turn_radps","measured_forward_mps"],
                           design="Fixed before running the two seeds: compare the one-second delayed return to the "
                                  "real rear-boundary input with immediate return, and measure sensitivity at 0.5 and "
                                  "2 seconds. Same B geometry, both mirrors. All cases count; if an event is absent, "
                                  "its branch follows the continuing reference. No replayed or clipped motor commands."))
    print(f"Checked {len(paths)} physical trajectories across {len(cases)} paired conditions. Safe counts {safe}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-archive", action="store_true")
    args = parser.parse_args()
    if args.verify_archive:
        with np.load(PATHS) as paths:
            verify(read(REPORT)["cases"], paths)
        print("Verified the archived opening times and matched physical prefixes.")
    else:
        run(args.workers)
