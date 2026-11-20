"""Exchange recurrent state between native v37 runs with the same walls, map and mirror."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from channel_competition.handoff_release import opening_margin
from channel_competition.wall_handoff import (
    BioNavigator, DT, EVIDENCE, ROOT, WEIGHT, archive, bio_simulation, both_walls, metrics, read, save_json)
from common.go2.geometry import FOOTPRINT

RUN = ROOT / "results/native_memory_01"
REPORT = EVIDENCE / "native_memory_01.json"
STATES = EVIDENCE / "native_memory_01_states.npz"
PATHS = EVIDENCE / "native_memory_01_paths.npz"
DONOR = "140103"
PARTS = {"joint": (0, 1, 2, 3), "population": (0, 1, 2), "intent": (3,)}
OFFSETS = (-50, 0, 50)


def native_cases():
    rear = archive("rear_boundary")
    bases = rear["contexts"]
    cases = {str(c["seed"]): dict(seed=c["seed"], spec=c["spec"], native=c["native"])
             for c in bases.values() if c["side"] == -1 and c["layout"] == "B"}
    extra = {s: rear["episodes"][f"{s}_-1_B_gap_1.8"] for s in (141201, 141202)}
    handoff = archive("handoff_release")["parents"]
    extra.update({s: handoff[f"{s}_-1_B"]["native"] for s in (142101, 142102)})
    delay = archive("opening_delay")["cases"]
    extra.update({s: delay[f"{s}_-1_B"]["episodes"]["native"] for s in (143711, 143712)})
    for seed, row in extra.items():
        cases[str(seed)] = dict(seed=seed, spec=cases[DONOR]["spec"], native=row)
    return cases


def trajectory(row):
    with np.load(row["source"]) as a:
        return np.column_stack((np.rint(a["time"] / DT), a["pose"], a["command"], a["measured"]))


class MemoryProbe(BioNavigator):
    def __init__(self, *args, capture, swaps, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture = capture
        self.swaps = swaps

    def command(self, pose, twist, variance, tracks, step):
        decision = self.last_step is None or step - self.last_step >= self.update_steps
        if decision:
            if step in self.swaps:
                replacements = self.swaps[step]
                self.state = tuple(replacements.get(i, old) for i, old in enumerate(self.state))
            if self.capture is not None:
                self.capture["tick"].append(step)
                for i in PARTS["joint"]:
                    self.capture[str(i)].append(self.state[i].detach().cpu().numpy().copy())
        action = super().command(pose, twist, variance, tracks, step)
        if decision:
            self.trace[-1] = dict(time_s=step * DT, command=action.tolist())
        return action


def simulate(case, name, capture=None, swaps=None, deadline=110.):
    folder = RUN / "episodes" / name
    nav = partial(MemoryProbe, capture=capture, swaps=swaps or {})
    return run_navigator(case, folder, nav, deadline)


def run_navigator(case, folder, nav, deadline):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config = bio_simulation.protocol("object_axis")
    config.update(bio_checkpoint=str(WEIGHT), sampling_mode="deployment", intent_seed=case["seed"] + 100,
                  deadline_s=deadline, align_start_after_warmup=True, stop_on_contact=True, associate_detections=True,
                  remember_box_axes=True, align_first_detection_to_localization=True)
    with patch.object(bio_simulation, "BioNavigator", nav):
        raw = bio_simulation.navigate((folder, case["spec"], case["seed"], config, None, False))
    row = metrics(raw)
    row["two_walls_s"] = both_walls(raw)
    return row


def capture_one(item):
    key, case = item
    data = {s: [] for s in ("tick", "0", "1", "2", "3")}
    row = simulate(case, key + "_native", data)
    path = trajectory(row)
    reference = case["native"]
    if Path(reference["source"]).is_file():
        np.testing.assert_array_equal(path, trajectory(reference))
    else:
        with np.load(STATES) as archived:
            np.testing.assert_array_equal(path, archived[key + "_path"])
    data["path"] = path
    np.savez_compressed(RUN / (key + ".npz"), **data)
    return key, row


def read_plan():
    local = RUN / "plan.json"
    return read(local) if local.exists() else read(REPORT)["plan"]


def capture(workers):
    RUN.mkdir(parents=True, exist_ok=True)
    cases = native_cases()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = dict(pool.map(capture_one, cases.items()))
    pack = {}
    for key in cases:
        with np.load(RUN / (key + ".npz")) as data:
            pack.update({key + "_" + field: data[field] for field in data.files})
    np.savez_compressed(STATES, **pack)
    save_json(RUN / "native.json", rows)


def decision_rows(pack, key):
    path = pack[key + "_path"]
    tick = pack[key + "_tick"]
    idx = np.searchsorted(path[:, 0], tick)
    # The preceding completed physics step supplies the truth pose for offline matching.
    return tick[1:], path[idx[1:] - 1]


def closest(rows, target, mask):
    xy = np.linalg.norm(rows[:, 1:3] - target[1:3], axis=1)
    angle = np.arctan2(np.sin(rows[:, 3] - target[3]), np.cos(rows[:, 3] - target[3]))
    # Mean squared corner displacement of the common rectangular footprint.
    cost = xy**2 + 4 * np.dot(FOOTPRINT, FOOTPRINT) * np.sin(angle / 2)**2
    i = np.flatnonzero(mask)[np.argmin(cost[mask])]
    return i, dict(distance_m=float(xy[i]), heading_deg=float(np.degrees(abs(angle[i]))),
                   measured_speed_difference_mps=float(rows[i, 6]-target[6]),
                   measured_turn_difference_radps=float(rows[i, 7]-target[7]))


def prepare():
    cases = native_cases()
    spec = cases[DONOR]["spec"]
    jobs = {}
    matches = {}
    with np.load(STATES) as pack:
        tracks = {k: decision_rows(pack, k) for k in cases}
        donor_ticks, donor_rows = tracks[DONOR]
        wall = spec["objects"][0]["center"][0]
        eligible = (donor_rows[:, 1] >= wall) & (opening_margin(donor_rows[:, 1:4], spec, -1) > 0)
        pivot = int(np.flatnonzero(eligible)[0])
        donor_tick = int(donor_ticks[pivot])
        tick_limit = 5500 - (round(cases[DONOR]["native"]["time_s"] / DT) - donor_tick)
        def available(k):
            tick, rows = tracks[k]
            return (rows[:, 1] >= wall) & (tick <= tick_limit) & (tick >= 52)
        def put(name, recipient, start, source, src, part="joint", steps=1):
            jobs[name] = dict(recipient=recipient, target_tick=int(start), donor=source, donor_tick=int(src),
                              part=part, decisions=steps)
        failures = [k for k in cases if k != DONOR]
        for k in failures:
            ticks, rows = tracks[k]
            i, distance = closest(rows, donor_rows[pivot], available(k))
            target_tick = int(ticks[i])
            # Control donor is a different timeout trajectory, closest to the same recipient state.
            alternatives = []
            for other in failures:
                if other == k:
                    continue
                ii, gap = closest(tracks[other][1], rows[i], available(other))
                cost = gap["distance_m"]**2 + 4*np.dot(FOOTPRINT, FOOTPRINT)*np.sin(np.radians(gap["heading_deg"])/2)**2
                alternatives.append((cost, other, int(tracks[other][0][ii]), gap))
            _, control, control_tick, control_gap = min(alternatives)
            matches[k] = dict(target_tick=target_tick, donor_tick=donor_tick, gap=distance, control=control,
                              control_tick=control_tick, control_gap=control_gap,
                              opening_margin_m=float(opening_margin(rows[i:i+1,1:4],spec,-1)[0]))
            for off in OFFSETS:
                put(f"{k}_joint_{off}", k, target_tick+off, DONOR, donor_tick+off)
            for part in ("population","intent"):
                put(f"{k}_{part}", k, target_tick, DONOR, donor_tick, part)
            put(k+"_timeout_control", k, target_tick, control, control_tick)
            put(k+"_reverse", DONOR, donor_tick, k, target_tick)
        # Re-inserting the recipient's own four states must reproduce its whole archived trajectory.
        for k in (DONOR, failures[0]):
            tick = donor_tick if k == DONOR else matches[k]["target_tick"]
            put(k+"_self", k, tick, k, tick)
    save_json(RUN / "plan.json", dict(cases=cases, matches=matches, donor_tick=donor_tick, jobs=jobs))


def run_one(item):
    name, job = item
    local = RUN / "episodes" / name / "result.json"
    if local.exists():
        return name, read(local)
    plan = read_plan()
    k, src = job["recipient"], job["donor"]
    with np.load(STATES) as pack:
        ticks = pack[src + "_tick"]
        start = int(np.searchsorted(ticks, job["donor_tick"]))
        assert ticks[start] == job["donor_tick"]
        order = {"constant": [0]*job["decisions"], "backward": range(job["decisions"]-1,-1,-1),
                 "forward": range(job["decisions"])}[job.get("order","forward")]
        values = {i: pack[f"{src}_{i}"][start:start+job["decisions"]] for i in PARTS[job["part"]]}
        swaps = {}
        for t, source_offset in enumerate(order):
            swaps[job["target_tick"] + 5*t] = {
                i: torch.from_numpy(v[source_offset].copy()) for i,v in values.items()}
        ref = pack[k+"_path"]
    row = simulate(plan["cases"][k], name, swaps=swaps)
    path = trajectory(row)
    end = job["target_tick"]
    np.testing.assert_array_equal(path[path[:,0]<end], ref[ref[:,0]<end])
    if name.endswith("_self"):
        np.testing.assert_array_equal(path, ref)
    first = np.searchsorted(path[:,0], end)
    assert path[first,0] == end and path[-1,0] >= max(swaps)
    row["command_before_exchange"] = ref[first,4:6].tolist()
    row["command_after_exchange"] = path[first,4:6].tolist()
    save_json(local, row)
    return name, row


def duration_jobs(plan):
    jobs = {}
    for k in plan["matches"]:
        for source, name in (("joint_0","success"), ("timeout_control","timeout")):
            job = plan["jobs"][k+"_"+source]
            jobs[k+"_ten_"+name] = dict(job, decisions=10)
    return jobs


def order_jobs(plan):
    return {k+"_ten_"+order: dict(plan["jobs"][k+"_joint_0"], decisions=10, order=order)
            for k in plan["matches"] for order in ("constant","backward")}


def component_jobs(plan):
    return {k+"_ten_"+part: dict(plan["jobs"][k+"_"+part], decisions=10)
            for k in plan["matches"] for part in ("population","intent")}


def batch(stage, workers, case):
    plan = read_plan()
    stages = {"run": ("branches",plan["jobs"]), "duration": ("duration",duration_jobs(plan)),
              "order": ("order",order_jobs(plan)), "parts": ("components",component_jobs(plan))}
    filename, jobs = stages[stage]
    if case:
        options = {k: j for _, group in stages.values() for k,j in group.items()}
        return run_one((case, options[case]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = dict(pool.map(run_one, jobs.items()))
    save_json(RUN / (filename + ".json"), rows)


def extend_one(item):
    k, case = item
    row = simulate(case, k+"_180s", deadline=180.)
    path = trajectory(row)
    with np.load(STATES) as pack:
        old = pack[k+"_path"]
        np.testing.assert_array_equal(path[:len(old)],old)
    return k, row


def extend(workers):
    cases = read_plan()["cases"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = dict(pool.map(extend_one, ((k,c) for k,c in cases.items() if not c["native"]["safe"])))
    save_json(RUN / "extended.json", rows)


def second_source(workers):
    plan = read_plan()
    extended = read(RUN / "extended.json")
    jobs = {}
    with np.load(STATES) as pack:
        for src, r in extended.items():
            if not r["safe"]:
                continue
            spec = plan["cases"][src]["spec"]
            ticks, poses = decision_rows(pack,src)
            mask = (poses[:,1] >= spec["objects"][0]["center"][0]) & (opening_margin(poses[:,1:4],spec,-1) > 0)
            first = int(ticks[np.flatnonzero(mask)[0]])
            for k in plan["matches"]:
                if not extended[k]["safe"]:
                    base = plan["jobs"][k+"_joint_0"]
                    jobs[k+"_from_"+src] = dict(base, donor=src, donor_tick=first, decisions=10)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = dict(pool.map(run_one, jobs.items()))
    save_json(RUN / "second_source.json", dict(jobs=jobs, branches=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture","prepare","run","duration","order","parts","extend","second"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.stage == "capture":
        capture(args.workers)
    elif args.stage == "prepare":
        prepare()
    elif args.stage == "extend":
        extend(args.workers)
    elif args.stage == "second":
        second_source(args.workers)
    else:
        batch(args.stage, args.workers, args.case)
