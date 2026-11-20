"""Frozen v37, selectively exchanging the observed rear limit on four real, fixed maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from channel_competition.wall_handoff import (
    BioNavigator, DT, EVIDENCE, ROOT, WEIGHT, archive, bio_simulation, both_walls, metrics, read, save_json)

RUN = ROOT / "results/rear_boundary_01"
REPORT = EVIDENCE / "rear_boundary_01.json"
PREFIXES = EVIDENCE / "rear_boundary_01_prefixes.npz"
LAYOUTS = {"A": "2.5_1.8", "B": "near_rear_farther", "C": "shorten_runup", "D": "short_runup_rear_closer"}
PARTNER = {"A": "B", "B": "A", "C": "D", "D": "C"}


def prepare():
    from channel_competition.wall_handoff_signals import trace_from

    prior = archive("wall_handoff")
    contexts = {}
    arrays = {}
    for seed in (140101, 140102, 140103):
        for side in (1, -1):
            for label, layout in LAYOUTS.items():
                key = f"{seed}_{side}_{label}"
                old = f"{seed}_{side}_{layout}_measured"
                condition = prior["conditions"][old]
                spec = prior["courses"][condition["course"]]
                row = prior["episodes"][old]
                with np.load(row["source"]) as a:
                    tick = np.rint(a["time"] / DT).astype(int)
                    gate = tick[np.flatnonzero(a["pose"][:, 0] >= condition["first"] - .4)[0]] + 1
                    decisions = (tick - tick[0]) % 5 == 0
                    reverse = int(tick[(tick >= gate) & decisions & (a["command"][:, 0] < -.04)][0])
                    arrays[key + "_physics"] = np.column_stack((tick, a["pose"], a["command"]))
                    use = decisions & (tick <= reverse + 100)
                    arrays[key + "_x"] = a["observed_pose"][use, 0].astype(np.float32)
                    arrays[key + "_ticks"] = tick[use]
                    arrays[key + "_command"] = a["command"][use]
                trace = trace_from(row["source"])[:sum(use)]
                np.testing.assert_array_equal(np.rint(np.array([s["time_s"] for s in trace])/DT), tick[use])
                arrays[key + "_ego"] = np.array([s["observation"] for s in trace], dtype=np.float32)
                arrays[key + "_boxes"] = np.array([s["objects"] for s in trace], dtype=np.float32)
                contexts[key] = dict(seed=seed, side=side, layout=label, spec=spec, reverse=reverse,
                                     native=row, original=old)
    for k,c in contexts.items():
        partner = k[:-1] + PARTNER[c["layout"]]
        c["partner"] = partner
        c["observed_rear_limit"] = contexts[partner]["spec"]["limits"][0]
    RUN.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PREFIXES, **arrays)
    save_json(RUN/"contexts.json", contexts)


def contexts():
    local = RUN/"contexts.json"
    return read(local) if local.exists() else read(REPORT)["contexts"]


def exchange(model, step, mode, alternate, ego, boxes, state, dt, intervention, generator):
    """Replace exactly the rear-distance feature in the selected consumer(s)."""
    changed = ego.clone()
    changed[:, 11] = alternate
    if mode == "all":
        return step(changed, boxes, state, dt, intervention, generator=generator)
    field = model.body_field
    if mode in ("visibility", "continuous"):
        def partial_field(e, b):
            original = field(e,b)
            swapped = field(changed,b)
            at_limit = original[:,4:5] != swapped[:,4:5]
            return torch.where(at_limit if mode == "visibility" else ~at_limit, swapped, original)
        with patch.object(model, "body_field", partial_field):
            return step(ego, boxes, state, dt, intervention, generator=generator)
    if mode == "body":
        outside, inside = ego, changed
    elif mode == "other":
        outside, inside = changed, ego
    else:
        raise ValueError(mode)
    with patch.object(model, "body_field", lambda e, b: field(inside, b)):
        return step(outside, boxes, state, dt, intervention, generator=generator)


class BoundaryNavigator(BioNavigator):
    def __init__(self, *args, case, **kwargs):
        super().__init__(*args, **kwargs)
        self.case = case
        step = self.model.step

        def altered(ego, boxes, state, dt, intervention=None, generator=None):
            if not self.case["begin"] <= self.tick < self.case["end"]:
                return step(ego, boxes, state, dt, intervention, generator=generator)
            self.exchanges += 1
            return exchange(self.model, step, case["mode"], self.alternate, ego, boxes, state, dt,
                            intervention, generator)
        self.model.step = altered
        self.exchanges = 0

    def command(self, pose, twist, variance, tracks, step):
        self.tick = step
        self.alternate = (np.float32(pose[0]) - np.float32(self.case["observed_rear_limit"])) / np.float32(10.)
        # Match the native float32 map encoding, including its rounding before subtraction.
        self.alternate = float(self.alternate)
        action = super().command(pose, twist, variance, tracks, step)
        if self.last_step == step:
            trace = self.trace[-1]
            self.trace[-1] = {k:trace[k] for k in ("time_s","command","goal_alignment","local_goal_resultant","intent")}
            self.trace[-1]["exchanges"] = self.exchanges
        return action


def cases(stage):
    jobs = {}
    if stage == "spacing":
        old = contexts()
        for seed in (141201,141202):
            for side in (1,-1):
                for label in ("A","B"):
                    for gap in (1.8,3.0):
                        spec = deepcopy(old[f"140101_{side}_{label}"]["spec"])
                        for wall in spec["objects"][1:]:
                            wall["center"][0] += gap-1.8
                        name = f"{seed}_{side}_{label}_gap_{gap}"
                        jobs[name] = dict(spec=spec,seed=seed,side=side,layout=label,gap=gap,window="native",
                                          mode="native",begin=0,end=0,observed_rear_limit=spec["limits"][0])
        return jobs
    for name,c in contexts().items():
        rev = c["reverse"]
        if stage == "paths":
            windows = [("whole", 2, 5500, mode) for mode in ("body", "other")]
            if c["seed"] == 140101:
                windows.append(("whole", 2, 5500, "all"))
        elif stage == "timing":
            windows = [(tag, rev+offset, rev+offset+50, "body")
                       for tag,offset in (("before",-50),("reverse",0),("after",50))]
        elif stage == "duration":
            if c["layout"] not in ("C","D"):
                continue
            windows = [("approach",2,rev,"body"),("from_reverse",rev,5500,"body")]
        else:
            raise ValueError(stage)
        for tag,start,stop,mode in windows:
            jobs[f"{name}_{tag}_{mode}"] = dict(c, context=name, begin=start, end=stop, mode=mode, window=tag)
    return jobs


def episode(job):
    name, c = job
    out = RUN/"episodes"/name
    out.mkdir(parents=True, exist_ok=True)
    if (out/"result.json").exists():
        return read(out/"result.json")
    torch.set_num_threads(1)
    plan = bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHT), sampling_mode="deployment", intent_seed=c["seed"]+100,
                deadline_s=110., align_start_after_warmup=True, stop_on_contact=True, associate_detections=True,
                remember_box_axes=True, align_first_detection_to_localization=True)
    nav = partial(BoundaryNavigator, case=c)
    with patch.object(bio_simulation, "BioNavigator", nav):
        raw = bio_simulation.navigate((out,c["spec"],c["seed"],plan,None,False))
    r = metrics(raw)
    r["two_walls_safe"] = both_walls(raw)
    if c["mode"] == "native":
        save_json(out/"result.json",r)
        return r
    with np.load(r["source"]) as a, np.load(PREFIXES) as pack:
        tick = np.rint(a["time"]/DT).astype(int)
        physical = np.column_stack((tick,a["pose"],a["command"]))
        native = pack[c["context"]+"_physics"]
        before = tick < c["begin"]
        np.testing.assert_array_equal(physical[before], native[native[:,0]<c["begin"]])
        r["matched_prefix_ticks"] = int(before.sum())
        if c["window"] == "whole" and c["mode"] == "all":
            ref = pack[c["partner"]+"_physics"]
            np.testing.assert_array_equal(physical, ref)
            r["exact_partner_ticks"] = len(ref)
        # All phases are evaluated at the native scheduled pivot for this recipient.
        anchor = int(np.searchsorted(tick,c["reverse"]))
        yaw = np.unwrap(a["pose"][:,2])
        r["turn_to_opening_1s_rad"] = float(-c["side"]*(yaw[anchor+49]-yaw[anchor-1])) if anchor+49<len(tick) else None
        r["reverse_first_4s"] = float(np.sum(a["command"][anchor:anchor+200,0] < -.04)*DT)
        r["progress_first_4s_m"] = float(a["pose"][min(anchor+199,len(tick)-1),0]-a["pose"][anchor-1,0])
        end = r["two_walls_safe"] or r["time_s"]
        window = (tick >= c["reverse"]) & (tick < round(min(end,c["reverse"]*DT+12.)/DT))
        r["reverse_next_12s"] = float(np.sum(a["command"][window,0] < -.04)*DT)
    save_json(out/"result.json",r)
    return r


def batch(stage, workers, only=None):
    jobs = cases(stage)
    if only:
        episode((only,jobs[only]))
        return
    RUN.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = dict(zip(jobs,pool.map(episode,jobs.items()),strict=True))
    save_json(RUN/(stage+".json"),records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","paths","timing","duration","spacing"))
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        batch(args.stage,args.workers,args.case)
