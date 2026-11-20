"""Trace the first opposed native motor decisions in paired true near/far rear maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.native_memory import DT, EVIDENCE, PARTS, RUN, WEIGHT, archive, read, save_json, simulate, trajectory
from channel_competition.rear_boundary_study import PREFIXES

ENTRY = EVIDENCE / "native_memory_01_entry.npz"


@torch.inference_mode()
def replay():
    net = model_from_checkpoint(torch.load(WEIGHT, map_location="cpu", weights_only=True)).eval()
    torch.set_num_threads(1)
    details, jobs, states = {}, {}, {}
    contexts = archive("rear_boundary")["contexts"]
    with np.load(PREFIXES) as data:
        for b, cb in contexts.items():
            if cb["layout"] != "B":
                continue
            a = cb["partner"]
            keys = (a, b)
            packets = {k: {f: data[k+"_"+f] for f in ("ego","boxes","ticks","command","physics")} for k in keys}
            current = {k: net.initial(1) for k in keys}
            rng = {k: torch.Generator().manual_seed(cb["seed"]+100) for k in keys}
            first = [None]*4
            history = []
            for j, (ta,tb) in enumerate(zip(packets[a]["ticks"], packets[b]["ticks"])):
                assert ta == tb
                tick = int(ta)
                magnitude = [float((current[a][i]-current[b][i]).abs().max()) for i in PARTS["joint"]]
                for i, diff in enumerate(magnitude):
                    if diff and first[i] is None:
                        first[i] = tick
                history.append([tick,*magnitude])
                source = {k: torch.from_numpy(packets[k]["ego"][j:j+1]) for k in keys}
                boxes = {k: torch.from_numpy(packets[k]["boxes"][j:j+1]) for k in keys}
                before = {k: rng[k].get_state() for k in keys}
                expected = {k: packets[k]["command"][j] for k in keys}
                updated = {}
                for k in keys:
                    act, updated[k], _ = net.step(source[k], boxes[k], current[k], net.p.step_s, generator=rng[k])
                    np.testing.assert_allclose(act[0].numpy(), expected[k], atol=1e-5, rtol=0)
                va, vb = (expected[k][0] for k in keys)
                if min(va,vb) < -.04 and max(va,vb) > .04:
                    paths = [packets[k]["physics"] for k in keys]
                    pa,pb = [path[np.searchsorted(path[:,0],tick)-1,1:4] for path in paths]
                    diff = dict(tick=tick, first_unequal_prestate_ticks=first, state_max_abs=magnitude,
                                distance_m=float(np.linalg.norm(pa[:2]-pb[:2])),
                                heading_difference_deg=float(abs(np.degrees(np.arctan2(np.sin(pa[2]-pb[2]),np.cos(pa[2]-pb[2]))))))
                    for k, other in ((a,b),(b,a)):
                        choice = {}
                        alternative = list(current[k])
                        alternative[:4] = current[other][:4]
                        rear = source[k].clone()
                        rear[:,11] = source[other][:,11]
                        for mode,obs,state in (("native",source[k],current[k]),("joint",source[k],alternative),
                                               ("rear",rear,current[k]),("both",rear,alternative)):
                            gen = torch.Generator().set_state(before[k])
                            act,_,_ = net.step(obs, boxes[k], state, net.p.step_s, generator=gen)
                            choice[mode] = act[0].tolist()
                        diff[k] = choice
                        jobs[k] = dict(tick=tick, case=contexts[k], donor=other)
                        for i in PARTS["joint"]:
                            states[k+"_"+str(i)] = current[other][i].numpy()
                    details[b] = diff
                    states[b+"_history"] = np.asarray(history)
                    break
                current = updated
            else:
                raise ValueError(f"No opposing native forward commands for {b} within the reference window")
    np.savez_compressed(ENTRY, **states)
    save_json(RUN / "entry_plan.json", dict(details=details, jobs=jobs))


def branch(item):
    key, job = item
    tick = job["tick"]
    with np.load(ENTRY) as data:
        replacement = {i:torch.from_numpy(data[key+"_"+str(i)]) for i in PARTS["joint"]}
    row = simulate(job["case"], "entry_"+key, swaps={tick:replacement})
    path = trajectory(row)
    with np.load(PREFIXES) as data:
        ref = data[key+"_physics"]
        np.testing.assert_array_equal(path[path[:,0]<tick,:6], ref[ref[:,0]<tick])
    row["first_action"] = path[np.searchsorted(path[:,0],tick),4:6].tolist()
    return key, row


def run(workers):
    plan = read(RUN/"entry_plan.json")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        branches = dict(pool.map(branch, plan["jobs"].items()))
    for b, detail in plan["details"].items():
        for k in (b, plan["jobs"][b]["donor"]):
            np.testing.assert_allclose(branches[k]["first_action"], detail[k]["joint"], atol=1e-5, rtol=0)
    save_json(RUN/"entry.json", dict(**plan, branches=branches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    replay()
    run(args.workers)
