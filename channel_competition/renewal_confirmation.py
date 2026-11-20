"""First opening-alignment windows in new seeds, both rear distances and both mirrors."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from channel_competition.handoff_release import opening_margin
from channel_competition.renewal_window import RUN, STEP, WIDTH, archive, collect, read, save_json, verify_branch

SEEDS = (144811,144812)


def cases():
    prior = archive("rear_boundary")["contexts"]
    return {f"{seed}_{side}_{layout}": dict(seed=seed,side=side,layout=layout,spec=prior[f"140101_{side}_{layout}"]["spec"])
            for seed in SEEDS for side in (1,-1) for layout in ("A","B")}


def first_opening(case,path,decisions):
    ticks = decisions[1:,0].astype(int)
    indices = np.searchsorted(path[:,0],ticks)-1
    poses = path[indices,1:4]
    spec = case["spec"]
    where = np.flatnonzero((poses[:,0]>=spec["objects"][0]["center"][0]) &
                           (opening_margin(poses,spec,case["side"])>0))
    return int(ticks[where[0]]) if len(where) else None


def run_case(item):
    key,case = item
    folder = RUN/"fresh"/key
    result = folder/"result.json"
    if result.is_file():
        return key,read(result)
    native = dict(seed=key,end=0,offsets=[],mode="native",suffix=None,proposal=None)
    r,path,decisions = collect(case,native,folder/"native")
    end = first_opening(case,path,decisions)
    rows = dict(native=r)
    jobs = {}
    if end is not None:
        for mode in ("hold","refresh"):
            job = dict(native,mode=mode,end=end,offsets=list(range(1-WIDTH,1)))
            trial,branch,draws = collect(case,job,folder/mode)
            verify_branch(job,branch,draws,path)
            rows[mode] = trial
            jobs[mode] = job
    record = dict(case=case, end=end, jobs=jobs, episodes=rows)
    save_json(result,record)
    return key,record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=dict(pool.map(run_case,cases().items()))
    save_json(RUN/"fresh.json",rows)
