"""Closed-loop tests of v37's native intention renewal during the approach to wall two."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch

from channel_competition.native_memory import (
    BioNavigator, DONOR, DT, EVIDENCE, PATHS as PREVIOUS_PATHS, ROOT, STATES, archive, read,
    run_navigator, save_json, trajectory)

RUN = ROOT / "results/renewal_window_01"
REPORT = EVIDENCE / "renewal_window_01.json"
PATHS = EVIDENCE / "renewal_window_01_paths.npz"
DRAWS = EVIDENCE / "renewal_window_01_decisions.npz"
DECISIONS = ("tick","previous_intent","target","refresh_probability","native_gate","native_candidate",
             "applied_gate","chosen_intent","forward","turn")
STEP = 5
WIDTH = 7
DEADLINE = 180.
STREAMS = (340001,340002,340003,340004)
MATCHED_GATE = "142101"


def prepare():
    previous = archive("native_memory")
    pivot = previous["plan"]["donor_tick"]
    second_job = next(iter(previous["second_source"]["jobs"].values()))
    second = second_job["donor"]
    anchors = {DONOR:pivot, second:second_job["donor_tick"]}
    for seed, m in previous["plan"]["matches"].items():
        if seed != second:
            anchors[seed] = m["target_tick"]

    jobs = {}
    def put(seed, label, mode, offsets, suffix=None, proposal=None):
        end = anchors[seed]
        jobs[f"{seed}_{label}"] = dict(seed=seed, mode=mode, offsets=offsets, end=end,
                                       suffix=suffix, proposal=proposal)
    window = list(range(1-WIDTH,1))
    for seed in anchors:
        for mode in ("native","hold","refresh"):
            put(seed, mode, mode, window)
        put(seed, "first", "refresh", [window[0]])
    for offset in window[1:]:
        put(DONOR, f"single_{abs(offset)}", "refresh", [offset])
    for seed in (DONOR,second):
        put(seed, "target", "target", window)
        for stream in STREAMS:
            for mode in ("hold","refresh"):
                put(seed, f"{mode}_suffix_{stream}", mode, window, suffix=stream)
        for stream in STREAMS:
            put(seed, f"proposal_{stream}", "refresh", window, proposal=stream)
    RUN.mkdir(parents=True,exist_ok=True)
    save_json(RUN/"plan.json", dict(cases=previous["plan"]["cases"], anchors=anchors,
                                    focal=DONOR, second=second, jobs=jobs))


def plan():
    path = RUN/"plan.json"
    return read(path) if path.is_file() else read(REPORT)["plan"]


def reference(seed):
    if seed == DONOR:
        with np.load(STATES) as pack:
            return pack[seed+"_path"]
    with np.load(PREVIOUS_PATHS) as pack:
        return pack["extended_"+seed]


class RenewalProbe(BioNavigator):
    def __init__(self,*args,job,records,states,**kwargs):
        super().__init__(*args,**kwargs)
        self.job = job
        self.records = records
        self.rng_states = states
        self.end = job["end"]
        self.begin = self.end-(WIDTH-1)*STEP
        self.intervene = {self.end + STEP*i for i in job["offsets"]}
        self.original_draw = self.model.draw_intent_renewal
        self.model.draw_intent_renewal = self.draw
        self.alternative = None
        if job["proposal"] is not None:
            self.alternative = torch.Generator().manual_seed(job["proposal"])

    def draw(self,update,target,scale,generator):
        gate,candidate = self.original_draw(update,target,scale,generator)
        native_gate,native_candidate = gate.item(),candidate.item()
        if self.tick in self.intervene and self.job["mode"] != "native":
            gate = torch.full_like(gate,float(self.job["mode"] != "hold"))
            if self.job["mode"] == "target":
                candidate = target
            elif self.job["mode"] == "reflected":
                candidate = -candidate
            elif self.alternative is not None:
                candidate = target + scale*torch.randn(target.shape,generator=self.alternative,device=target.device)
        self.last_draw = [target.item(),update.item(),native_gate,native_candidate,gate.item()]
        return gate,candidate

    def command(self,pose,twist,variance,tracks,step):
        self.tick = step
        decision = self.last_step is None or step-self.last_step >= self.update_steps
        if decision:
            previous = self.state[3].item()
            if step in (self.begin,self.end+STEP):
                self.rng_states[str(step)] = self.intent_generator.get_state().numpy().copy()
            if step == self.end+STEP and self.job["suffix"] is not None:
                self.intent_generator.manual_seed(self.job["suffix"])
        action = super().command(pose,twist,variance,tracks,step)
        if decision:
            selected = self.trace[-1]["intent"][0]
            self.records.append([step,previous,*self.last_draw,selected,*action.tolist()])
            self.trace[-1] = dict(time_s=step*DT,command=action.tolist())
        return action


def verify_branch(job,path,decisions,native):
    first = job["end"]+min(job["offsets"])*STEP
    np.testing.assert_array_equal(path[path[:,0]<first],native[native[:,0]<first])
    active = np.isin(decisions[:,0],[job["end"]+i*STEP for i in job["offsets"]])
    assert active.sum() == len(job["offsets"])
    if job["mode"] in ("hold","refresh","target","reflected"):
        np.testing.assert_array_equal(decisions[active,6],float(job["mode"]!="hold"))
    np.testing.assert_array_equal(decisions[~active,4],decisions[~active,6])
    if job["mode"]=="target":
        np.testing.assert_array_equal(decisions[active,7],decisions[active,2])
    elif job["mode"]=="reflected":
        np.testing.assert_array_equal(decisions[active,7],-decisions[active,5])
    elif job["mode"]=="refresh" and job["proposal"] is None:
        np.testing.assert_array_equal(decisions[active,7],decisions[active,5])
    if job["mode"]=="native":
        np.testing.assert_array_equal(path,native)


def collect(case,job,folder):
    records,states = [],{}
    nav = partial(RenewalProbe, job=job,records=records,states=states)
    row = run_navigator(case,folder,nav,DEADLINE)
    path = trajectory(row)
    data = np.asarray(records)
    np.savez_compressed(folder/"renewal.npz", decisions=data, **states)
    return row,path,data


def episode(item):
    name,job = item
    folder = RUN/"episodes"/name
    result = folder/"result.json"
    if result.is_file():
        return name,read(result)
    case = plan()["cases"][job["seed"]]
    row,path,data = collect(case,job,folder)
    verify_branch(job,path,data,reference(job["seed"]))
    save_json(result,row)
    return name,row


def pulse_jobs(design):
    jobs = {}
    for off in range(1-WIDTH,1):
        focal = design["focal"]
        base = design["jobs"][focal+"_first"]
        jobs[f"{focal}_mirror_{abs(off)}"] = dict(base,mode="reflected",offsets=[off])
    second = design["second"]
    base = design["jobs"][second+"_native"]
    local = RUN/"episodes"/(second+"_native")/"renewal.npz"
    with np.load(local if local.is_file() else DRAWS) as pack:
        data = pack["decisions" if local.is_file() else second+"_native"]
    active = (data[:,0]>=base["end"]-(WIDTH-1)*STEP)&(data[:,0]<=base["end"])&(data[:,4]==1)
    for tick in data[active,0]:
        off = int(tick-base["end"])//STEP
        for mode in ("hold","reflected","target"):
            jobs[f"{second}_event_{abs(off)}_{mode}"] = dict(base,mode=mode,offsets=[off])
    return jobs


def matched_jobs(design):
    jobs = {}
    for stream in STREAMS:
        for mode in ("hold","refresh"):
            base = design["jobs"][MATCHED_GATE+"_"+mode]
            jobs[f"{MATCHED_GATE}_{mode}_suffix_{stream}"] = dict(base,suffix=stream)
    return jobs


def run(workers,only,stage):
    design = plan()
    if stage=="pulses":
        jobs = pulse_jobs(design)
    elif stage=="matched":
        jobs = matched_jobs(design)
    else:
        jobs = design["jobs"]
    if only:
        return episode((only,jobs[only]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = dict(pool.map(episode,jobs.items(),chunksize=1))
    save_json(RUN/({"pulses":"pulses","matched":"matched","run":"episodes"}[stage]+".json"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run","pulses","matched"))
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.stage=="prepare":
        prepare()
    else:
        run(args.workers,args.case,args.stage)
