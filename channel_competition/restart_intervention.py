"""Freeze the v27 motor change in one time window for a paired simulation diagnosis."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

from common.experiment import save_json
from common.go2.localization import DT
from channel_competition import bio_simulation
from channel_competition.bio_navigation import BioNavigator
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.restart_learning import ROOT, compact, courses


def intervene(job):
    _,case,plan,window=job
    restart=next(o["motion"]["times"][1] for o in case["spec"]["objects"] if o["name"]=="restart_3")

    class WindowedNavigator(BioNavigator):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.trained_gain=float(self.model.motion_brake_change.detach())

        @torch.no_grad()
        def command(self,pose,twist,variance,tracks,step):
            enabled=(step*DT>=restart)==(window=="after_restart_only")
            self.model.motion_brake_change.fill_(self.trained_gain if enabled else 0.)
            return super().command(pose,twist,variance,tracks,step)

    # Only this diagnostic worker sees the known schedule. Sensor and neural state continue to evolve.
    with patch.object(bio_simulation,"BioNavigator",WindowedNavigator):
        row=run_job(job)
    row["intent_seed"]=plan["intent_seed"]
    return dict(intervention=window,**compact(row))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"attribution")
    args=parser.parse_args()
    _,mixed=courses()
    case=next(r for r in mixed if r["spec"]["name"]=="restart_5s3d_left")
    args.output.mkdir(parents=True,exist_ok=False)
    plan=bio_simulation.protocol("object_axis")
    checkpoint=Path("channel_competition/models/restart_response_01/v27.pt")
    plan.update(bio_checkpoint=str(checkpoint.resolve()),align_start_after_warmup=True,
                sampling_mode="deployment",deadline_s=110.,stop_on_contact=True,intent_seed=None)
    jobs=[]
    for window in ("after_restart_only","before_restart_only"):
        target=args.output/window
        target.mkdir()
        jobs.append((target,case,plan,window))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(intervene,jobs))
    restart=next(o["motion"]["times"][1] for o in case["spec"]["objects"] if o["name"]=="restart_3")
    save_json(args.output/"outcomes.json",dict(onset_s=restart,episodes=rows,
        protocol="Clamp the learned brake synapse to zero in one window. Recurrent sensory histories continue updating."))


if __name__=="__main__":
    main()
