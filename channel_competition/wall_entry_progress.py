"""Fit an onset modifier on a recovered approach and three successful contrasts."""
from pathlib import Path
from shutil import copy2

import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.passage_response_learning import decisions
from channel_competition.retention_learning import save_student
from channel_competition.wall_entry import FlyProgressWallEntryNetwork
from channel_competition.wall_retention_report import paired, summary
from common.experiment import save_json


def run(folder,workers,cases,refs,evaluate,read):
    torch.set_num_threads(1)
    old = read(folder/"chosen.json")
    parent = model_from_checkpoint(torch.load(folder/"stable.pt",map_location="cpu",weights_only=True))
    net = FlyProgressWallEntryNetwork(parent.p)
    net.load_state_dict({**net.state_dict(),**parent.state_dict()})
    net.requires_grad_(False)
    params = [net.onset_speed,net.onset_log_gain]
    for param in params:
        param.requires_grad_(True)
    # On each prefix these are the first differing motor commands relative to v34.
    moments = {"four_walls":8.24,"fresh_four_walls":8.84,"prev_four_a":8.74,"prev_four_b":8.64}
    rows = {**read(folder/"screen_stable.json")["stable"],**read(folder/"guards.json").get("stable",{})}
    examples = []
    for name,at in moments.items():
        step = min(decisions(rows[name]),key=lambda s:abs(s["time_s"]-at))
        v,request = (.75*step["observation"][i] for i in (4,6))
        examples.append(dict(condition=name,time_s=at,body_mps=v,request_mps=request,recruit=name!="four_walls"))
    signal = torch.tensor([min(r["body_mps"],r["request_mps"]) for r in examples])
    target = torch.tensor([float(r["recruit"]) for r in examples])
    opt = torch.optim.Adam(params,lr=.05)
    for i in range(70):
        logits = net.onset_log_gain.exp()*(net.onset_speed-signal)
        error = F.binary_cross_entropy_with_logits(logits,target,reduction="none")
        loss = .5*(error[0]+error[1:].mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    info = dict(parent="stable",examples=examples,updates=70,threshold_mps=net.onset_speed.item(),
                gain=net.onset_log_gain.exp().item(),final_loss=loss.item())
    save_student(folder/"progress.pt",net,info)
    output = Path(old["checkpoint"]).parent
    copy2(folder/"progress.pt",output/"progress.pt")
    rows = evaluate(folder,"progress_screen",{"progress":folder/"progress.pt"},
                    {k:cases[k] for k in moments},workers)["progress"]
    rest = {}
    if all(r["safe"] for r in rows.values()):
        rest = evaluate(folder,"progress_guards",{"progress":folder/"progress.pt"},
                        {k:v for k,v in cases.items() if k not in rows},workers)["progress"]
    full = {**rows,**rest}
    best = old
    if len(full)==len(cases):
        lost = [k for k in cases if old["episodes"][k]["safe"] and not full[k]["safe"]]
        if not lost and sum(r["safe"] for r in full.values())>old["summary"]["passed"]:
            best = dict(choice="progress",checkpoint=(output/"progress.pt").as_posix(),episodes=full,
                        summary=summary(full),compared={k:paired(v,full) for k,v in refs.items()})
    save_json(folder/"progress_fit.json",dict(fit=info,screen=rows,guards=rest,chosen=best["choice"]))
    save_json(folder/"final_choice.json",best)
