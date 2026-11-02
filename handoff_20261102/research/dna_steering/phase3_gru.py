"""One bounded GRU repair recipe; exact forward clipping and truncated gradients."""
import time
from pathlib import Path
import numpy as np
import torch
from .torch_models import DTYPE, build_model, wrap, TorchAdapter
from .run_phase2 import split_worlds, save_json, save_csv
from .evaluate import rollout_policy, objective_v2, metrics

RECIPE = dict(epochs=25, learning_rate=.001, clip_norm=1., truncate_steps=100,
              checkpoint_epochs=[0,5,10,15,20,25], gradient="exact hard clipping; detach plant, queue and GRU state each 100 steps")


def truncated_backward(model, w, c, chunk=100):
    """One 600-step rollout, six backwards; one optimizer update stays outside."""
    model.reset(w.B)
    theta = w.initial.clone()
    omega = torch.zeros(w.B,dtype=DTYPE)
    command = torch.zeros_like(omega)
    queue = torch.zeros(w.D+1,w.B,dtype=DTYPE)
    segment_loss = torch.zeros((),dtype=DTYPE)
    total = 0.
    for i in range(w.T):
        e = wrap(w.target[i]-theta)
        eo = wrap(e-w.heading_noise[i])
        obs = torch.stack([torch.sin(eo),torch.cos(eo),omega+w.omega_noise[i],command,torch.full_like(e,c.speed)],dim=1)
        raw = model.step(obs)
        previous = command
        limited = torch.clamp(raw,-c.u_max,c.u_max)
        command = previous+torch.clamp(limited-previous,-c.slew*c.dt,c.slew*c.dt)
        value = (e.abs().mean()+.01*command.square().mean()
                 +.1*(torch.relu(-torch.sign(w.amplitude)*e)*w.step_mask).mean())/w.T
        if i:
            value = value+.001*((command-previous)/c.dt).square().mean()/(w.T-1)
        segment_loss = segment_loss+value
        queue = torch.cat([command[None],queue[:-1]],dim=0)
        executed = queue[w.delay,w.arange]
        theta = wrap(theta+c.dt*omega)
        omega = omega+c.dt*((w.k*w.gain_scale[i]*executed-w.b*w.damping_scale[i]*omega)/w.J+w.disturbance[i])
        if (i+1)%chunk == 0 or i+1 == w.T:
            total += float(segment_loss.detach())
            segment_loss.backward()
            theta,omega,command,queue,model.h = [a.detach() for a in [theta,omega,command,queue,model.h]]
            segment_loss = torch.zeros((),dtype=DTYPE)
    return total


def repair_gru(out, train, dev, config, seeds):
    out.mkdir(parents=True,exist_ok=False)
    (out/"weights").mkdir()
    save_json(out/"recipe.json",RECIPE)
    batches=split_worlds(train,4,config)
    history, candidates = [], []
    for seed in seeds:
        model=build_model("gru",seed=seed,dt=config.dt)
        opt=torch.optim.Adam(model.parameters(),lr=RECIPE["learning_rate"])
        started=time.perf_counter()
        for epoch in range(RECIPE["epochs"]+1):
            if epoch:
                losses, norms = [], []
                for batch in batches:
                    opt.zero_grad()
                    losses.append(truncated_backward(model,batch,config,RECIPE["truncate_steps"]))
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),RECIPE["clip_norm"],error_if_nonfinite=True)
                    norms.append(float(norm)); opt.step()
                history.append(dict(seed=seed,epoch=epoch,loss=float(np.mean(losses)),
                    grad_norm=float(np.mean(norms)),updates=epoch*4,world_steps=epoch*48*600,wall_seconds=time.perf_counter()-started))
            if epoch in RECIPE["checkpoint_epochs"]:
                weight=f"gru_s{seed}_e{epoch:02d}.pt"
                torch.save(model.state_dict(),out/"weights"/weight)
                tr=rollout_policy(TorchAdapter(model,len(dev["ids"])),dev,config)
                rows=metrics(tr,dev,config,"gru")
                candidate=dict(name=weight[:-3],kind="gru",source="gru_repair",seed=seed,epoch=epoch,
                    weight=str((out/"weights"/weight).resolve()),failure_count=sum(r["failure"] for r in rows),
                    objective=objective_v2(tr,dev,config),nIAE_rad=float(np.mean([r["nIAE_rad"] for r in rows])))
                candidates.append(candidate)
                save_json(out/"candidates.json",candidates); save_csv(out/"history.csv",history)
                print(f"GRU repair seed={seed} epoch={epoch}: dev error={candidate['nIAE_rad']:.5f}, failures={candidate['failure_count']}/48",flush=True)
    return candidates
