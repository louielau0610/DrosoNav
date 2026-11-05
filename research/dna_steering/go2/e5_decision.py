"""Cost-sensitive action decisions from saved physical branches; no new dynamics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from .e4_history import load_dataset, METHODS, SEEDS, interval


def fit_decisions(train_rows, train_x, train_costs, dev_rows, dev_x, dev_costs,
                  out, methods=None, seeds=SEEDS, updates=600):
    """Expected physical regret plus soft cost labels; final weights, fixed small MLP."""
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    methods=list(methods or train_x)
    protocol=dict(methods=methods,seeds=list(seeds),updates=updates,hidden=12,lr=.003,
        objective="expected normalized physical regret + 0.10 soft-label cross entropy",
        label_temperature=.005,checkpoint="final only",batch=64)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    torch.set_num_threads(1)
    advantage=(train_costs[:,:,0]-train_costs[:,:,0].min(1,keepdims=True)).astype(np.float32)
    scale=max(float(advantage.std()),.001)
    costs=torch.tensor(advantage/scale)
    labels=torch.softmax(torch.tensor(-advantage/.005),-1)
    fit_rows,choices=[],[]
    for method in methods:
        mean=train_x[method].mean(0)
        std=np.maximum(train_x[method].std(0),.05)
        x=torch.tensor((train_x[method]-mean)/std,dtype=torch.float32)
        xd=torch.tensor((dev_x[method]-mean)/std,dtype=torch.float32)
        for seed in seeds:
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(x.shape[1],12),nn.Tanh(),nn.Linear(12,train_costs.shape[1]))
            nn.init.zeros_(net[2].weight);nn.init.zeros_(net[2].bias)
            optimizer=torch.optim.Adam(net.parameters(),lr=.003)
            rng=np.random.default_rng(seed)
            for _ in range(updates):
                ix=rng.integers(len(x),size=64)
                logits=net(x[ix]);prob=torch.softmax(logits,-1)
                loss=(prob*costs[ix]).sum(-1).mean()-.10*(labels[ix]*torch.log_softmax(logits,-1)).sum(-1).mean()
                optimizer.zero_grad();loss.backward();optimizer.step()
            with torch.no_grad(): selected=net(xd).numpy().argmax(1)
            result=dev_costs[np.arange(len(selected)),selected]
            for i,r in dev_rows.iterrows():
                choices.append(dict(method=method,seed=seed,**r.to_dict(),action=int(selected[i]),
                    loss=float(result[i,0]),heading_iae=float(result[i,1]),speed_iae=float(result[i,2]),
                    regret=float(result[i,0]-dev_costs[i,:,0].min()),
                    nominal_loss=float(dev_costs[i,0,0]),oracle_loss=float(dev_costs[i,:,0].min())))
            dest=out/"models"/method;dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/f"{seed}.npz",mean=mean,std=std,
                w1=net[0].weight.detach().numpy(),b1=net[0].bias.detach().numpy(),
                w2=net[2].weight.detach().numpy(),b2=net[2].bias.detach().numpy())
            fit_rows.append(dict(method=method,seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                inputs=x.shape[1],updates=updates,train_objective=float(loss.detach())))
        print(f"Decision objective completed {method}",flush=True)
    frame=pd.DataFrame(choices)
    frame.to_csv(out/"selections.csv",index=False)
    pd.DataFrame(fit_rows).to_csv(out/"training.csv",index=False)
    summary=frame.groupby("method")[["loss","heading_iae","speed_iae","regret","nominal_loss","oracle_loss"]].mean()
    summary["captured_fraction"]=(summary.nominal_loss-summary.loss)/(summary.nominal_loss-summary.oracle_loss)
    summary.to_csv(out/"summary.csv")
    print(summary.to_string(),flush=True)
    return frame


def reuse_e4(out):
    root=Path(__file__).resolve().parents[1]/"results"
    a,x,y=load_dataset(root/"go2_e4_history_train_20261104_01")
    b,xd,yd=load_dataset(root/"go2_e4_history_dev_20261104_01")
    frame=fit_decisions(a,x,y,b,xd,yd,out,methods=METHODS)
    old=pd.read_csv(root/"go2_e4_history_predictors_20261104_01/selections.csv")
    rows=[]
    for method in METHODS:
        r=old[old.method==method].sort_values(["seed","base_id","anchor","hidden"])
        c=frame[frame.method==method].sort_values(["seed","base_id","anchor","hidden"])
        bases=c[c.seed==SEEDS[0]].base_id.to_numpy()
        for metric in ("loss","heading_iae","speed_iae","regret"):
            delta=(r[metric].to_numpy()-c[metric].to_numpy()).reshape(5,-1)
            rows.append(dict(method=method,metric=metric,**interval(delta,bases)))
    pd.DataFrame(rows).to_csv(Path(out)/"objective_comparisons.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True)
    reuse_e4(p.parse_args().out)
