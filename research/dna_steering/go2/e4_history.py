"""Small same-data action-ranking predictors; physical branch selection, not full policy training."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

METHODS = ("current", "previous_action", "window", "tracker")
SEEDS = (3401, 3402, 3403, 3404, 3405)


def load_dataset(path):
    """One row per natural anchor; all candidate outcomes stay in that row's base world."""
    path = Path(path)
    worlds = json.loads((path/"worlds.json").read_text(encoding="utf-8"))
    rows, features, costs = [], {m:[] for m in METHODS}, []
    for world in worlds:
        with np.load(path/"branches"/f"world_{world['base_id']:03d}.npz") as z:
            for anchor in range(2):
                for hidden in range(2):
                    key = f"a{anchor}_z{hidden}"
                    obs, previous = z[key+"_observation"], z[key+"_previous"].ravel()
                    history = z[key+"_history"].reshape(4, 8, 35).mean(1).ravel()
                    features["current"].append(obs)
                    features["previous_action"].append(np.r_[obs, previous])
                    features["window"].append(np.r_[obs, previous, history])
                    features["tracker"].append(np.r_[obs, previous, z[key+"_eta"]])
                    costs.append(z[key+"_costs"])
                    rows.append(dict(base_id=world["base_id"], anchor=anchor, hidden=hidden,
                        family=world["family"], mode=world["mode"], profile=world["profile"],
                        leg=world["leg"], sign=world["sign"], time=float(z[key+"_time"])))
    return pd.DataFrame(rows), {m:np.asarray(x, dtype=np.float32) for m,x in features.items()}, np.asarray(costs)


def interval(delta, bases):
    """Resample model seeds and base worlds; paired conditions/anchors remain nested."""
    groups = np.unique(bases)
    clustered = np.stack([delta[:, bases == b].mean(1) for b in groups], axis=1)
    rng = np.random.default_rng(1144901)
    si = rng.integers(len(delta), size=(10000, len(delta)))
    wi = rng.integers(len(groups), size=(10000, len(groups)))
    sample = clustered[si[:,:,None], wi[:,None,:]].mean((1,2))
    lo, hi = np.quantile(sample, [.025, .975])
    return dict(benefit=float(clustered.mean()), low=float(lo), high=float(hi),
                seed_wins=int((clustered.mean(1)>0).sum()))


def train_predictors(train_path, dev_path, out, updates=600):
    """Fixed 12-unit MLP width/update budget; five initializations, no tuning on development."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(train=str(train_path), development=str(dev_path), model_seeds=SEEDS,
        methods=METHODS, updates=updates, hidden_units=12, learning_rate=.003,
        target="17 action loss differences relative to nominal candidate", batch=64,
        history="previous 32 observations/actions compressed into four 8-step means",
        selection="No hyperparameter or checkpoint selection; final update only",
        note="Tracker has full causal episode history; this is an input diagnostic, not equal-information structural comparison.")
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    train_rows, train_x, train_y = load_dataset(train_path)
    dev_rows, dev_x, dev_y = load_dataset(dev_path)
    torch.set_num_threads(1)
    target = (train_y[:,:,0]-train_y[:,0:1,0]).astype(np.float32)
    scale = float(max(target.std(), 1e-4))
    yt = torch.tensor(target/scale)
    selections, fit_rows = [], []
    outcomes = {m:[] for m in METHODS}
    for method in METHODS:
        mean = train_x[method].mean(0)
        std = np.maximum(train_x[method].std(0), .05)
        xt = torch.tensor((train_x[method]-mean)/std)
        xd = torch.tensor((dev_x[method]-mean)/std)
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(xt.shape[1],12),nn.Tanh(),nn.Linear(12,17))
            nn.init.zeros_(model[2].weight)
            nn.init.zeros_(model[2].bias)
            optimizer = torch.optim.Adam(model.parameters(), lr=.003)
            rng = np.random.default_rng(seed)
            model.train()
            for _ in range(updates):
                ids = rng.integers(len(xt), size=64)
                prediction = model(xt[ids])
                loss = (prediction-yt[ids]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                prediction = model(xd).numpy()*scale
            actions = prediction.argmin(1)
            selected = dev_y[np.arange(len(actions)),actions]
            outcomes[method].append(selected)
            for i,r in dev_rows.iterrows():
                selections.append(dict(method=method, seed=seed, **r.to_dict(), action=int(actions[i]),
                    loss=float(selected[i,0]), heading_iae=float(selected[i,1]), speed_iae=float(selected[i,2]),
                    regret=float(selected[i,0]-dev_y[i,:,0].min()),
                    nominal_loss=float(dev_y[i,0,0]), oracle_loss=float(dev_y[i,:,0].min())))
            dest = out/"models"/method
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest/f"{seed}.npz", mean=mean, std=std, scale=scale,
                w1=model[0].weight.detach().numpy(), b1=model[0].bias.detach().numpy(),
                w2=model[2].weight.detach().numpy(), b2=model[2].bias.detach().numpy())
            fit_rows.append(dict(method=method, seed=seed, inputs=xt.shape[1],
                learned_parameters=sum(p.numel() for p in model.parameters()),
                updates=updates, final_train_loss=float(loss.detach()),
                dev_loss=float(selected[:,0].mean()),
                dev_regret=float((selected[:,0]-dev_y[:,:,0].min(1)).mean())))
        print(method, "complete", flush=True)
    pd.DataFrame(selections).to_csv(out/"selections.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(out/"training.csv", index=False)
    comparisons = []
    for reference, candidate in (("current","previous_action"),("previous_action","window"),
                                  ("current","window"),("previous_action","tracker"),("window","tracker")):
        delta = np.asarray(outcomes[reference])-np.asarray(outcomes[candidate])
        for metric, index in (("loss",0),("heading_iae",1),("speed_iae",2)):
            comparisons.append(dict(reference=reference,candidate=candidate,metric=metric,
                **interval(delta[:,:,index],dev_rows.base_id.to_numpy())))
    pd.DataFrame(comparisons).to_csv(out/"paired_intervals.csv",index=False)
    frame = pd.DataFrame(selections)
    frame.groupby("method")[["loss","heading_iae","speed_iae","regret","nominal_loss","oracle_loss"]].mean().to_csv(out/"summary.csv")
    frame.groupby(["method","family","mode","hidden"])[["loss","heading_iae","speed_iae","regret"]].mean().to_csv(out/"by_condition.csv")
    # Diagnose natural state separation within each world/anchor, using training scales only.
    normalized = (dev_x["current"]-train_x["current"].mean(0))/np.maximum(train_x["current"].std(0),.05)
    distances=[]
    for (base,anchor),group in dev_rows.groupby(["base_id","anchor"]):
        ids=group.index.to_numpy()
        distances.append(dict(base_id=base,anchor=anchor,
            standardized_observation_rms_distance=float(np.sqrt(np.mean((normalized[ids[0]]-normalized[ids[1]])**2)))))
    pd.DataFrame(distances).to_csv(out/"natural_state_distances.csv",index=False)
    (out/"complete.json").write_text(json.dumps(dict(train_anchors=len(train_rows),dev_anchors=len(dev_rows),
        models=len(fit_rows),formal_confirmation_opened=False,full_closed_loop_adaptation=False),indent=2),encoding="utf-8")
    print(frame.groupby("method")[["loss","heading_iae","speed_iae","regret"]].mean().to_string(),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",required=True)
    parser.add_argument("--dev",required=True)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    train_predictors(args.train,args.dev,args.out)
