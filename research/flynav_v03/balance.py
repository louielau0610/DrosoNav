"""One fixed, validation-grounded readout repair; independent fresh test set."""
import argparse
import copy
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from research.flynav_v03.features import ROOT
from research.flynav_v03.experiment import initialize,tensors,save_json
from research.flynav_v03.evaluate import load_network
from research.flynav_v03.formal import save_rows


def head_inputs(model,x):
    f=model.representation(x)
    count=torch.arange(1,f.shape[1]+1)[None,:,None]
    return torch.cat([f,f.cumsum(1)/count,x['image'],x['context']],-1)


def train(source,out):
    torch.set_num_threads(1);cfg=initialize(out)
    names=['BioTrainable','BioFrozen','BioScrambled','UnstructuredSmall','LEARNED_spatial','MOMENT']
    cfg.update(models=names+['Parent_'+n for n in names],evaluation_scene_seed=333029,
               training_source=str(source),repair='equal_mass_startup_and_other_frames')
    save_json(out/'config.json',cfg)
    shutil.copy2(Path(__file__).with_name('balance_protocol.md'),out/'balance_protocol.md')
    bank=dict(np.load(source/'policy_features.npz'));x=tensors(bank)
    valid=bank['loss_valid'];startup=np.zeros_like(valid)
    for group in np.unique(bank['episode']):startup[np.flatnonzero(bank['episode']==group)[0],0]=True
    y=torch.tensor(bank['action'],dtype=torch.long);curves=[];metrics=[]
    tr=np.flatnonzero(bank['split']=='train');va=np.flatnonzero(bank['split']=='validation')
    for name in names:
        for seed in cfg['training_seeds']:
            torch.manual_seed(seed);model,saved=load_network(source,name,seed,'policy')
            for pattern in [f'{name}_{seed}_risk.pt',f'{name}_{seed}_legacy.json']:
                f=source/'models'/pattern
                if f.exists():
                    shutil.copy2(f,out/'models'/pattern)
                    shutil.copy2(f,out/'models'/('Parent_'+pattern))
            shutil.copy2(source/'models'/f'{name}_{seed}_policy.pt',out/'models'/f'Parent_{name}_{seed}_policy.pt')
            model.requires_grad_(False);model.policy_head.requires_grad_(True)
            with torch.no_grad():
                design=head_inputs(model,x)
                # Exact use of the parent's public policy input contract.
                torch.testing.assert_close(model.policy_head(design[:2]),model({k:v[:2] for k,v in x.items()})['action'])
            xt=design[tr][torch.tensor(valid[tr])];yt=y[tr][torch.tensor(valid[tr])]
            xv=design[va][torch.tensor(valid[va])];yv=y[va][torch.tensor(valid[va])]
            def weights(ids):
                first=torch.tensor(startup[ids][valid[ids]],dtype=torch.bool)
                w=torch.where(first,.5/first.sum(),.5/(~first).sum())
                return w,first
            wt,ft=weights(tr);wv,fv=weights(va)
            opt=torch.optim.AdamW(model.policy_head.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            best=float('inf');state=None
            for epoch in range(32):
                losses=[]
                for ids in torch.randperm(len(xt)).split(256):
                    loss=(F.cross_entropy(model.policy_head(xt[ids]),yt[ids],reduction='none')*wt[ids]*len(xt)).mean()
                    opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
                with torch.no_grad():
                    logits=model.policy_head(xv);vl=float((F.cross_entropy(logits,yv,reduction='none')*wv).sum())
                    startup_accuracy=float((logits.argmax(-1)[fv]==yv[fv]).float().mean())
                curves.append(dict(model=name,seed=seed,epoch=epoch+1,train_loss=float(np.mean(losses)),
                    balanced_validation_CE=vl,startup_accuracy=startup_accuracy))
                if vl<best:best=vl;state=copy.deepcopy(model.state_dict())
            model.load_state_dict(state)
            with torch.no_grad():
                pred=model.policy_head(xv).argmax(-1)
                metrics.append(dict(model=name,seed=seed,validation_accuracy=float((pred==yv).float().mean()),
                    startup_accuracy=float((pred[fv]==yv[fv]).float().mean()),
                    startup_stop_fraction=float((pred[fv]==7).float().mean()),head_trainable=4361,
                    training_frames=len(xt),startup_frames=int(ft.sum()),balanced_validation_CE=best))
            torch.save(dict(saved,model=name,state=state,config=cfg,stage='balanced_policy'),out/'models'/f'{name}_{seed}_policy.pt')
            save_rows(out/'balance_curves.csv',curves);save_rows(out/'validation.csv',metrics)
            print(f'balanced {name} seed={seed}: validation_startup={metrics[-1]["startup_accuracy"]:.3f}, overall={metrics[-1]["validation_accuracy"]:.3f}',flush=True)
    save_json(out/'inheritance.json',dict(source=str(source),risk_refitted=False,visual_parameters_updated=False,
        optimization='32 additional epochs of policy head only',fresh_test_seed=333029))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    train(ROOT/a.source,ROOT/a.out)
