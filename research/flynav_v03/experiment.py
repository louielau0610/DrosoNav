"""Real extraction, PyTorch fitting, held-out predictions and saved checkpoints."""
import argparse
import copy
import json
import platform
import shutil
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from research.flynav_v03.features import ROOT, Frontend, stack_records
from research.flynav_v03.model import FlyNav
from research.flynav_v03.world import World, make_scene
from research.flynav_v01.v02_scenes import frames
from research.flynav_v01.v02_benchmark import model_inputs
from research.flynav_v01.v02_learning import predict_spatial
from research.flynav_v03.legacy import fit_spatial
from research.flynav_v01.collision_test import metrics, choose_threshold, save_csv

MODULE = Path(__file__).resolve().parent


def save_json(path, obj):
    def convert(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,Path): return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj,default=convert,indent=2,ensure_ascii=False),encoding='utf-8')


def initialize(out, smoke=False):
    out.mkdir(parents=True,exist_ok=False)
    cfg = json.loads((MODULE/'config.json').read_text())
    if smoke:
        cfg.update(risk_groups=dict(train=20,validation=10,test=10),risk_epochs=2,
                   policy_epochs=2,training_seeds=[41],policy_train_episodes=4,
                   policy_validation_episodes=2,policy_test_episodes=2,policy_steps=40)
    save_json(out/'config.json',cfg)
    shutil.copytree(MODULE,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'research/flynav_v01',out/'inherited_code',ignore=shutil.ignore_patterns('__pycache__'))
    (out/'models').mkdir()
    save_json(out/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,
        platform=platform.platform(),processor=platform.processor(),device='cpu',threads=1,
        sources=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,modified=p.stat().st_mtime)
                 for p in (ROOT/'results/spatial_visuomotor_20261028_02/b_01/frozen_A').glob('prepared_*.npz')]))
    return cfg


def extract_risk(out, cfg):
    source = ROOT/cfg['risk_data']
    historical = json.loads((source/'scenes.json').read_text())
    old_cfg = json.loads((source/'v02_config.json').read_text())
    selected = []
    for split, count in cfg['risk_groups'].items():
        group_ids = sorted({s['group'] for s in historical if s['split']==split})[:count]
        selected.extend(i for i,s in enumerate(historical) if s['group'] in group_ids)
    scenes = [historical[i] for i in selected]
    save_json(out/'risk_scenes.json',scenes)
    # Original model inputs are reused unchanged, natural single-video view only.
    old = np.load(source/'features_for_evaluation.npz')
    values = {k:old[k][selected] for k in ['L2','LC4','FRACTION','LEARNED']}
    complete = {k:old[k+'__complete'][selected] for k in values}
    q, markers, available = model_inputs(values,complete,'LEARNED-spatial')
    front = Frontend()
    all_records, directions = [], []
    started = perf_counter()
    for j,scene in enumerate(scenes):
        front.reset(); sequence = []
        for image in frames(scene,old_cfg,front.video['image_shape']):
            rec = front.step(image,1/old_cfg['fps'])
            if rec is not None: sequence.append(rec)
        all_records.append(stack_records(sequence))
        p = np.array(scene['objects'][0]['position'])
        direction = np.array([p[2],-p[0]])
        directions.append(direction/np.linalg.norm(direction))
        if (j+1)%40==0:
            print(f'risk images {j+1}/{len(scenes)} elapsed={perf_counter()-started:.1f}s',flush=True)
    bank = stack_records(all_records)
    # Agreement is checked once because this is an adapter, not a new old benchmark.
    np.testing.assert_allclose(bank['q'],q,rtol=2e-5,atol=1e-5,equal_nan=True)
    bank.update(markers=markers.astype('float32'),label=np.array([s['label'] for s in scenes],np.float32),
                direction=np.array(directions,np.float32),split=np.array([s['split'] for s in scenes]),
                group=np.array([s['group'] for s in scenes]),available=available)
    np.savez_compressed(out/'risk_features.npz',**bank)
    save_json(out/'risk_extraction.json',dict(seconds=perf_counter()-started,videos=len(scenes),
              groups=sum(cfg['risk_groups'].values()),source=str(source),view='natural'))


FEATURE_KEYS = ['cells','scrambled_cells','exc','inh','exc_scrambled','inh_scrambled','local_valid','q','valid','image','l2']


def tensors(bank, select=None):
    return {k:torch.tensor(v if select is None else v[select],dtype=torch.float32)
            for k,v in bank.items() if k in FEATURE_KEYS+['context','z']}


def fit_risk(out,cfg,models=None):
    bank = dict(np.load(out/'risk_features.npz'))
    train, val, test = [np.flatnonzero(bank['split']==s) for s in ('train','validation','test')]
    x = tensors({k:v for k,v in bank.items() if k!='z' or cfg['lc4_mode']=='LC4_sparse_tune'})
    y, direction = torch.tensor(bank['label']),torch.tensor(bank['direction'])
    curves, rows, predictions, complexity = [], [], [], []
    for name in (models or cfg['models']):
        for seed in cfg['training_seeds']:
            started = perf_counter(); torch.manual_seed(seed)
            net = FlyNav(name,lc4_mode=cfg['lc4_mode'],hidden=cfg['hidden'],sparse_bound=cfg['sparse_bound'])
            net.fit_scaler(x['q'][train])
            optimizer = torch.optim.AdamW([p for n,p in net.named_parameters()
                       if p.requires_grad and not n.startswith('policy_head')],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            best, state = float('inf'),None
            for epoch in range(cfg['risk_epochs']):
                net.train(); losses=[]
                order = torch.tensor(train)[torch.randperm(len(train))]
                for ids in order.split(cfg['batch_size']):
                    result=net({k:v[ids] for k,v in x.items()})
                    loss=F.binary_cross_entropy_with_logits(result['risk'][:,-1],y[ids])
                    positive=y[ids]>0
                    if positive.any():
                        loss=loss+.1*F.mse_loss(result['direction'][positive,-1],direction[ids][positive])
                    loss=loss+cfg['sparse_regularization']*net.lc4.regularizer()
                    optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
                net.eval()
                with torch.no_grad():
                    result=net({k:v[val] for k,v in x.items()})
                    vl=F.binary_cross_entropy_with_logits(result['risk'][:,-1],y[val]).item()
                curves.append(dict(stage='risk',model=name,seed=seed,epoch=epoch+1,
                                   train_loss=float(np.mean(losses)),validation_loss=vl))
                if vl<best:
                    best,state=vl,copy.deepcopy(net.state_dict())
            net.load_state_dict(state);net.eval()
            with torch.no_grad():
                result=net(x)
                score=result['risk'].sigmoid().numpy()
            available = np.maximum.accumulate(bank['valid'].sum(-1)>0,axis=1)
            score=np.where(available,score,bank['label'][train].mean())
            threshold=choose_threshold(bank['label'][val],score[val,-1],available[val,-1],.1)
            # Exact old learned model is preserved as an additional risk endpoint.
            if name=='LEARNED_spatial':
                legacy=fit_spatial(bank['q'][train],bank['markers'][train,-1],bank['label'][train],seed,
                                   dict(learned_filters=2,logistic_l2=.01))
                score=predict_spatial(legacy,bank['q'],bank['markers'])
                available=np.maximum.accumulate(bank['available'],axis=1)
                score=np.where(available,score,bank['label'][train].mean())
                threshold=choose_threshold(bank['label'][val],score[val,-1],available[val,-1],.1)
                save_json(out/'models'/f'{name}_{seed}_legacy.json',legacy)
            torch.save(dict(model=name,state=net.state_dict(),seed=seed,threshold=float(threshold),
                            config=cfg,stage='risk'),out/'models'/f'{name}_{seed}_risk.pt')
            all_scores=dict(score=score[test],label=bank['label'][test],group=bank['group'][test],
                            available=available[test],indices=test,threshold=np.array(threshold),
                            direction=result['direction'].numpy()[test,-1],target_direction=bank['direction'][test])
            np.savez_compressed(out/f'risk_predictions_{name}_{seed}.npz',**all_scores)
            m=metrics(bank['label'][test],score[test,-1],available[test,-1],threshold)
            neg=bank['label'][test]==0
            m['episode_false_alarm']=float(((score[test]>=threshold)&available[test]).any(1)[neg].mean())
            rows.append(dict(model=name,seed=seed,**m))
            with torch.no_grad():
                f=net({k:v[train] for k,v in x.items()})['features'][:,-1].numpy()
            complexity.append(dict(model=name,seed=seed,**net.counts(),input_dimension=58,
                                   effective_rank=int(np.linalg.matrix_rank(f-f.mean(0))),fit_seconds=perf_counter()-started,
                                   legacy_risk_parameters=183 if name=='LEARNED_spatial' else 0))
            print(f'risk {name} seed={seed} AP={m["ap"]:.4f} time={perf_counter()-started:.1f}s',flush=True)
            tag='' if models is None else '_'+name
            save_csv(out/f'risk_metrics{tag}.csv',rows);save_csv(out/f'training_curves{tag}.csv',curves)
            save_csv(out/f'complexity{tag}.csv',complexity)


def collect_policy(out,cfg):
    front=Frontend(); records=[]; metadata=[]
    started=perf_counter()
    for split,count,offset in [('train',cfg['policy_train_episodes'],0),('validation',cfg['policy_validation_episodes'],10000)]:
        for i in range(count):
            scene=make_scene(cfg['scene_seed']+offset+i,cfg)
            env=World(scene,cfg);front.reset();seq=[];actions=[];risks=[];directions=[]
            for t in range(cfg['policy_steps']):
                image,mask=env.render();rec=front.step(image,cfg['dt'],mask)
                action=env.teacher()
                if rec is not None:
                    rec['context']=env.context();seq.append(rec);actions.append(action)
                    tc,di=env.collision_horizon(cfg['risk_horizon']);risks.append(float(np.isfinite(tc)));directions.append(di)
                result=env.step(action)
                if result['success'] or result['collision']: break
            data=stack_records(seq)
            data.update(action=np.array(actions),risk=np.array(risks),direction=np.array(directions))
            records.append(data)
            metadata.append(dict(split=split,scene=scene,length=len(seq),success=result['success'],collision=result['collision']))
            if (i+1)%10==0: print(f'teacher {split} {i+1}/{count} elapsed={perf_counter()-started:.1f}s',flush=True)
    # Prefix windows retain only past observations. Every frame is used once per epoch.
    packed={}
    keys=FEATURE_KEYS+['context','action','risk','direction']
    if cfg['lc4_mode']=='LC4_sparse_tune':keys=keys+['z']
    for key in keys:
        sequences=[]
        for r in records:
            a=r[key]
            for start in range(0,len(a),16):
                block=a[start:start+16]
                pad=np.repeat(block[-1:],16-len(block),axis=0)
                sequences.append(np.concatenate([block,pad]))
        packed[key]=np.array(sequences)
    splits=[]; valid=[]; episode=[]
    for i,(r,m) in enumerate(zip(records,metadata)):
        for start in range(0,len(r['action']),16):
            splits.append(m['split']);episode.append(i)
            valid.append(np.arange(16)<min(16,len(r['action'])-start))
    packed.update(split=np.array(splits),loss_valid=np.array(valid),episode=np.array(episode))
    np.savez_compressed(out/'policy_features.npz',**packed)
    save_json(out/'policy_scenes.json',metadata)
    save_json(out/'teacher_collection.json',dict(seconds=perf_counter()-started,episodes=len(records),frames=sum(m['length'] for m in metadata)))


def fit_policy(out,cfg,fraction=1.):
    bank=dict(np.load(out/'policy_features.npz'));x=tensors(bank)
    tr=np.flatnonzero(bank['split']=='train');va=np.flatnonzero(bank['split']=='validation')
    if fraction<1:
        keep=np.unique(bank['episode'][tr])[:max(1,int(cfg['policy_train_episodes']*fraction))]
        tr=tr[np.isin(bank['episode'][tr],keep)]
    target=torch.tensor(bank['action'],dtype=torch.long)
    valid=torch.tensor(bank['loss_valid'],dtype=torch.bool)
    curves=[]; costs=[]
    names=[n for n in cfg['models'] if n!='MASK-only']
    if fraction<1: names=['BioTrainable','BioScrambled','UnstructuredSmall']
    for name in names:
        for seed in cfg['training_seeds']:
            started=perf_counter();torch.manual_seed(seed)
            saved=torch.load(out/'models'/f'{name}_{seed}_risk.pt',weights_only=False)
            net=FlyNav(name,lc4_mode=cfg['lc4_mode'],hidden=cfg['hidden'],sparse_bound=cfg['sparse_bound'])
            net.load_state_dict(saved['state'])
            # Each stage uses train-only statistics; policy images differ from offline videos.
            net.fit_scaler(x['q'][tr])
            net.risk_head.requires_grad_(False)
            opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            best,state=float('inf'),None
            # Equal optimizer steps across sample-efficiency conditions; small sets resampled.
            full_batches=int(np.ceil(np.sum(bank['split']=='train')/cfg['batch_size']))
            for epoch in range(cfg['policy_epochs']):
                order=torch.tensor(tr)[torch.randperm(len(tr))]
                if fraction<1:
                    order=order.repeat(int(np.ceil(full_batches*cfg['batch_size']/len(order))))[:full_batches*cfg['batch_size']]
                losses=[];net.train()
                for ids in order.split(cfg['batch_size']):
                    logits=net({k:v[ids] for k,v in x.items()})['action']
                    loss=F.cross_entropy(logits[valid[ids]],target[ids][valid[ids]])
                    loss=loss+cfg['sparse_regularization']*net.lc4.regularizer()
                    opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
                net.eval()
                with torch.no_grad():
                    logits=net({k:v[va] for k,v in x.items()})['action']
                    vl=F.cross_entropy(logits[valid[va]],target[va][valid[va]]).item()
                    acc=(logits.argmax(-1)[valid[va]]==target[va][valid[va]]).float().mean().item()
                curves.append(dict(stage='policy',model=name,seed=seed,fraction=fraction,epoch=epoch+1,
                    train_loss=float(np.mean(losses)),validation_loss=vl,validation_accuracy=acc))
                if vl<best:best,state=vl,copy.deepcopy(net.state_dict())
            suffix='policy' if fraction==1 else 'policy_quarter'
            torch.save(dict(model=name,state=state,seed=seed,config=cfg,stage=suffix,
                            threshold=saved['threshold'],risk_checkpoint=f'{name}_{seed}_risk.pt'),out/'models'/f'{name}_{seed}_{suffix}.pt')
            costs.append(dict(model=name,seed=seed,fraction=fraction,seconds=perf_counter()-started,episodes=len(np.unique(bank['episode'][tr]))))
            save_csv(out/f'{suffix}_curves.csv',curves);save_csv(out/f'{suffix}_costs.csv',costs)
            print(f'{suffix} {name} seed={seed} best_validation_CE={best:.3f} time={perf_counter()-started:.1f}s',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--stage',choices=['init','extract','risk','collect','policy','quarter'],required=True)
    p.add_argument('--smoke',action='store_true');args=p.parse_args();out=ROOT/args.out
    torch.set_num_threads(1)
    if args.stage=='init':initialize(out,args.smoke);return
    cfg=json.loads((out/'config.json').read_text())
    if args.stage=='extract':extract_risk(out,cfg)
    elif args.stage=='risk':fit_risk(out,cfg)
    elif args.stage=='collect':collect_policy(out,cfg)
    elif args.stage=='policy':fit_policy(out,cfg)
    else:fit_policy(out,cfg,.25)


if __name__=='__main__':main()
