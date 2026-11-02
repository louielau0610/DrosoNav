"""Frozen v0.2 benchmark, three availability views and three training seeds."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

import numpy as np
import scipy

from research.flynav_v01.collision_test import (average_precision, choose_threshold, direct_features,
                                               metrics, save_csv)
from research.flynav_v01.data import load_lc4
from research.flynav_v01.network import lc4_readout
from research.flynav_v01.pipeline import VideoDualPath
from research.flynav_v01.lplc2_v02 import LocalOpponent, coarse_channels, ttc_bank
from research.flynav_v01.v02_learning import (summary_prefix, fit_linear, predict_linear,
                                             fit_spatial, predict_spatial)
from research.flynav_v01.v02_scenes import make_counterfactuals, frames

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
MAIN = ['L0','L1','L2','LC4-only','LC4+L2','MOMENT+L2','DIRECT-flow','MASK-only','LEARNED-spatial','TTC']
ABLATIONS = ['L0-time','L1-time','L2-no-inhibition','L2-global-rect','L2-no-branches','L2-permuted','L2-no-time','L2-no-masks']
MODELS = MAIN + ABLATIONS
BASES = ['L0','L1','L2','L0-time','L1-time','L2-no-inhibition','L2-global-rect','L2-no-branches',
         'L2-permuted','L2-no-time','LC4','MOMENT','DIRECT','LEARNED','TTC','FRACTION']


def jsonable(value):
    if isinstance(value, dict): return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


def save_json(path, data):
    path.write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2), encoding='utf-8')


def extract_one(scene, config, pipe, local):
    pipe.reset(); local.reset()
    values, complete = {k:[] for k in BASES}, {k:[] for k in BASES}
    timing, examples = [], []
    for frame in frames(scene, config, pipe.encoder.shape):
        if not examples: examples.append(frame)
        start = perf_counter()
        out = pipe.step(frame, 1/config['fps'])
        front_s = perf_counter()-start
        if not out['ready']: continue
        start = perf_counter()
        enc = out['encoder']
        response, support = local.step(enc['flow'], enc['flow_valid'], 1/config['fps'])
        local_s = perf_counter()-start
        for k, v in response.items():
            values[k].append(v)
            complete[k].append(support['complete_support'] & np.isfinite(v))
        lc4 = out['features'][:4]
        moment = []
        for side in ('L','R'):
            p = out['projection'][side]
            z = np.where(p['valid'],p['values'],0.)
            moment.extend(lc4_readout(pipe.data[side],z,'MOMENT')['features'])
        moment = np.array(moment)
        moment[~out['valid'][:4]] = np.nan
        values['LC4'].append(lc4)
        values['MOMENT'].append(moment)
        for k in ['LC4','MOMENT']: complete[k].append(out['complete_support'][:4] & np.isfinite(lc4))
        start = perf_counter()
        d, dc = direct_features(enc)
        q = coarse_channels(enc['flow'], enc['flow_valid'])
        ttc = ttc_bank(enc['flow'],enc['flow_valid'],local.centers)
        values['DIRECT'].append(d); complete['DIRECT'].append(dc)
        values['LEARNED'].append(q); complete['LEARNED'].append(np.zeros(64,bool))
        values['TTC'].append(ttc); complete['TTC'].append(support['complete_support'] & np.isfinite(ttc))
        values['FRACTION'].append(support['support_fraction']); complete['FRACTION'].append(support['complete_support'])
        timing.append([front_s,local_s,perf_counter()-start])
        last = frame
    examples.append(last)
    return ({k:np.array(v) for k,v in values.items()}, {k:np.array(v) for k,v in complete.items()},
            np.array(timing), examples)


def extract(output):
    output.mkdir(parents=True,exist_ok=False)
    config = json.loads((MODULE/'v02_config.json').read_text(encoding='utf-8'))
    video = json.loads((ROOT/config['video_config']).read_text(encoding='utf-8'))
    (output/'code').mkdir()
    for source in MODULE.glob('*.py'): shutil.copy2(source,output/'code'/source.name)
    for name in ['v02_config.json','v02_protocol.md','video_config.json']:
        shutil.copy2(MODULE/name,output/name)
    files = list((ROOT/video['source_root']/'frozen_A').glob('prepared_*.npz'))
    files += list((ROOT/video['source_root']).glob('model_weights_*.npz'))
    files += list((ROOT/video['source_root']).parent.glob('independent_grid_*.csv'))
    save_json(output/'manifest.json',dict(started=datetime.now().isoformat(),python=sys.version,
        numpy=np.__version__,scipy=scipy.__version__,processor=platform.processor(),platform=platform.platform(),
        threads={k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']},
        sources=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,modified=p.stat().st_mtime) for p in files]))
    scenes = make_counterfactuals(config)
    save_json(output/'scenes.json',scenes)
    pipe = VideoDualPath(load_lc4(ROOT/video['source_root']),video)
    local = LocalOpponent(video['image_shape'],video['radial'],config)
    banks, comps, timing, examples = {k:[] for k in BASES},{k:[] for k in BASES},[],{}
    for i,scene in enumerate(scenes):
        v,c,t,images = extract_one(scene,config,pipe,local)
        for k in BASES: banks[k].append(v[k]); comps[k].append(c[k])
        timing.append(t)
        if scene['split']=='test':
            examples.setdefault(scene['category']+'_'+str(scene['label']),np.array(images))
        if (i+1)%100==0: print(f'v0.2 extracted {i+1}/{len(scenes)}',flush=True)
    np.savez_compressed(output/'features.npz',**{k:np.array(v) for k,v in banks.items()},
                        **{k+'__complete':np.array(c) for k,c in comps.items()})
    np.savez_compressed(output/'examples.npz',**examples)
    np.save(output/'component_timing.npy',np.array(timing))
    # Old test images form a reference-only evaluation; old files are read only.
    old_config = json.loads((ROOT/config['old_reference']/'collision_config.json').read_text(encoding='utf-8'))
    old_scenes = json.loads((ROOT/config['old_reference']/'scenes.json').read_text(encoding='utf-8'))
    old_scenes = [s for s in old_scenes if s['split']=='test']
    old_banks,old_comps = {k:[] for k in BASES},{k:[] for k in BASES}
    for scene in old_scenes:
        scene = dict(scene,category=scene['condition'])
        v,c,_,_ = extract_one(scene,old_config,pipe,local)
        for k in BASES: old_banks[k].append(v[k]);old_comps[k].append(c[k])
    save_json(output/'old_reference_scenes.json',old_scenes)
    np.savez_compressed(output/'old_reference_features.npz',**{k:np.array(v) for k,v in old_banks.items()},
                        **{k+'__complete':np.array(c) for k,c in old_comps.items()})
    print('Extraction and old reference complete',flush=True)


def make_view(raw, view, config):
    values = {k:raw[k].copy() for k in BASES}
    complete = {k:raw[k+'__complete'].copy() for k in BASES}
    if view == 'natural': return values,complete
    # Mechanism comparison uses identical center/time support across all local variants.
    local_names=BASES[:10]
    shared=np.logical_and.reduce([np.isfinite(values[k]) for k in local_names])
    shared_complete=np.logical_and.reduce([complete[k] for k in local_names])
    for k in local_names:
        values[k]=np.where(shared,values[k],np.nan)
        complete[k]=shared_complete.copy()
    for k in BASES:
        v,c = values[k],complete[k]
        if k == 'FRACTION':
            matched = np.minimum(v[0::2],v[1::2])
            v[0::2]=matched; v[1::2]=matched
        else:
            common = np.isfinite(v[0::2]) & np.isfinite(v[1::2])
            v[0::2]=np.where(common,v[0::2],np.nan)
            v[1::2]=np.where(common,v[1::2],np.nan)
        common_complete=c[0::2]&c[1::2]
        c[0::2]=common_complete;c[1::2]=common_complete
    if view == 'matched': return values,complete
    rng = np.random.default_rng(config['missing_seed'])
    n,t,_ = values['L0'].shape
    drop = np.repeat(rng.random((n//2,t,9)) < config['missing_probability'],2,axis=0)
    lc4_drop=np.repeat(rng.random((n//2,t,4))<config['missing_probability'],2,axis=0)
    # 4x4 observation cells map to nearest point on the fixed 3x3 center grid.
    axis=np.array([0,0,1,2])
    learned_index=np.repeat((axis[:,None]*3+axis[None,:]).ravel(),4)
    for k,v in values.items():
        if k in ('LC4','MOMENT'): missing=lc4_drop
        elif k=='LEARNED': missing=drop[:,:,learned_index]
        elif k=='DIRECT': missing=drop[:,:,np.repeat([0,2,6,8],3)]
        else: missing=drop
        values[k]=np.where(missing,0 if k=='FRACTION' else np.nan,v)
        complete[k] &= ~missing
    return values,complete


def model_inputs(values, complete, model):
    l2=summary_prefix(values['L2'],complete['L2'])
    lc4=summary_prefix(values['LC4'],complete['LC4'])
    fraction=np.cumsum(values['FRACTION'],axis=1)/np.arange(1,values['FRACTION'].shape[1]+1)[None,:,None]
    markers=np.concatenate([l2[:,:,18:],lc4[:,:,8:],fraction],axis=-1)
    if model=='MASK-only': return markers,markers,np.isfinite(values['L2']).any(axis=-1)
    if model=='LEARNED-spatial': return values['LEARNED'],markers,np.isfinite(values['LEARNED']).any(axis=-1)
    if model=='TTC':
        valid=np.isfinite(values['TTC']).any(axis=-1)
        score=np.max(np.where(np.isfinite(values['TTC']),values['TTC'],-np.inf),axis=-1)
        return score,markers,valid
    if model in ('LC4+L2','MOMENT+L2'):
        base='LC4' if model=='LC4+L2' else 'MOMENT'
        v=np.concatenate([values[base],values['L2']],axis=-1)
        c=np.concatenate([complete[base],complete['L2']],axis=-1)
    else:
        base={'LC4-only':'LC4','DIRECT-flow':'DIRECT','L2-no-masks':'L2'}.get(model,model)
        v,c=values[base],complete[base]
    x=summary_prefix(v,c)
    if model=='L2-no-masks': x=x[:,:,:v.shape[-1]*2]
    return x,markers,np.isfinite(v).any(axis=-1)


def distribution_rows(values,complete,scenes,view):
    rows=[]
    for i,s in enumerate(scenes):
        rows.append(dict(view=view,id=s['id'],group=s['group'],label=s['label'],split=s['split'],
            category=s['category'],valid_fraction=float(np.isfinite(values['L2'][i]).mean()),
            complete_fraction=float(complete['L2'][i].mean()),last_valid=float(np.isfinite(values['L2'][i,-1]).mean()),
            pixel_support_fraction=float(values['FRACTION'][i].mean())))
    return rows


def predict_model(model,state,x,markers):
    if model=='TTC': return np.where(np.isfinite(x),x,0.)
    if model=='LEARNED-spatial': return predict_spatial(state,x,markers)
    return predict_linear(state,x)


def evaluate(output):
    (output/'evaluation_code').mkdir(exist_ok=True)
    if not (output/'protocol_at_extraction.md').exists():
        shutil.copy2(output/'v02_protocol.md',output/'protocol_at_extraction.md')
    shutil.copy2(MODULE/'v02_protocol.md',output/'v02_protocol.md')
    for source in MODULE.glob('*.py'): shutil.copy2(source,output/'evaluation_code'/source.name)
    shutil.copy2(MODULE/'v02_protocol.md',output/'evaluation_code'/'v02_protocol.md')
    config=json.loads((output/'v02_config.json').read_text(encoding='utf-8'))
    scenes=json.loads((output/'scenes.json').read_text(encoding='utf-8'))
    old_scenes=json.loads((output/'old_reference_scenes.json').read_text(encoding='utf-8'))
    raw=np.load(output/'features_for_evaluation.npz')
    old_raw=np.load(output/'old_reference_features_for_evaluation.npz')
    old_values={k:old_raw[k] for k in BASES}
    old_complete={k:old_raw[k+'__complete'] for k in BASES}
    labels=np.array([s['label'] for s in scenes]);splits=np.array([s['split'] for s in scenes])
    category=np.array([s['category'] for s in scenes])
    train,validation,test=[splits==s for s in ['train','validation','test']]
    old_y=np.array([s['label'] for s in old_scenes])
    prior=float(labels[train].mean())
    all_metrics,predictions,costs,distributions,warning_rows=[],[],[],[],[]
    prefix_scores={};models_dir=output/'models';models_dir.mkdir(exist_ok=True)
    for view in ['natural','matched','perturbed']:
        values,complete=make_view(raw,view,config)
        distributions.extend(distribution_rows(values,complete,scenes,view))
        for model in MODELS:
            x,markers,valid=model_inputs(values,complete,model)
            available=valid if model=='TTC' else np.cumsum(valid,axis=1)>0
            for seed in config['training_seeds']:
                start=perf_counter()
                if model=='TTC': state=dict(parameters=0,iterations=0)
                elif model=='LEARNED-spatial': state=fit_spatial(x[train],markers[train,-1],labels[train],seed,config)
                else: state=fit_linear(x[train,-1],labels[train],seed,config['logistic_l2'])
                fit_seconds=perf_counter()-start
                start=perf_counter()
                scores=predict_model(model,state,x,markers)
                prediction_seconds=perf_counter()-start
                scores=np.where(available,scores,0. if model=='TTC' else prior)
                threshold=choose_threshold(labels[validation],scores[validation,-1],available[validation,-1],config['validation_fpr_limit'])
                state['threshold']=float(threshold) if np.isfinite(threshold) else None
                save_json(models_dir/f'{view}_{model}_{seed}.json',state)
                for condition in ['ALL']+config['conditions']:
                    idx=test & ((category==condition) if condition!='ALL' else True)
                    all_metrics.append(dict(view=view,model=model,seed=seed,condition=condition,
                        **metrics(labels[idx],scores[idx,-1],available[idx,-1],threshold)))
                prefix_scores[f'{view}|{model}|{seed}']=scores[test]
                for i in range(len(scenes)):
                    predictions.append(dict(view=view,model=model,seed=seed,id=scenes[i]['id'],group=scenes[i]['group'],
                        split=scenes[i]['split'],condition=category[i],label=int(labels[i]),score=float(scores[i,-1]),
                        available=bool(available[i,-1]),alarm=bool(available[i,-1] and scores[i,-1]>=threshold)))
                times=(np.arange(scores.shape[1])-scores.shape[1]+1)/config['fps']
                for i in np.flatnonzero(test):
                    contact=scenes[i]['contact_seconds']
                    alarms=available[i] & (scores[i]>=threshold)
                    lead=None
                    if contact is not None:
                        ttc=contact-times
                        eligible=alarms & (ttc>0) & (ttc<=config['horizon_seconds'])
                        if eligible.any(): lead=float(ttc[np.flatnonzero(eligible)[0]])
                    warning_rows.append(dict(view=view,model=model,seed=seed,id=scenes[i]['id'],label=int(labels[i]),
                        detected=lead is not None,lead_seconds=lead,any_alarm=bool(alarms.any())))
                costs.append(dict(view=view,model=model,seed=seed,input_dimension=(64+markers.shape[-1] if model=='LEARNED-spatial' else x.shape[-1] if x.ndim==3 else 1),
                    trainable_parameters=state['parameters'],iterations=state['iterations'],fit_seconds=fit_seconds,
                    cached_prediction_seconds=prediction_seconds))
                if view=='natural':
                    ox,om,ov=model_inputs(old_values,old_complete,model)
                    oa=ov if model=='TTC' else np.cumsum(ov,axis=1)>0
                    old_scores=predict_model(model,state,ox,om)
                    old_scores=np.where(oa,old_scores,0. if model=='TTC' else prior)
                    all_metrics.append(dict(view='old_reference',model=model,seed=seed,condition='ALL',
                        **metrics(old_y,old_scores[:,-1],oa[:,-1],threshold)))
                    prefix_scores[f'old_reference|{model}|{seed}']=old_scores
                    for i,s in enumerate(old_scenes):
                        predictions.append(dict(view='old_reference',model=model,seed=seed,id=s['id'],group=s['group'],
                            split='test',condition=s['condition'],label=s['label'],score=float(old_scores[i,-1]),
                            available=bool(oa[i,-1]),alarm=bool(oa[i,-1] and old_scores[i,-1]>=threshold)))
            print(f'Evaluated {view} {model} (3 seeds)',flush=True)
    save_csv(output/'metrics.csv',all_metrics);save_csv(output/'predictions.csv',predictions)
    save_csv(output/'complexity.csv',costs);save_csv(output/'availability.csv',distributions)
    save_csv(output/'warning.csv',warning_rows)
    np.savez_compressed(output/'prefix_predictions.npz',**prefix_scores)
    bootstrap(output,config,scenes,prefix_scores)


def bootstrap(output,config,scenes,scores):
    tests=[s for s in scenes if s['split']=='test']
    y=np.array([s['label'] for s in tests])
    rng=np.random.default_rng(config['scene_seed']+1)
    groups=len(tests)//2
    draws=rng.integers(groups,size=(config['bootstrap_replicates'],groups))
    indices=(draws[:,:,None]*2+np.arange(2)).reshape(len(draws),-1)
    comparisons=[]
    pairs=[('L2','L0'),('L2','LEARNED-spatial'),('LC4+L2','L2'),('L2','MASK-only'),
           ('L1','L0'),('L2','L1-time')]+[('L2',m) for m in ABLATIONS if m.startswith('L2-')]
    for view in ['natural','matched','perturbed']:
        for a,b in pairs:
            differences=[]
            for idx in indices:
                differences.append(np.mean([average_precision(y[idx],scores[f'{view}|{a}|{seed}'][idx,-1])-
                    average_precision(y[idx],scores[f'{view}|{b}|{seed}'][idx,-1]) for seed in config['training_seeds']]))
            difference=np.mean([average_precision(y,scores[f'{view}|{a}|{seed}'][:,-1])-
                average_precision(y,scores[f'{view}|{b}|{seed}'][:,-1]) for seed in config['training_seeds']])
            lo,hi=np.quantile(differences,[.025,.975]); flo,fhi=np.quantile(differences,[.00625,.99375])
            comparisons.append(dict(view=view,comparison=a+' minus '+b,ap_difference=float(difference),
                lower95=float(lo),upper95=float(hi),lower98_75=float(flo),upper98_75=float(fhi)))
    save_csv(output/'comparisons.csv',comparisons)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--stage',choices=['extract','evaluate'],required=True)
    args=parser.parse_args()
    (extract if args.stage=='extract' else evaluate)(Path(args.out))
