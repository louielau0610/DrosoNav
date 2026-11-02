"""Measured pixels-to-score replay on predetermined test videos, no renderer time."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from research.flynav_v01.collision_test import direct_features,save_csv
from research.flynav_v01.data import load_lc4
from research.flynav_v01.network import lc4_readout
from research.flynav_v01.pipeline import VideoDualPath
from research.flynav_v01.lplc2_v02 import LocalOpponent,coarse_channels,ttc_bank
from research.flynav_v01.v02_benchmark import MAIN,ROOT,predict_model
from research.flynav_v01.v02_learning import summary_prefix
from research.flynav_v01.v02_scenes import frames


def restore(value):
    if isinstance(value,dict):return {k:restore(v) for k,v in value.items()}
    return np.array(value) if isinstance(value,list) else value


def run(output):
    config=json.loads((output/'v02_config.json').read_text(encoding='utf-8'))
    video=json.loads((output/'video_config.json').read_text(encoding='utf-8'))
    scenes=json.loads((output/'scenes.json').read_text(encoding='utf-8'))
    test=[s for s in scenes if s['split']=='test']
    chosen=[]
    for category in config['conditions']:
        group=next(s['group'] for s in test if s['category']==category)
        chosen.extend([s for s in test if s['group']==group])
    data=load_lc4(ROOT/video['source_root'])
    cached=np.load(output/'prefix_predictions.npz')
    rows=[]
    for model in MAIN:
        state=restore(json.loads((output/'models'/f'natural_{model}_{config["training_seeds"][0]}.json').read_text(encoding='utf-8')))
        for scene in chosen:
            images=list(frames(scene,config,video['image_shape']))
            pipe=VideoDualPath(data,video)
            local=LocalOpponent(video['image_shape'],video['radial'],config)
            values,comps,qs,meta_history,fractions=[],[],[],[],[]
            l2hist,lc4hist,l2comp,lc4comp=[],[],[],[]
            for image in images:
                start=perf_counter()
                out=pipe.step(image,1/config['fps'])
                front_end=perf_counter()
                if not out['ready']:continue
                enc=out['encoder'];lc4=out['features'][:4]
                l2=None
                if model in ['L2','LC4+L2','MOMENT+L2','MASK-only','LEARNED-spatial']:
                    l2,support=local.step_selected('L2',enc['flow'],enc['flow_valid'],1/config['fps'])
                else:support=out['lplc2']
                if model in ['L0','L1']:
                    value,support=local.step_selected(model,enc['flow'],enc['flow_valid'],1/config['fps'])
                    comp=support['complete_support']&np.isfinite(value)
                elif model=='LC4-only':value,comp=lc4,out['complete_support'][:4]
                elif model in ['L2','LC4+L2','MOMENT+L2']:
                    value,comp=l2,support['complete_support']&np.isfinite(l2)
                    if model!='L2':
                        branch=lc4
                        if model=='MOMENT+L2':
                            branch=[]
                            for side in ('L','R'):
                                p=out['projection'][side]
                                branch.extend(lc4_readout(data[side],np.where(p['valid'],p['values'],0),'MOMENT')['features'])
                            branch=np.array(branch);branch[~out['valid'][:4]]=np.nan
                        value=np.r_[branch,l2];comp=np.r_[out['complete_support'][:4],comp]
                elif model=='DIRECT-flow':value,comp=direct_features(enc)
                elif model=='TTC':
                    value=ttc_bank(enc['flow'],enc['flow_valid'],local.centers)
                    comp=support['complete_support']&np.isfinite(value)
                else:
                    l2hist.append(l2);lc4hist.append(lc4)
                    l2comp.append(support['complete_support']&np.isfinite(l2));lc4comp.append(out['complete_support'][:4])
                    fractions.append(support['support_fraction'])
                    a=summary_prefix(np.array(l2hist)[None],np.array(l2comp)[None])[:,:,18:]
                    b=summary_prefix(np.array(lc4hist)[None],np.array(lc4comp)[None])[:,:,8:]
                    f=np.cumsum(np.array(fractions)[None],axis=1)/np.arange(1,len(fractions)+1)[None,:,None]
                    markers=np.concatenate([a,b,f],axis=-1)
                    if model=='LEARNED-spatial':qs.append(coarse_channels(enc['flow'],enc['flow_valid']))
                feature_end=perf_counter()
                if model in ['MASK-only','LEARNED-spatial']:
                    x=markers if model=='MASK-only' else np.array(qs)[None]
                    score=predict_model(model,state,x,markers)[0,-1]
                    available=np.isfinite(np.array(qs)).any() if model=='LEARNED-spatial' else np.isfinite(np.array(l2hist)).any()
                else:
                    values.append(value);comps.append(comp)
                    x=np.array(values)[None]
                    available=np.isfinite(value).any() if model=='TTC' else np.isfinite(x).any()
                    if model=='TTC':score=float(np.nanmax(value)) if np.isfinite(value).any() else 0.
                    else:score=predict_model(model,state,summary_prefix(x,np.array(comps)[None]),None)[0,-1]
                if not available:score=0. if model=='TTC' else .5
                end=perf_counter()
                rows.append(dict(model=model,id=scene['id'],frame=len(values) if values else len(l2hist),
                    front_ms=1000*(front_end-start),feature_ms=1000*(feature_end-front_end),
                    head_ms=1000*(end-feature_end),total_ms=1000*(end-start)))
            index=next(i for i,s in enumerate(test) if s['id']==scene['id'])
            expected=cached[f'natural|{model}|{config["training_seeds"][0]}'][index,-1]
            if not np.isclose(score,expected,atol=1e-8,rtol=1e-7):
                raise ValueError(f'Independent replay differs for {model}, {scene["id"]}: {score} vs {expected}')
        print(f'Latency replay {model}: 20 videos complete',flush=True)
    save_csv(output/'latency_frames.csv',rows)
    summary=[]
    for model in MAIN:
        selected=[r for r in rows if r['model']==model]
        r=dict(model=model,videos=20,frames=len(selected))
        for key in ['front_ms','feature_ms','head_ms','total_ms']:
            r[key+'_p50']=float(np.median([s[key] for s in selected]))
            r[key+'_p95']=float(np.quantile([s[key] for s in selected],.95))
        summary.append(r)
    save_csv(output/'latency.csv',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    run(Path(parser.parse_args().out))
