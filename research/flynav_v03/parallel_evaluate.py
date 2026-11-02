"""Resume independent model/seed rollouts in bounded CPU processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import json
from pathlib import Path
import numpy as np
import torch
from research.flynav_v03.features import ROOT
from research.flynav_v03.evaluate import episode,load_network
from research.flynav_v03.world import make_scene
from research.flynav_v03.experiment import save_json
from research.flynav_v03.formal import save_rows


def read(path):
    if not path.exists():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def key(row):return (row['model'],int(row['seed']),row['condition'],int(row['scene']))


def worker(out_string,name,seed,quarter,done):
    torch.set_num_threads(1)
    out=Path(out_string);cfg=json.loads((out/'config.json').read_text())
    folder=out/('closed_loop_quarter' if quarter else 'closed_loop')
    net=risknet=None;threshold=float('inf')
    if name!='Oracle':
        net,_=load_network(out,name,seed,'policy_quarter' if quarter else 'policy')
        risknet,saved=load_network(out,name,seed,'risk');threshold=saved['threshold']
        if name.removeprefix('Parent_')=='LEARNED_spatial':threshold=.5
    rows=[];scenes=json.loads((folder/'scenes.json').read_text())
    for condition in (['clean'] if quarter or name.startswith('Parent_') else ['clean']+cfg['ood']):
        for scene in (scenes if condition=='clean' else scenes[:6]):
            item=(name,seed,condition,scene['seed'])
            if item in done:continue
            metrics,trajectory=episode(scene,cfg,condition,net,risknet,threshold)
            row=dict(model=name,seed=seed,condition=condition,scene=scene['seed'],**metrics)
            save_json(folder/'trajectories'/f'{name}_{seed}_{condition}_{scene["seed"]}.json',trajectory)
            rows.append(row);save_rows(folder/'parts'/f'{name}_{seed}.csv',rows)
    return rows


def run(out,quarter=False,workers=4,models=None):
    cfg=json.loads((out/'config.json').read_text());folder=out/('closed_loop_quarter' if quarter else 'closed_loop')
    folder.mkdir(exist_ok=True);(folder/'parts').mkdir(exist_ok=True);(folder/'trajectories').mkdir(exist_ok=True)
    if not (folder/'scenes.json').exists():
        save_json(folder/'scenes.json',[make_scene(cfg.get('evaluation_scene_seed',cfg['scene_seed']+20000)+i,cfg) for i in range(cfg['policy_test_episodes'])])
    rows=read(folder/'episodes.csv')
    for part in (folder/'parts').glob('*.csv'):rows.extend(read(part))
    unique={key(r):r for r in rows};done=set(unique)
    names=['BioTrainable','BioScrambled','UnstructuredSmall'] if quarter else [n for n in cfg['models'] if n!='MASK-only']
    if models is not None:names=models
    tasks=[(n,s) for n in names for s in cfg['training_seeds']]
    if not quarter and models is None:tasks=[('Oracle',0)]+tasks
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,str(out),n,s,quarter,done):(n,s) for n,s in tasks}
        for future in as_completed(futures):
            new=future.result()
            for row in new:unique[key(row)]=row
            rows=list(unique.values());save_rows(folder/'episodes.csv',rows)
            n,s=futures[future];sample=[r for r in rows if r['model']==n and int(r['seed'])==s and r['condition']=='clean']
            print(f'parallel {n} seed={s}, total_saved={len(rows)}, clean_success={np.mean([float(r["success"]) for r in sample]):.3f}',flush=True)
    save_json(folder/'parallel_execution.json',dict(workers=workers,resumed_rows=len(done),final_rows=len(unique),behavior_or_budget_changed=False))


def timing(out):
    """An isolated replay benchmark; repeats are excluded from outcome statistics."""
    torch.set_num_threads(1);cfg=json.loads((out/'config.json').read_text())
    scenes=json.loads((out/'closed_loop/scenes.json').read_text())[:2]
    rows=[];frames=[]
    for name in ['Oracle']+[n for n in cfg['models'] if n!='MASK-only' and not n.startswith('Parent_')]:
        net=risknet=None;threshold=float('inf')
        if name!='Oracle':
            net,_=load_network(out,name,41,'policy');risknet,saved=load_network(out,name,41,'risk')
            threshold=.5 if name=='LEARNED_spatial' else saved['threshold']
        times=[]
        for scene in scenes:
            _,trace=episode(scene,cfg,'clean',net,risknet,threshold)
            for index,r in enumerate(trace):
                if index==0:continue
                times.append(r['latency_ms']);frames.append(dict(model=name,scene=scene['seed'],step=index,latency_ms=r['latency_ms']))
        rows.append(dict(model=name,frames=len(times),scenes=2,seed=0 if name=='Oracle' else 41,
                         p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95))))
        print(f'isolated latency {name}: {rows[-1]["p50_ms"]:.2f}/{rows[-1]["p95_ms"]:.2f}ms',flush=True)
    save_rows(out/'isolated_latency.csv',rows);save_rows(out/'isolated_latency_frames.csv',frames)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--quarter',action='store_true');p.add_argument('--timing',action='store_true')
    p.add_argument('--models',nargs='+');a=p.parse_args()
    if a.timing:timing(ROOT/a.out)
    else:run(ROOT/a.out,a.quarter,a.workers,a.models)
