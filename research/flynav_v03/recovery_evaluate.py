"""Frozen independent worlds and identical recovery starts; no student takeover."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np
import torch
from research.flynav_v03.features import ROOT
from research.flynav_v03.dagger_evaluate import load_policy
from research.flynav_v03.recovery_data import TYPES
from research.flynav_v03.recovery_world import find_snapshot,rollout,offline_agreement
from research.flynav_v03.formal import save_rows
from research.flynav_v03.experiment import save_json


def snapshot_job(out_string,scene,target):
    torch.set_num_threads(1);out=Path(out_string);cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    source=ROOT/cfg['source'];models={}
    for name,base,seed in [('historical_Bio_41','BioTrainable',41),('historical_Small_43','UnstructuredSmall',43)]:
        models[name],_=load_policy(source/'checkpoints'/f'{base}_DAgger_{seed}_selected.pt')
    started=perf_counter();snapshot,attempts=find_snapshot(scene,world,cfg,target,models)
    row=dict(scene=scene['seed'],target_type=TYPES[target],found=int(snapshot is not None),
        attempted_sources=len(attempts)+int(snapshot is not None),
        environment_steps=sum(r['steps'] for r in attempts)+(snapshot['world']['steps'] if snapshot else 0),
        wall_seconds=perf_counter()-started,source=snapshot['source'] if snapshot else '',
        remaining_steps=snapshot['remaining_steps'] if snapshot else 0)
    if snapshot is not None:
        snapshot['snapshot_id']=str(scene['seed']);torch.save(snapshot,out/'snapshots'/f"{scene['seed']}.pt")
    return row


def build_bank(out):
    cfg=json.loads((out/'config.json').read_text());scenes=json.loads((out/'snapshot_candidates_scenes.json').read_text())
    assert not (out/'snapshot_bank.json').exists()
    rows=[];targets=np.tile([1,2,3],len(scenes)//3)
    np.random.default_rng(cfg['snapshot_base_seed']+17000).shuffle(targets)
    save_json(out/'snapshot_target_assignment.json',[dict(scene=s['seed'],target_type=TYPES[int(k)]) for s,k in zip(scenes,targets)])
    with ProcessPoolExecutor(max_workers=cfg['evaluation_workers']) as pool:
        jobs=[pool.submit(snapshot_job,str(out),s,int(k)) for s,k in zip(scenes,targets)]
        for job in as_completed(jobs):
            rows.append(job.result());save_rows(out/'snapshot_candidate_index.csv',sorted(rows,key=lambda r:r['scene']))
            if len(rows)%30==0:print(f'SNAPSHOT candidates complete: {len(rows)}/{len(scenes)}',flush=True)
    counts={k:0 for k in TYPES[1:]};bank=[];target=cfg['snapshot_target']//3
    for row in sorted(rows,key=lambda r:r['scene']):
        if row['found'] and counts[row['target_type']]<target:
            bank.append(row);counts[row['target_type']]+=1
    assert len(bank)>=cfg['snapshot_minimum'],f'Only {len(bank)} eligible snapshots; report shortage before any test.'
    save_rows(out/'snapshot_bank.csv',bank)
    save_json(out/'snapshot_bank.json',dict(snapshots=bank,counts=counts,worlds=len({r['scene'] for r in bank}),
        selected_before_teacher_results=True,training_features_added=0))


def evaluate_job(out_string,strategy,seed,mode):
    torch.set_num_threads(1);out=Path(out_string);cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    reference=strategy=='Oracle';model=None
    if not reference:model,saved=load_policy(out/'checkpoints'/f'{strategy}_{seed}_selected.pt');version=saved['round']
    else:version=-1
    rows=[];annotations=[]
    if mode=='closed_loop':
        scenes=json.loads((out/'sealed_test_scenes.json').read_text())
        cases=[(s,c,None) for c in ['clean']+world['ood'] for s in (scenes if c=='clean' else scenes[:cfg['ood_groups']])]
    else:
        bank=json.loads((out/'snapshot_bank.json').read_text())['snapshots'];cases=[]
        for entry in bank:
            cases.append((None,'clean',out/'snapshots'/f"{entry['scene']}.pt"))
    for i,(scene,condition,snap) in enumerate(cases):
        if mode=='snapshot':
            snap=torch.load(snap,weights_only=False);scene=snap['scene']
        metric,trace=rollout(model,scene,world,cfg,snapshot=snap,condition=condition,reference=reference)
        if not reference:
            assert metric['teacher_queries']==metric['teacher_takeovers']==0
            agreement,labels=offline_agreement(scene,world,trace,condition);metric.update(agreement)
            annotations.extend(dict(mode=mode,strategy=strategy,seed=seed,scene=scene['seed'],condition=condition,**r) for r in labels)
        else:metric.update(offline_recovery_labels=0,offline_recovery_correct=0)
        row=dict(mode=mode,strategy=strategy,seed=seed,selected_phase=version,scene=scene['seed'],condition=condition,
            snapshot_type=snap['recovery_type'] if snap else '',snapshot_source=snap['source'] if snap else '',
            first_action=trace[0]['queued_action'],**metric)
        rows.append(row)
        save_json(out/'trajectories'/f'{mode}_{strategy}_{seed}_{condition}_{scene["seed"]}.json',dict(scene=scene,trajectory=trace))
        if (i+1)%30==0 or i==len(cases)-1:
            save_rows(out/'parts'/f'{mode}_{strategy}_{seed}.csv',rows)
            if annotations:save_rows(out/'parts'/f'{mode}_{strategy}_{seed}_offline_labels.csv',annotations)
            print(f'EVAL {mode} {strategy}/{seed}: {i+1}/{len(cases)}',flush=True)
    return rows


def evaluate(out):
    assert (out/'training_complete.json').is_file(),'All training/validation selection must finish before unblinding.'
    assert (out/'snapshot_bank.json').is_file(),'Freeze all starts before teacher recovery results.'
    assert (out/'b_eligibility.json').is_file(),'B decision must precede A unblinding.'
    assert not (out/'test_opened.json').exists()
    cfg=json.loads((out/'config.json').read_text());save_json(out/'test_opened.json',dict(stage='R3',training_frozen=True))
    tasks=[]
    for mode in ['closed_loop','snapshot']:
        for seed in cfg['training_seeds']:
            for base in cfg['models']:
                for method in cfg['methods']:tasks.append((f'{base}_{method}',seed,mode))
        tasks.append(('Oracle',0,mode))
    all_rows=[];started=perf_counter()
    with ProcessPoolExecutor(max_workers=cfg['evaluation_workers']) as pool:
        jobs=[pool.submit(evaluate_job,str(out),n,s,m) for n,s,m in tasks]
        for job in as_completed(jobs):
            all_rows+=job.result();save_rows(out/'episode_metrics.csv',all_rows)
    save_json(out/'evaluation_complete.json',dict(rows=len(all_rows),wall_seconds=perf_counter()-started,weights_changed_after_test=False))


def timing(out):
    cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text());torch.set_num_threads(1)
    scenes=json.loads((out/'sealed_test_scenes.json').read_text())[:2];rows=[];frames=[]
    for base in cfg['models']:
        for method in cfg['methods']:
            strategy=f'{base}_{method}';model,_=load_policy(out/'checkpoints'/f'{strategy}_41_selected.pt');times=[]
            for scene in scenes:
                _,trace=rollout(model,scene,world,cfg)
                for r in trace:
                    if r['ready']:
                        times.append(r['latency_ms']);frames.append(dict(strategy=strategy,scene=scene['seed'],step=r['step'],
                            latency_ms=r['latency_ms'],render_ms=r['render_ms'],encoder_ms=r['encoder_ms'],policy_ms=r['policy_ms']))
            rows.append(dict(strategy=strategy,seed=41,scenes=2,ready_frames=len(times),p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95))))
    save_rows(out/'latency.csv',rows);save_rows(out/'latency_frames.csv',frames)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=['bank','evaluate','timing'],required=True);a=p.parse_args()
    {'bank':build_bank,'evaluate':evaluate,'timing':timing}[a.stage](ROOT/a.out)
