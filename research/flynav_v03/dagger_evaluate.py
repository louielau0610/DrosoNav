"""Sealed final evaluation, offline expert annotation, paired metrics and timing."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from research.flynav_v03.features import ROOT,Frontend
from research.flynav_v03.model import FlyNav
from research.flynav_v03.world import make_scene,World
from research.flynav_v03.experiment import save_json
from research.flynav_v03.formal import save_rows
from research.flynav_v03.dagger_collect import collect_episode,restore_world,policy_action


def load_policy(path):
    saved=torch.load(path,weights_only=False);cfg=saved['config']
    model=FlyNav(saved['model'],lc4_mode=cfg['lc4_mode'],hidden=cfg['hidden'],sparse_bound=cfg['sparse_bound'])
    model.load_state_dict(saved['state']);model.eval()
    return model,saved


class GeometryReferenceProposal:
    """Unused proposal for an explicitly expert-only reference rollout."""
    def __call__(self,x):
        n,t=x['context'].shape[:2];z=torch.zeros(n,t,9);z[:,:,7]=1
        return {'action':z}


def offline_agreement(scene,world,condition,trace):
    # Never called inside the student loop. Labels cannot affect any test action.
    chosen=[r for r in trace if r['ready'] and (r['step']%8==1 or r['phase']=='startup')]
    totals={p:[0,0] for p in ['startup','approach','recovery','cruise']};rows=[]
    if not chosen:return totals,rows
    env=restore_world(scene,world,chosen[0]['before'],condition)
    for row in chosen:
        state=row['before']
        for key in ['position','motion','pending','obstacles']:setattr(env,key,np.array(state[key],float))
        for key in ['heading','time','steps','path']:setattr(env,key,state[key])
        label=env.teacher();phase=row['phase'];correct=int(row['student_action']==label)
        totals[phase][0]+=correct;totals[phase][1]+=1
        rows.append(dict(step=row['step'],time=state['time'],phase=phase,expert_action=label,
                         student_action=row['student_action'],correct=correct))
    return totals,rows


def evaluate_job(out_string,strategy,seed,path_string):
    torch.set_num_threads(1);out=Path(out_string);cfg=json.loads((out/'config.json').read_text())
    world=json.loads((out/'world.json').read_text());folder=out/'final'
    if strategy=='Oracle':model=GeometryReferenceProposal();version=-1
    else:model,saved=load_policy(Path(path_string));version=saved['round']
    scenes=json.loads((folder/'scenes.json').read_text());rows=[];labels=[]
    conditions=['clean'] if strategy.startswith('Parent_') else ['clean']+world['ood']
    for condition in conditions:
        for scene in (scenes if condition=='clean' else scenes[:cfg['ood_groups']]):
            reference=strategy=='Oracle'
            metric,trace,_,_,_=collect_episode(model,scene,world,query_expert=reference,expert_only=reference,
                                               beta=0.,condition=condition)
            if not reference:
                assert metric['teacher_queries']==0 and metric['teacher_takeovers']==0
                agreement,annotation=offline_agreement(scene,world,condition,trace)
                for phase,(correct,total) in agreement.items():
                    metric[phase+'_agreement_count']=correct;metric[phase+'_label_count']=total
                labels.extend(dict(strategy=strategy,seed=seed,condition=condition,scene=scene['seed'],**a) for a in annotation)
            row=dict(stage='final_test',strategy=strategy,seed=seed,round=version,scene=scene['seed'],
                     condition=condition,trace_strategy=strategy,**metric)
            rows.append(row)
            save_json(folder/'trajectories'/f'{strategy}_{seed}_{condition}_{scene["seed"]}.json',dict(scene=scene,trajectory=trace))
        save_rows(folder/'parts'/f'{strategy}_{seed}.csv',rows)
        print(f'final {strategy} seed={seed} {condition}: goal={np.mean([r["success"] for r in rows if r["condition"]==condition]):.3f}, collision={np.mean([r["collision"] for r in rows if r["condition"]==condition]):.3f}',flush=True)
    if labels:save_rows(folder/'parts'/f'{strategy}_{seed}_offline_labels.csv',labels)
    return rows


def run(out):
    assert (out/'training_complete.json').is_file(),'Final test is sealed until training and validation selection finish.'
    cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    assert not json.loads((out/'splits.json').read_text())['smoke'],'Smoke never opens the final test set.'
    folder=out/'final';folder.mkdir(exist_ok=False)
    (folder/'parts').mkdir();(folder/'trajectories').mkdir()
    scenes=[make_scene(cfg['test_base_seed']+i,world) for i in range(cfg['test_groups'])]
    save_json(folder/'scenes.json',scenes)
    tasks=[];aliases=[];zero_representatives={}
    for seed in cfg['training_seeds']:
        selected=json.loads((out/f'selected_{seed}.json').read_text())
        names=[n+'_DAgger' for n in cfg['models']]+['BioTrainable_BC_extra','Parent_BioTrainable']
        for name in names:
            if name=='Parent_BioTrainable':
                base='BioTrainable';version=0;path=out/'checkpoints'/f'BioTrainable_DAgger_{seed}_r0.pt'
            else:
                base='BioTrainable' if name.endswith('BC_extra') else name.removesuffix('_DAgger')
                version=selected[name];path=out/'checkpoints'/f'{name}_{seed}_selected.pt'
            identity=(base,seed)
            if version==0 and identity in zero_representatives:
                aliases.append((name,seed,zero_representatives[identity]));continue
            if version==0:zero_representatives[identity]=name
            tasks.append((name,seed,path))
    tasks.append(('Oracle',0,Path('unused')));all_rows=[]
    with ProcessPoolExecutor(max_workers=cfg['evaluation_workers']) as pool:
        jobs=[pool.submit(evaluate_job,str(out),n,s,str(p)) for n,s,p in tasks]
        for job in as_completed(jobs):
            all_rows.extend(job.result());save_rows(out/'episode_metrics.csv',all_rows)
    for name,seed,original in aliases:
        sub=[r for r in all_rows if r['strategy']==original and r['seed']==seed]
        if name.startswith('Parent_'):sub=[r for r in sub if r['condition']=='clean']
        all_rows.extend(dict(r,strategy=name,trace_strategy=original) for r in sub)
    save_rows(out/'episode_metrics.csv',all_rows)
    save_json(out/'final_complete.json',dict(rows=len(all_rows),aliases=aliases,test_groups=cfg['test_groups'],training_changed_after_test=False))
    return all_rows


def timing(out):
    torch.set_num_threads(1);cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    scenes=json.loads((out/'final/scenes.json').read_text())[:2];rows=[];frames=[]
    for strategy in [n+'_DAgger' for n in cfg['models']]+['BioTrainable_BC_extra']:
        model,_=load_policy(out/'checkpoints'/f'{strategy}_41_selected.pt');times=[];encoder=[];policy=[];render=[]
        for scene in scenes:
            env=World(scene,world);front=Frontend();history=[]
            for step in range(world['policy_steps']):
                start=perf_counter();im,mask=env.render();render_ms=(perf_counter()-start)*1000
                tick=perf_counter();rec=front.step(im,world['dt'],mask);encoder_ms=(perf_counter()-tick)*1000
                if rec is None:action=7
                else:
                    rec['context']=env.context()
                    if len(history)==16:history=[]
                    history.append(rec);tick=perf_counter();action=policy_action(model,history)
                    policy_ms=(perf_counter()-tick)*1000;latency_ms=(perf_counter()-start)*1000
                    times.append(latency_ms);encoder.append(encoder_ms);policy.append(policy_ms);render.append(render_ms)
                    frames.append(dict(strategy=strategy,scene=scene['seed'],step=step,
                        latency_ms=latency_ms,render_ms=render_ms,encoder_ms=encoder_ms,policy_ms=policy_ms))
                result=env.step(action)
                if result['success'] or result['collision']:break
        rows.append(dict(strategy=strategy,frames=len(times),scenes=2,seed=41,
            p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
            render_p50_ms=float(np.median(render)),encoder_p50_ms=float(np.median(encoder)),policy_p50_ms=float(np.median(policy))))
    save_rows(out/'latency.csv',rows);save_rows(out/'latency_frames.csv',frames)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--timing',action='store_true');a=p.parse_args()
    if a.timing:timing(ROOT/a.out)
    else:run(ROOT/a.out)
