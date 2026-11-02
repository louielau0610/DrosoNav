"""Four rounds of matched pooled DAgger/BC-extra, validation selection and artifacts."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from research.flynav_v03.features import ROOT
from research.flynav_v03.evaluate import load_network
from research.flynav_v03.world import make_scene
from research.flynav_v03.experiment import save_json
from research.flynav_v03.formal import save_rows
from research.flynav_v03.dagger_collect import collect_episode,combine
from research.flynav_v03.dagger_train import original_bank,prepare,fit,validation_key

MODULE=Path(__file__).resolve().parent


def initialize(out,smoke=False):
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((MODULE/'dagger_config.json').read_text())
    if smoke:
        cfg.update(models=['BioTrainable','UnstructuredSmall'],training_seeds=[41],rounds=2,beta=[.5,0.],
            train_groups=4,groups_per_round=2,validation_groups=2,updates_per_round=32,batch_size=32,seed_workers=1)
    world=json.loads((ROOT/cfg['source']/'config.json').read_text())
    save_json(out/'config.json',cfg);save_json(out/'world.json',world)
    for name in ['dagger_protocol.md','dagger_config.json']:shutil.copy2(MODULE/name,out/name)
    shutil.copytree(MODULE,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
    save_json(out/'splits.json',dict(train=[cfg['train_base_seed']+i for i in range(cfg['train_groups'])],
        validation=[cfg['validation_base_seed']+i for i in range(cfg['validation_groups'])],
        sealed_test=[cfg['test_base_seed']+i for i in range(cfg['test_groups'])],
        initial_expert_groups=120,final_test_used=False,smoke=smoke))
    for name in ['checkpoints','trajectories','data','figures']:(out/name).mkdir()


def append_queries(path,rows):
    if not rows:return
    existed=path.exists()
    with path.open('a',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));
        if not existed:w.writeheader()
        w.writerows(rows)


def checkpoint(out,model,base,strategy,seed,round_number,world,cfg):
    save=dict(model=base,strategy=strategy,seed=seed,round=round_number,config=world,
        dagger_config=cfg,state=model.state_dict())
    torch.save(save,out/'checkpoints'/f'{strategy}_{seed}_r{round_number}.pt')


def initial_pose(cfg,seed,round_number,group,replica=0):
    rng=np.random.default_rng(np.random.SeedSequence([seed,round_number,group,replica,709]))
    return [float(rng.uniform(-cfg['pose_y_range'],cfg['pose_y_range'])),
            float(rng.uniform(-cfg['pose_heading_range'],cfg['pose_heading_range']))]


def validate(out,models,cfg,world,seed,round_number,rows):
    result={}
    for strategy,model in models.items():
        sub=[]
        if round_number==0 and strategy=='BioTrainable_BC_extra':
            sub=[dict(m) for m in result['BioTrainable_DAgger']]
            for group,m in enumerate(sub):
                rows.append(dict(stage='validation',strategy=strategy,seed=seed,round=round_number,
                    scene=cfg['validation_base_seed']+group,validation_reused_from='BioTrainable_DAgger',**m))
            result[strategy]=sub;continue
        for group in range(cfg['validation_groups']):
            scene=make_scene(cfg['validation_base_seed']+group,world)
            m,trace,_,_,_=collect_episode(model,scene,world,beta=0,query_expert=False,
                identity=dict(strategy=strategy,seed=seed,round=round_number,scene_group_id=scene['seed'],rollout_source='validation'))
            sub.append(m);rows.append(dict(stage='validation',strategy=strategy,seed=seed,round=round_number,scene=scene['seed'],validation_reused_from='',**m))
            # Keep representative trajectories, while every validation episode has metrics.
            if group<2:save_json(out/'trajectories'/f'val_{strategy}_{seed}_r{round_number}_{scene["seed"]}.json',dict(scene=scene,trajectory=trace))
        result[strategy]=sub
        print(f'validation seed={seed} round={round_number} {strategy}: goal={np.mean([r["success"] for r in sub]):.3f}, collision={np.mean([r["collision"] for r in sub]):.3f}',flush=True)
    save_rows(out/f'episode_metrics_{seed}.csv',rows)
    return result


def run_seed(out_string,seed):
    out=Path(out_string);torch.set_num_threads(1)
    cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    old=prepare(original_bank(ROOT/cfg['original_data']));models={};bases={};rows=[];curves=[];budgets=[];probes=[]
    for base in cfg['models']:
        strategy=base+'_DAgger';model,_=load_network(ROOT/cfg['source'],base,seed,'policy')
        models[strategy]=model;bases[strategy]=base
    strategy='BioTrainable_BC_extra';models[strategy],_=load_network(ROOT/cfg['source'],'BioTrainable',seed,'policy');bases[strategy]='BioTrainable'
    for name,model in models.items():checkpoint(out,model,bases[name],name,seed,0,world,cfg)
    initial=validate(out,models,cfg,world,seed,0,rows)
    limits={n:sum(x['collision'] for x in r) for n,r in initial.items()}
    best={n:validation_key(r,limits[n]) for n,r in initial.items()};selected={n:0 for n in models}
    da_parts=[];bc_parts=[];total_queries=0;expert_queries=0;total_steps=0;bc_steps=0
    teacher_path=out/f'teacher_queries_{seed}.csv'
    began=perf_counter()
    for round_number in range(1,cfg['rounds']+1):
        start_group=((round_number-1)*cfg['groups_per_round'])%cfg['train_groups']
        groups=[(start_group+i)%cfg['train_groups'] for i in range(cfg['groups_per_round'])]
        new_queries=0;round_steps=0;takeovers=0
        for base in cfg['models']:
            name=base+'_DAgger';model=models[name]
            for group in groups:
                gid=cfg['train_base_seed']+group;scene=make_scene(gid,world)
                identity=dict(episode_id=f'da_{name}_{seed}_r{round_number}_g{gid}',strategy=name,seed=seed,
                    round=round_number,scene_group_id=gid,policy_version=round_number-1,rollout_source='student_mixture' if cfg['beta'][round_number-1] else 'student_only')
                pose=initial_pose(cfg,seed,round_number,gid)
                m,trace,queries,bank,probe=collect_episode(model,scene,world,beta=cfg['beta'][round_number-1],
                    pose=pose,rng_seed=seed+round_number*100000+gid,
                    probe_step=cfg['expert_probe_step'] if group%cfg['expert_probe_group_stride']==0 else None,identity=identity)
                da_parts.append(bank);new_queries+=len(queries);round_steps+=m['environment_steps'];takeovers+=m['teacher_takeovers']
                append_queries(teacher_path,queries)
                np.savez_compressed(out/'data'/f'{identity["episode_id"]}.npz',**bank)
                save_json(out/'trajectories'/f'{identity["episode_id"]}.json',dict(identity=identity,scene=scene,initial_pose=pose,trajectory=trace))
                rows.append(dict(stage='collection',strategy=name,seed=seed,round=round_number,scene=gid,**m))
                if probe is not None:probes.append(dict(strategy=name,seed=seed,round=round_number,scene=gid,**probe))
            print(f'collect seed={seed} round={round_number} {name}, shared_new_labels={new_queries}, elapsed={perf_counter()-began:.1f}s',flush=True)
        total_queries+=new_queries;total_steps+=round_steps
        # Exact additional supervised-label match, using expert-only trajectories.
        remaining=new_queries;replica=0;round_bc_steps=0;round_bc_queries=0
        while remaining:
            group=groups[replica%len(groups)];gid=cfg['train_base_seed']+group;scene=make_scene(gid,world)
            pose=initial_pose(cfg,seed,round_number,gid,replica//len(groups)+1)
            identity=dict(episode_id=f'bc_{seed}_r{round_number}_e{replica}',strategy='BioTrainable_BC_extra',seed=seed,
                round=round_number,scene_group_id=gid,policy_version=round_number-1,rollout_source='expert_only')
            m,trace,queries,bank,_=collect_episode(models['BioTrainable_BC_extra'],scene,world,expert_only=True,
                pose=pose,query_limit=remaining,identity=identity)
            bc_parts.append(bank);remaining-=len(queries);round_bc_queries+=len(queries);round_bc_steps+=m['environment_steps']
            append_queries(teacher_path,queries);np.savez_compressed(out/'data'/f'{identity["episode_id"]}.npz',**bank)
            save_json(out/'trajectories'/f'{identity["episode_id"]}.json',dict(identity=identity,scene=scene,initial_pose=pose,trajectory=trace))
            rows.append(dict(stage='collection',strategy='BioTrainable_BC_extra',seed=seed,round=round_number,scene=gid,**m));replica+=1
        assert round_bc_queries==new_queries
        expert_queries+=round_bc_queries;bc_steps+=round_bc_steps
        da=prepare(combine(da_parts));bc=prepare(combine(bc_parts))
        assert da['loss_valid'].sum()==bc['loss_valid'].sum()==total_queries
        for name,model in models.items():
            metric=fit(model,old,bc if name.endswith('BC_extra') else da,cfg,seed,round_number)
            checkpoint(out,model,bases[name],name,seed,round_number,world,cfg)
            curves.append(dict(strategy=name,seed=seed,round=round_number,new_labels=total_queries,**metric))
        validation=validate(out,models,cfg,world,seed,round_number,rows)
        for name,metrics in validation.items():
            key=validation_key(metrics,limits[name])
            if key is not None and key>best[name]:best[name]=key;selected[name]=round_number
        budgets.append(dict(seed=seed,round=round_number,groups=len(groups),student_episodes=len(groups)*len(cfg['models']),
            student_environment_steps=round_steps,student_shared_queries=new_queries,cumulative_shared_queries=total_queries,
            teacher_takeovers=takeovers,takeover_fraction=takeovers/new_queries,
            bc_extra_episodes=replica,bc_extra_environment_steps=round_bc_steps,bc_extra_queries=round_bc_queries,
            updates_per_model=cfg['updates_per_round'],elapsed_seconds=perf_counter()-began))
        save_rows(out/f'train_curves_{seed}.csv',curves);save_rows(out/f'budgets_{seed}.csv',budgets)
        if probes:save_rows(out/f'expert_recovery_{seed}.csv',probes)
        save_json(out/f'selected_{seed}.json',selected)
        print(f'ROUND COMPLETE seed={seed} round={round_number}, labels={total_queries}, selected={selected}',flush=True)
        da_parts=[{k:v for k,v in da.items() if not k.startswith('_')}]
        bc_parts=[{k:v for k,v in bc.items() if not k.startswith('_')}]
        del da,bc
    for name,r in selected.items():shutil.copy2(out/'checkpoints'/f'{name}_{seed}_r{r}.pt',out/'checkpoints'/f'{name}_{seed}_selected.pt')
    return dict(seed=seed,selected=selected,queries=total_queries,bc_queries=expert_queries,steps=total_steps,bc_steps=bc_steps)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=['init','train'],required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args();out=ROOT/a.out
    if a.stage=='init':initialize(out,a.smoke);return
    cfg=json.loads((out/'config.json').read_text());results=[]
    if cfg['seed_workers']==1:
        for seed in cfg['training_seeds']:results.append(run_seed(str(out),seed))
    else:
        with ProcessPoolExecutor(max_workers=cfg['seed_workers']) as pool:
            jobs=[pool.submit(run_seed,str(out),s) for s in cfg['training_seeds']]
            for job in as_completed(jobs):results.append(job.result())
    save_json(out/'training_complete.json',results)


if __name__=='__main__':main()
