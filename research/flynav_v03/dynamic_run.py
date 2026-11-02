"""Registered dynamic DAgger: generator gate, fixed collection budgets, shared pools."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from research.flynav_v03.features import ROOT, Frontend
from research.flynav_v03.world import World
from research.flynav_v03.dynamic_world import DynamicWorld, CATEGORIES, make_dynamic_scene
from research.flynav_v03.dagger_collect import KEYS, pack, combine, policy_action
from research.flynav_v03.dagger_train import original_bank, prepare, sample_batch, validation_key
from research.flynav_v03.dagger_evaluate import load_policy
from research.flynav_v03.experiment import save_json
from research.flynav_v03.formal import save_rows

MODULE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def initialize(out):
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(version='dynamic-dagger-01', models=['BioTrainable','UnstructuredSmall','BioScrambled','MOMENT'],
        arms=['Mixed','Curriculum','Static'], training_seeds=[41,42,43], rounds=4,
        source='results/flynav_v03_dagger_20261029_01', original_data='results/flynav_v03_20261029_02/policy_features.npz',
        train_base=703029, validation_base=713029, test_base=723029, motion_base=733029, gate_base=743029,
        train_groups=120, validation_groups=24, test_groups=180, ood_groups=6, motion_pairs=12,
        steps_per_world_round=128, labels_per_world_round=96, updates_per_round=512, batch_size=64,
        learning_rate=.001, weight_decay=.001, old_data_mass=.25, startup_mass_within_source=.5,
        beta=[.5,.25,.1,0.], bootstrap_replicates=1000, seed_workers=2, evaluation_workers=4,
        teacher_gate_success=.6, teacher_gate_collision=.1, teacher_gate_type_success=.4,
        curriculum_counts=[[18,4,4,2,1,1],[14,5,5,2,2,2],[10,6,6,3,3,2],[9,6,6,3,3,3]],
        mixed_counts=[9,6,6,3,3,3], checkpoint_rule='own-r0 collision ceiling; max success; ties collision timeout parking; r0 eligible',
        source_sampling='unchanged Standard .25 old/.75 new; .5 first-ready within each source',
        same_pool_shuffled=False, interpretation='whole curriculum package, not order-only causal effect')
    world=read(MODULE/'config.json')
    save_json(out/'config.json',cfg);save_json(out/'world.json',world)
    for name in ['data','checkpoints','trajectories','figures','parts','logs']:(out/name).mkdir()
    train={}
    for arm in cfg['arms']:
        rounds=[]
        for r in range(4):
            counts=([30,0,0,0,0,0] if arm=='Static' else (cfg['mixed_counts'] if arm=='Mixed' else cfg['curriculum_counts'][r]))
            types=[c for c,n in zip(CATEGORIES,counts) for _ in range(n)]
            rng=np.random.default_rng(803029+r);rng.shuffle(types)
            scenes=[]
            for j,kind in enumerate(types):
                difficulty=['easy','medium','hard'][j%3] if arm=='Mixed' else (['easy','easy','medium','hard'][r] if arm=='Curriculum' else 'medium')
                if arm=='Curriculum' and r==1: difficulty='easy' if j%2 else 'medium'
                if arm=='Curriculum' and r==3: difficulty='medium' if j%2 else 'hard'
                scenes.append(make_dynamic_scene(cfg['train_base']+30*r+j,world,kind,difficulty))
            rounds.append(scenes)
        train[arm]=rounds
    validation=[make_dynamic_scene(cfg['validation_base']+i,world,CATEGORIES[i%6],['easy','medium','hard'][(i//6)%3]) for i in range(24)]
    gate=[make_dynamic_scene(cfg['gate_base']+i,world,CATEGORIES[i%6],['easy','medium','hard'][(i//6)%3]) for i in range(36)]
    save_json(out/'training_scenes.json',train);save_json(out/'validation_scenes.json',validation);save_json(out/'gate_scenes.json',gate)
    save_json(out/'environment.json',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,device='cpu',threads=1))
    shutil.copy2(ROOT.parents[1]/'FLYNAV_V03_RECOVERY_A_REPORT_20261030.md',out/'prior_recovery_summary.md')
    for name in ['dynamic_world.py','dynamic_run.py']:shutil.copy2(MODULE/name,out/name)
    print('INITIALIZED',out,flush=True)


def snapshot(env):
    return dict(position=env.position.tolist(),heading=float(env.heading),motion=env.motion.tolist(),pending=env.pending.tolist(),
        obstacles=env.obstacles.tolist(),obstacle_velocities=env.velocities.tolist(),time=float(env.time),steps=env.steps,path=float(env.path))


def gate(out):
    cfg=read(out/'config.json');world=read(out/'world.json');rows=[]
    for split,scenes in [('gate',read(out/'gate_scenes.json')),('validation',read(out/'validation_scenes.json'))]:
        for teacher in ['legacy','predictive']:
            for scene in scenes:
                env=DynamicWorld(scene,world);trace=[];actions=np.zeros(9,int);result=env.step(7)
                for _ in range(1,world['policy_steps']):
                    before=snapshot(env)
                    if teacher=='legacy':action=World.teacher(env);diagnostic={}
                    else:action,diagnostic=env.teacher(diagnostics=True)
                    result=env.step(action);actions[action]+=1
                    trace.append(dict(before=before,queued_action=action,**diagnostic,**result,after=snapshot(env)))
                    if result['success'] or result['collision']:break
                row=dict(split=split,teacher=teacher,scene=scene['seed'],category=scene['category'],difficulty=scene['difficulty'],
                    success=int(result['success']),collision=int(result['collision']),timeout=int(not result['success'] and not result['collision']),
                    duration_s=env.time,teacher_queries=len(trace),stationary_s=sum(abs(t['measured'][0])<.05 for t in trace)*world['dt'])
                row.update({f'action_{i}':int(n) for i,n in enumerate(actions)});rows.append(row)
                save_json(out/'trajectories'/f'gate_{split}_{teacher}_{scene["seed"]}.json',dict(scene=scene,trajectory=trace))
            sub=[r for r in rows if r['split']==split and r['teacher']==teacher]
            print('GATE',split,teacher,'success',np.mean([r['success'] for r in sub]),'collision',np.mean([r['collision'] for r in sub]),flush=True)
    save_rows(out/'teacher_gate.csv',rows)
    predictive=[r for r in rows if r['teacher']=='predictive']
    rates={c:float(np.mean([r['success'] for r in predictive if r['category']==c])) for c in CATEGORIES}
    passed=(np.mean([r['success'] for r in predictive])>=cfg['teacher_gate_success'] and np.mean([r['collision'] for r in predictive])<=cfg['teacher_gate_collision'] and min(rates.values())>=cfg['teacher_gate_type_success'])
    save_json(out/'teacher_gate_decision.json',dict(passed=bool(passed),type_success=rates,success=float(np.mean([r['success'] for r in predictive])),collision=float(np.mean([r['collision'] for r in predictive])),test_opened=False))
    print('GATE DECISION',passed,rates,flush=True)


def freeze(out):
    assert read(out/'teacher_gate_decision.json')['passed'], 'Teacher gate failed: do not start students.'
    assert not (out/'frozen.json').exists()
    cfg=read(out/'config.json');world=read(out/'world.json')
    scenes=[make_dynamic_scene(cfg['test_base']+i,world,CATEGORIES[i%6],['easy','medium','hard'][(i//6)%3]) for i in range(cfg['test_groups'])]
    save_json(out/'sealed_test_scenes.json',scenes)
    pairs=[]
    for i in range(cfg['motion_pairs']):
        scene=make_dynamic_scene(cfg['motion_base']+i,world,'crossing','medium')
        anchor=np.array([1.8+.12*(i%4), (-1 if i%2 else 1)*(.9+.06*(i%3))])
        for variant in ['toward','away']:
            s=json.loads(json.dumps(scene));speed=.3+.02*(i%4)
            sign=-np.sign(anchor[1])*(1 if variant=='toward' else -1)
            v=np.array([0.,sign*speed]);s['positions'][0]=(anchor-v).tolist();s['velocity'][0]=v.tolist()
            s['motion'].update(speed=[speed]+[0.]*(len(s['radii'])-1),angle=[float(np.arctan2(v[1],v[0]))]+[0.]*(len(s['radii'])-1),
                amplitude=[0.]*len(s['radii']),frequency=[0.]*len(s['radii']),speed_modulation=[0.]*len(s['radii']))
            s['pair_variant']=variant;s['anchor']=anchor.tolist();pairs.append(s)
    save_json(out/'sealed_motion_scenes.json',pairs)
    shutil.copy2(MODULE/'dynamic_protocol.md',out/'dynamic_protocol.md')
    shutil.copytree(MODULE,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'research/flynav_v01',out/'inherited_code',ignore=shutil.ignore_patterns('__pycache__'))
    save_json(out/'frozen.json',dict(test_opened=False,gate_passed=True,train_worlds=120,validation_worlds=24,test_worlds=180,motion_worlds=12,
        environment_steps_per_arm_seed=15360,queries_per_arm_seed=11520,updates_per_model=2048,new_test_selection=False))
    print('PROTOCOL FROZEN; sealed tests not evaluated.',flush=True)


def collect_block(model,scene,world,steps,labels,beta,rng_seed,identity):
    """Exact physical-step/query budget; terminal reset never continues a dead episode."""
    rng=np.random.default_rng(rng_seed);env=DynamicWorld(scene,world);front=Frontend();history=[]
    blocks=[];records=[];targets=[];trace=[];queries=[];episode=0;takeovers=0
    def close():
        if records:blocks.append(pack(records,targets))
    for budget_step in range(steps):
        image,mask=env.render();rec=front.step(image,world['dt'],mask);expert=None;student=7;takeover=False
        if rec is not None:
            rec['context']=env.context()
            if len(history)==16:history=[]
            history.append(rec);student=policy_action(model,history)
            if len(queries)<labels:
                expert=env.teacher();takeover=bool(rng.random()<beta)
                records.append({k:rec[k] for k in KEYS});targets.append(expert)
        before=snapshot(env);action=expert if takeover else student;result=env.step(action);takeovers+=takeover
        trace.append(dict(budget_step=budget_step,episode=episode,student_action=student,expert_action=expert,
            queued_action=action,teacher_takeover=takeover,ready=rec is not None,before=before,after=snapshot(env),**result))
        if expert is not None:queries.append(dict(identity,episode=episode,frame=before['steps'],budget_step=budget_step,
            observation_time=before['time'],expert_action=expert,student_action=student,queued_action=action,
            executed_v=result['executed'][0],executed_w=result['executed'][1],teacher_takeover=int(takeover)))
        if result['collision'] or result['success']:
            close();records=[];targets=[];episode+=1;env=DynamicWorld(scene,world);front.reset();history=[]
    close()
    assert len(queries)==labels, 'Insufficient valid states within fixed interaction cap; no silent budget mismatch.'
    return combine(blocks),trace,queries,dict(environment_steps=steps,teacher_queries=len(queries),teacher_takeovers=takeovers,episodes=episode+1)


def rollout(model,scene,world,condition='clean',oracle=False,motion_history=False,no_motion=False,timing=False):
    env=DynamicWorld(scene,world,condition);front=Frontend();history=[];trace=[];latencies=[]
    if motion_history:
        for _ in range(10):
            image,mask=env.render();rec=front.step(image,world['dt'],mask)
            if rec is not None:
                rec['context']=env.context()
                if no_motion:rec=without_motion(rec)
                history.append(rec)
            env.step(7)
    initial_distance=float(np.linalg.norm(env.goal-env.position));start_time=env.time;stationary=0.;necessary=0.;unnecessary=0.;recover=False;near_turn=False
    minimum=10.;first_response=None;first_risk=None;first_future_cross=None;first_preemptive_turn=None
    for _ in range(env.steps,world['policy_steps']):
        tick=perf_counter();image,mask=env.render();rec=front.step(image,world['dt'],mask)
        if rec is not None:
            rec['context']=env.context()
            if no_motion:rec=without_motion(rec)
            if len(history)==16:history=[]
            history.append(rec)
            action=env.teacher() if oracle else policy_action(model,history)
        else:action=7
        elapsed=(perf_counter()-tick)*1000
        if rec is not None:latencies.append(elapsed)
        # Privileged diagnostics are computed after choosing the action and never enter the network.
        gap=float((np.linalg.norm(env.obstacles-env.position,axis=1)-env.radii-world['robot_radius']).min())
        relative=env.obstacles-env.position
        t=np.linspace(0,2,21);robot_path=env.position+env.motion[0]*t[:,None]*np.array([np.cos(env.heading),np.sin(env.heading)])
        obstacles=env.obstacles[None]+t[:,None,None]*env.velocities[None]
        future_gap=np.linalg.norm(obstacles-robot_path[:,None],axis=-1)-env.radii-world['robot_radius']
        risk=bool(future_gap.min()<.1)
        if risk and first_risk is None:first_risk=env.time
        if first_risk is not None and first_response is None and (action in [1,2,3,4,5,6,7,8]):first_response=env.time
        # Current straight corridor occupied later by a moving obstacle, but currently clear.
        moving=np.linalg.norm(env.velocities,axis=1)>.01
        forward=np.array([np.cos(env.heading),np.sin(env.heading)]);right=np.array([-forward[1],forward[0]])
        lateral=np.abs(relative@right)-env.radii-world['robot_radius'];longitudinal=relative@forward
        currently_clear=bool(np.all((lateral[moving]>.12)|(longitudinal[moving]<0)))
        future_block=bool(np.any((np.abs((obstacles-env.position)@right)-env.radii-world['robot_radius']<0)&moving[None]&(((obstacles-env.position)@forward)>0)))
        if currently_clear and future_block:
            if first_future_cross is None:first_future_cross=env.time
            if first_preemptive_turn is None and action in [1,2,3,4] and gap>.35:first_preemptive_turn=env.time
        before=snapshot(env);physics_start=perf_counter();result=env.step(action);physics_ms=(perf_counter()-physics_start)*1000
        minimum=min(minimum,result['minimum_swept_gap']);slow=abs(env.motion[0])<.05
        stationary+=slow*world['dt'];necessary+=(slow and risk)*world['dt'];unnecessary+=(slow and not risk)*world['dt']
        bearing=np.arctan2(*(env.goal-env.position)[::-1])-env.heading;bearing=np.arctan2(np.sin(bearing),np.cos(bearing))
        near_turn |= gap<.45 and abs(env.motion[1])>.2
        recover |= near_turn and gap>.65 and abs(bearing)<.35 and env.motion[0]>.25
        trace.append(dict(before=before,after=snapshot(env),queued_action=action,ready=rec is not None,flow_coverage=float(rec['valid'].mean()) if rec is not None else 0.,
            risk_constant_velocity_2s=risk,current_moving_corridor_clear=currently_clear,future_moving_corridor_block=future_block,
            latency_ms=elapsed,physics_ms=physics_ms,**result))
        if result['collision'] or result['success']:break
    duration=env.time-start_time
    metric=dict(success=int(result['success']),collision=int(result['collision']),timeout=int(not result['success'] and not result['collision']),
        environment_steps=len(trace),duration_s=duration,stationary_s=stationary,necessary_wait_proxy_s=necessary,unnecessary_wait_proxy_s=unnecessary,
        mean_speed=env.path/max(duration,1e-9),path_m=env.path,goal_region_path_efficiency_lower_bound=(max(0,initial_distance-world['goal_tolerance'])/max(env.path,1e-9) if result['success'] else 0),
        minimum_swept_gap=minimum,terminal_goal_distance=float(np.linalg.norm(env.goal-env.position)),recovered_direction=int(recover),
        response_latency_s=None if first_response is None else first_response-first_risk,preemptive_turn_proxy=int(first_preemptive_turn is not None),
        first_preemptive_turn_s=first_preemptive_turn,first_future_cross_s=first_future_cross,teacher_queries=sum(r['ready'] for r in trace) if oracle else 0,teacher_takeovers=0,
        flow_coverage=float(np.mean([r['flow_coverage'] for r in trace])),collision_count=int(result['collision']),
        p50_ms=float(np.median(latencies)),p95_ms=float(np.quantile(latencies,.95)),physics_p50_ms=float(np.median([r['physics_ms'] for r in trace])))
    return metric,trace


def without_motion(rec):
    keep=['image','context','valid','local_valid','column_coverage']
    return {k:v if k in keep else np.zeros_like(v) for k,v in rec.items()}


def validation(out,model,world,scenes,strategy,seed,phase,rows):
    sub=[]
    for scene in scenes:
        m,_=rollout(model,scene,world);sub.append(m);rows.append(dict(strategy=strategy,seed=seed,round=phase,scene=scene['seed'],category=scene['category'],**m))
    print('VAL',strategy,seed,phase,'success',np.mean([m['success'] for m in sub]),'collision',np.mean([m['collision'] for m in sub]),flush=True)
    return sub


def train_arm_seed(out_string,arm,seed):
    out=Path(out_string);torch.set_num_threads(1);torch.manual_seed(seed);cfg=read(out/'config.json');world=read(out/'world.json')
    scenes=read(out/'training_scenes.json')[arm];val_scenes=read(out/'validation_scenes.json');old=prepare(original_bank(ROOT/cfg['original_data']))
    models={b:load_policy(ROOT/cfg['source']/'checkpoints'/f'{b}_DAgger_{seed}_r0.pt')[0] for b in cfg['models']}
    curves=[];val=[];budgets=[];steps_log=[];parts=[];best={};selected={};limits={};begin=perf_counter()
    def save(base,phase):
        torch.save(dict(model=base,strategy=base+'_'+arm,seed=seed,round=phase,config=world,dynamic_config=cfg,state=models[base].state_dict()),out/'checkpoints'/f'{base}_{arm}_{seed}_r{phase}.pt')
    for base,model in models.items():
        model.risk_head.requires_grad_(False);save(base,0)
        initial=validation(out,model,world,val_scenes,base+'_'+arm,seed,0,val)
        limits[base]=sum(r['collision'] for r in initial);best[base]=validation_key(initial,limits[base]);selected[base]=0
    for r in range(4):
        round_steps=0;round_queries=0;takeovers=0;collection=[]
        for j,scene in enumerate(scenes[r]):
            base=cfg['models'][(j+r)%len(cfg['models'])]
            identity=dict(arm=arm,training_seed=seed,round=r+1,base=base,scene=scene['seed'],category=scene['category'],difficulty=scene['difficulty'],policy_version=r)
            bank,trace,queries,cost=collect_block(models[base],scene,world,cfg['steps_per_world_round'],cfg['labels_per_world_round'],cfg['beta'][r],seed+r*100000+scene['seed'],identity)
            parts.append(bank);round_steps+=cost['environment_steps'];round_queries+=cost['teacher_queries'];takeovers+=cost['teacher_takeovers']
            name=f'{arm}_{seed}_r{r+1}_{scene["seed"]}'
            np.savez_compressed(out/'data'/f'{name}.npz',**bank)
            save_json(out/'trajectories'/f'collect_{name}.json',dict(identity=identity,scene=scene,trajectory=trace))
            save_rows(out/'data'/f'queries_{name}.csv',queries);collection.append(dict(identity,**cost))
        new=prepare(combine(parts));parts=[{k:v for k,v in new.items() if not k.startswith('_')}]
        assert round_steps==3840 and round_queries==2880
        budgets.append(dict(arm=arm,seed=seed,round=r+1,environment_steps=round_steps,teacher_queries=round_queries,teacher_takeovers=takeovers,cumulative_labels=int(new['loss_valid'].sum()),updates_per_model=512))
        save_rows(out/f'collection_{arm}_{seed}_r{r+1}.csv',collection)
        for base,model in models.items():
            model.train();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            rng=np.random.default_rng(seed+(r+1)*1000);losses=[];tick=perf_counter()
            before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
            for u in range(512):
                x,y,t=sample_batch(old,new,rng,64,.25,.5);logits=model(x)['action'][torch.arange(len(t)),t]
                loss=F.cross_entropy(logits,y);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
                steps_log.append(dict(strategy=base+'_'+arm,seed=seed,update=r*512+u+1,loss=loss.item()))
            model.eval();save(base,r+1)
            curves.append(dict(strategy=base+'_'+arm,seed=seed,round=r+1,updates=(r+1)*512,loss=float(np.mean(losses)),fit_seconds=perf_counter()-tick,
                cumulative_queries=(r+1)*2880,cumulative_steps=(r+1)*3840,parameter_delta_norm=sum((p-before[n]).square().sum().item() for n,p in model.named_parameters() if n in before)**.5,**model.counts()))
            sub=validation(out,model,world,val_scenes,base+'_'+arm,seed,r+1,val);key=validation_key(sub,limits[base])
            if key is not None and key>best[base]:best[base]=key;selected[base]=r+1
        save_rows(out/f'validation_{arm}_{seed}.csv',val);save_rows(out/f'train_curves_{arm}_{seed}.csv',curves)
        save_rows(out/f'train_steps_{arm}_{seed}.csv',steps_log);save_rows(out/f'budgets_{arm}_{seed}.csv',budgets);save_json(out/f'selected_{arm}_{seed}.json',selected)
        print('ROUND DONE',arm,seed,r+1,'selected',selected,'seconds',perf_counter()-begin,flush=True)
    for base,phase in selected.items():shutil.copy2(out/'checkpoints'/f'{base}_{arm}_{seed}_r{phase}.pt',out/'checkpoints'/f'{base}_{arm}_{seed}_selected.pt')
    result=dict(arm=arm,seed=seed,selected=selected,seconds=perf_counter()-begin,steps=15360,queries=11520,updates_per_model=2048)
    save_json(out/f'trained_{arm}_{seed}.json',result);return result


def train(out):
    assert (out/'frozen.json').exists();cfg=read(out/'config.json');results=[]
    with ProcessPoolExecutor(max_workers=cfg['seed_workers']) as pool:
        jobs=[pool.submit(train_arm_seed,str(out),a,s) for a in cfg['arms'] for s in cfg['training_seeds']]
        for j in as_completed(jobs):results.append(j.result())
    save_json(out/'training_complete.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=['init','gate','freeze','train'],required=True);a=p.parse_args()
    globals()[{'init':'initialize'}.get(a.stage,a.stage)](ROOT/a.out)
