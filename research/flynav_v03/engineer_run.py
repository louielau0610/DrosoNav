"""Engineering training, aggregation and independent closed-loop evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import json
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from research.flynav_v03.features import ROOT
from research.flynav_v03.dynamic_world import DynamicWorld,make_dynamic_scene,CATEGORIES
from research.flynav_v03.world import ACTIONS
from research.flynav_v03.engineer_vision import MotionVision
from research.flynav_v03.engineer_model import EngineeringPolicy,PredictivePolicy,SafetyPolicy
from research.flynav_v03.engineer_candidates import candidate_features

MODULE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist()),encoding='utf-8')

def save_rows(p,data):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

def scenes(base,n,world):
    return [make_dynamic_scene(base+i,world,CATEGORIES[i%6],['easy','medium','hard'][(i//6+i%6)%3]) for i in range(n)]

def initialize(out):
    out.mkdir(exist_ok=False,parents=True)
    cfg=read(MODULE/'engineer_config.json');world=read(MODULE/'config.json')
    write(out/'config.json',cfg);write(out/'world.json',world)
    for name in ['data','checkpoints','logs','trajectories','figures']:(out/name).mkdir()
    write(out/'development.json',scenes(cfg['development_base'],cfg['development_worlds'],world))
    write(out/'confirmation_sealed.json',scenes(cfg['confirmation_base'],cfg['confirmation_worlds'],world))
    (out/'code').mkdir()
    for p in MODULE.glob('engineer_*'):shutil.copy2(p,out/'code'/p.name)
    write(out/'state.json',dict(stage='initialized',confirmation_opened=False))

def teacher_targets(env):
    first=np.tile(np.arange(9),3);second=first.copy();second[9:18]=0
    bearing=np.arctan2(*(env.goal-env.position)[::-1])-env.heading
    bearing=np.arctan2(np.sin(bearing),np.cos(bearing));second[18:]=1 if bearing>.2 else (2 if bearing<-.2 else 0)
    n=27;pos=np.tile(env.position,(n,1));heading=np.full(n,env.heading);motion=np.tile(env.motion,(n,1));clearance=np.full(n,10.);reached=np.zeros(n,bool)
    dt=.05
    for j in range(56):
        t=(j+1)*dt;action=np.where(j*dt<.9,first,second)
        command=np.tile(env.pending,(n,1)) if j<2 else ACTIONS[action]
        motion+=np.clip(command-motion,-dt*np.array([1.5,3.]),dt*np.array([1.5,3.]))
        active=~reached;motion[reached]=0;heading+=motion[:,1]*dt
        nxt=pos+motion[:,0,None]*dt*np.column_stack([np.cos(heading),np.sin(heading)])
        relative=(env.obstacles+env.velocities*(t-dt))[None]-pos[:,None]
        change=(env.velocities*dt)[None]-(nxt-pos)[:,None]
        u=np.clip(-np.sum(relative*change,-1)/np.maximum(np.sum(change*change,-1),1e-12),0,1)
        gap=np.linalg.norm(relative+u[...,None]*change,axis=-1)-env.radii-.15
        gap-=min(.06,.008*t*t)*(np.linalg.norm(env.velocities,axis=1)>0)
        clearance=np.where(active,np.minimum(clearance,gap.min(1)),clearance)
        pos=nxt;reached|=np.linalg.norm(pos-env.goal,axis=1)<.35
    distance=np.linalg.norm(pos-env.goal,axis=1);angle=np.arctan2(env.goal[1]-pos[:,1],env.goal[0]-pos[:,0])-heading
    cost=distance+.35*(1-np.cos(angle))+.035*np.abs(ACTIONS[first,1])+.12*(ACTIONS[first,0]<=0)
    cost=np.where(reached,-2.,cost)+2*np.maximum(.22-clearance,0)+1000*(clearance<.015)
    by_action=cost.reshape(3,9).min(0)
    target=np.clip((by_action-by_action.min())/2,0,5).astype(np.float32)
    return int(first[cost.argmin()]),target,float(clearance.max()>=.015)

def observation(env,vision,previous_action,stopped):
    image,mask=env.render()
    result=vision.step(image,mask,[*env.position,env.heading],env.motion,env.cfg['dt'])
    control=np.r_[env.context(),env.motion/[.7,1.2],env.pending/[.7,1.2],np.eye(9)[previous_action],min(stopped/3,2)].astype(np.float32)
    result['control']=control
    result['candidates']=candidate_features(result['objects'],control)
    return result

def load_model(path):
    saved=torch.load(path,weights_only=False);cls={'predictive-v2':PredictivePolicy,'safety-v3':SafetyPolicy}.get(saved.get('architecture'),EngineeringPolicy);m=cls(saved['name']);m.load_state_dict(saved['state']);m.checkpoint_round=saved['round'];m.eval()
    return m

def rollout(scene,world,model=None,collect=False,beta=0.,rng_seed=41):
    env=DynamicWorld(scene,world);vision=MotionVision();hidden=None;last=7;stopped=0.;trace=[];bank=[];rng=np.random.default_rng(rng_seed)
    for step in range(world['policy_steps']):
        obs=observation(env,vision,last,stopped)
        if collect:expert,target,learn=teacher_targets(env)
        if model is not None:student,hidden=model.act(obs,hidden)
        else:student=expert if collect else 7
        takeover=collect and (model is None or rng.random()<beta)
        action=expert if takeover else student
        before=dict(position=env.position.tolist(),heading=env.heading,motion=env.motion.tolist(),pending=env.pending.tolist(),obstacles=env.obstacles.tolist(),velocities=env.velocities.tolist(),time=env.time)
        if collect:bank.append(dict(visual=obs['visual'],cells=obs['cells'],control=obs['control'],candidates=obs['candidates'],action=expert,cost=target,learn=learn))
        result=env.step(action);last=action;stopped=stopped+world['dt'] if abs(env.motion[0])<.05 else 0.
        trace.append(dict(step=step,before=before,position=env.position.tolist(),heading=env.heading,action=action,student_action=student,expert_action=expert if collect else None,takeover=takeover,flow_coverage=obs['flow_coverage'],**result))
        if result['success'] or result['collision']:break
    metric=dict(scene=scene['seed'],category=scene['category'],difficulty=scene['difficulty'],success=int(result['success']),collision=int(result['collision']),timeout=int(not(result['success'] or result['collision'])),steps=len(trace),stationary_s=sum(abs(t['measured'][0])<.05 for t in trace)*.1,path_m=env.path,terminal_distance=float(np.linalg.norm(env.position-env.goal)),flow_coverage=float(np.mean([t['flow_coverage'] for t in trace])))
    data={k:np.asarray([r[k] for r in bank]) for k in bank[0]} if bank else None
    return metric,trace,data

def collect_job(out_string,scene,round_number,model_path,beta):
    torch.set_num_threads(1)
    import cv2
    cv2.setNumThreads(1)
    out=Path(out_string);model=load_model(model_path) if model_path else None
    metric,trace,data=rollout(scene,read(out/'world.json'),model,True,beta,scene['seed']+round_number)
    np.savez_compressed(out/'data'/f'r{round_number}_{scene["seed"]}.npz',**data)
    write(out/'trajectories'/f'collect_r{round_number}_{scene["seed"]}.json',dict(scene=scene,metric=metric,trajectory=trace))
    return metric

def collect(out,round_number,count,seed):
    cfg=read(out/'config.json');world=read(out/'world.json');base=cfg['train_base']+round_number*1000
    manifest=scenes(base,count,world);write(out/f'train_r{round_number}.json',manifest)
    rows=[];start=perf_counter();beta=cfg['teacher_mix'][min(round_number,2)]
    with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        jobs=[]
        for i,s in enumerate(manifest):
            path=None if round_number==0 else str(out/'checkpoints'/f'{cfg["models"][i%2]}_{seed}_selected.pt')
            jobs.append(pool.submit(collect_job,str(out),s,round_number,path,beta))
        for job in as_completed(jobs):
            rows.append(job.result())
            if len(rows)%12==0:print('COLLECT',round_number,len(rows),count,'seconds',round(perf_counter()-start,1),flush=True)
    save_rows(out/f'collection_r{round_number}.csv',rows)
    print('COLLECTION DONE',round_number,'labels',sum(r['steps'] for r in rows),flush=True)

def dataset(out,round_number):
    result=[]
    for r in range(round_number+1):
        for p in sorted((out/'data').glob(f'r{r}_*.npz')):
            with np.load(p) as d:result.append({k:d[k].copy() for k in d.files})
    return result

def train(out,round_number,updates,seeds):
    cfg=read(out/'config.json');data=dataset(out,max(round_number,cfg.get('dataset_round',round_number)));safety=cfg.get('architecture')=='safety-v3';predictive=cfg.get('architecture') in ['predictive-v2','safety-v3'];keys=['visual','cells','control']+(['candidates'] if predictive else []);start=perf_counter()
    # Frame classes are balanced only in half of draws; episode-uniform draws retain cruising.
    action_pool=[[(i,int(t)) for i,d in enumerate(data) for t in np.flatnonzero(d['action']==a)] for a in range(9)]
    active=[a for a,p in enumerate(action_pool) if p]
    class_weights=np.array([min(len(action_pool[a]),sum(len(d['action']) for d in data)/8) for a in active],float)
    class_weights/=class_weights.sum()
    for seed in seeds:
        for name in cfg['models']:
            torch.manual_seed(seed);rng=np.random.default_rng(seed+round_number*100)
            model=(SafetyPolicy if safety else (PredictivePolicy if predictive else EngineeringPolicy))(name)
            if round_number:model.load_state_dict(torch.load(out/'checkpoints'/f'{name}_{seed}_r{round_number-1}.pt',weights_only=False)['state'])
            optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.0001)
            initial={k:v.detach().clone() for k,v in model.named_parameters()};log=[]
            for u in range(updates):
                chosen=[]
                for j in range(cfg['batch']):
                    if j%2:
                        action=int(rng.choice(active,p=class_weights)) if cfg.get('sampler_revision',1)>=2 else int(rng.choice(active))
                        pool=action_pool[action];i,t=pool[int(rng.integers(len(pool)))]
                    else:i=int(rng.integers(len(data)));t=int(rng.integers(len(data[i]['action'])))
                    chosen.append((i,t))
                # Burn in 12 steps; never cross episode boundaries or expose future to target.
                length=cfg['sequence_length'];xs={k:[] for k in keys};ys=[];cs=[];vs=[]
                for i,t in chosen:
                    begin=max(0,t-length+1);indices=np.arange(begin,t+1);pad=length-len(indices)
                    for k in keys:xs[k].append(np.pad(data[i][k][indices],[(pad,0)]+[(0,0)]*(data[i][k].ndim-1),mode='edge'))
                    ys.append(int(data[i]['action'][t]));cs.append(data[i]['cost'][t]);vs.append(data[i]['learn'][t])
                x=[torch.from_numpy(np.array(xs[k],np.float32)) for k in keys];y=torch.tensor(ys);c=torch.tensor(np.array(cs));v=torch.tensor(vs)
                logits,pred,_=model(*x[:3],candidates=x[3][:,-1:]) if predictive else model(*x);logits=logits[:,-1];pred=pred[:,-1]
                if safety:
                    f=x[3][:,-1];margin=cfg.get('visual_safety_margin',.22)
                    risk_target=(f[...,0]<margin).float()
                    goal_initial=x[2][:,-1,2,None]*5
                    progress=torch.where(f[...,9]>.5,-2-goal_initial,3*f[...,4]+.35*f[...,5]+.035*f[...,7]+.12*f[...,8])
                    progress=progress+2*F.relu(.30-f[...,0])+20*F.relu(margin-f[...,0])
                    target=progress+100*risk_target
                    y=target.reshape(-1,3,9).min(1).values.argmin(-1)
                    ce=F.cross_entropy(logits,y,reduction='none')
                    risk_loss=F.binary_cross_entropy_with_logits(model.training_risk[:,-1],risk_target)
                    progress_loss=F.smooth_l1_loss(model.training_progress[:,-1],progress)
                    loss=2*risk_loss+progress_loss+.05*ce.mean()
                else:
                    soft=torch.softmax(-c*3,dim=-1)
                    ce=F.cross_entropy(logits,y,reduction='none');kl=-(soft*F.log_softmax(logits,dim=-1)).sum(-1)
                    loss=((.7*ce+.3*kl)*(.2+.8*v)).mean()+.15*F.smooth_l1_loss(pred,c)
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
                log.append(dict(model=name,seed=seed,round=round_number,update=u+1,loss=float(loss.detach()),ce=float(ce.mean().detach()),accuracy=float((logits.argmax(-1)==y).float().mean())))
                if (u+1)%200==0:print('TRAIN',name,seed,round_number,u+1,'loss',round(np.mean([z['loss'] for z in log[-100:]]),3),'seconds',round(perf_counter()-start,1),flush=True)
            delta=sum((v.detach()-initial[k]).square().sum().item() for k,v in model.named_parameters())**.5
            path=out/'checkpoints'/f'{name}_{seed}_r{round_number}.pt'
            torch.save(dict(name=name,seed=seed,round=round_number,architecture=cfg.get('architecture'),state=model.state_dict(),config=cfg,updates=updates,parameter_delta=delta),path)
            save_rows(out/'logs'/f'train_{name}_{seed}_r{round_number}.csv',log)
            print('TRAIN SAVED',path.name,'parameters',sum(p.numel() for p in model.parameters() if p.requires_grad),'delta',round(delta,3),flush=True)

def eval_job(out_string,name,seed,round_number,split,count):
    torch.set_num_threads(1)
    import cv2
    cv2.setNumThreads(1)
    out=Path(out_string);world=read(out/'world.json')
    manifest=read(out/('development.json' if split=='dev' else 'confirmation_sealed.json'))[:count]
    if name.startswith('Old'):
        from research.flynav_v03.dagger_evaluate import load_policy
        from research.flynav_v03.dynamic_run import rollout as old_rollout
        model=load_policy(ROOT/'results/flynav_v03_dynamic_dagger_20261030_02/checkpoints'/f'{name[3:]}_Curriculum_{seed}_r0.pt')[0]
    else:model=load_model(out/'checkpoints'/(f'{name}_{seed}_'+(f'r{round_number}.pt' if split=='dev' else 'selected.pt')))
    result=[]
    for scene in manifest:
        if name.startswith('Old'):
            m,trace=old_rollout(model,scene,world);m.update(scene=scene['seed'],category=scene['category'],difficulty=scene['difficulty']);m['steps']=m['environment_steps'];m['terminal_distance']=m['terminal_goal_distance']
        else:m,trace,_=rollout(scene,world,model)
        actual_round=0 if name.startswith('Old') else model.checkpoint_round
        m.update(model=name,seed=seed,round=actual_round,split=split);result.append(m)
        write(out/'trajectories'/f'{split}_{name}_{seed}_r{round_number}_{scene["seed"]}.json',dict(scene=scene,metric=m,trajectory=trace))
    save_rows(out/f'{split}_{name}_{seed}_r{round_number}.csv',result)
    means={k:float(np.mean([m[k] for m in result])) for k in ['success','collision','timeout','stationary_s']}
    print('EVAL',name,seed,round_number,split,means,flush=True)
    return dict(model=name,seed=seed,round=round_number,worlds=len(result),**means)

def evaluate(out,round_number,split,count,seeds,old,model_names=None,workers=None):
    begin=perf_counter();cfg=read(out/'config.json');names=model_names or cfg['models']+(['OldBioTrainable','OldUnstructuredSmall'] if old else [])
    if split=='test':
        assert (out/'selection_frozen.json').exists()
        write(out/'confirmation_opened.json',dict(selected=read(out/'selection_frozen.json'),count=count))
        write(out/'state.json',dict(stage='confirmation_running',confirmation_opened=True))
    results=[]
    with ProcessPoolExecutor(max_workers=workers or cfg['workers']) as pool:
        jobs=[pool.submit(eval_job,str(out),name,seed,round_number,split,count) for name in names for seed in seeds]
        for job in as_completed(jobs):results.append(job.result())
    suffix='-'.join(map(str,seeds))
    write(out/f'{split}_summary_r{round_number}_s{suffix}.json',results)
    if split=='test':
        total_steps=0
        for name in names:
            for seed in seeds:
                with (out/f'test_{name}_{seed}_r{round_number}.csv').open(encoding='utf-8-sig') as f:
                    total_steps+=sum(int(r['steps']) for r in csv.DictReader(f))
        write(out/'confirmation_execution.json',dict(actual_episodes=sum(r['worlds'] for r in results),environment_steps=total_steps,elapsed_seconds=perf_counter()-begin,student_online_teacher_queries=0,student_teacher_takeovers=0,model_groups=len(results)))
    if split=='dev':
        for x in results:
            if x['model'].startswith('Old'):continue
            score=x['success']-2*x['collision']-.5*x['timeout']-.002*x['stationary_s']
            sel=out/'checkpoints'/f'{x["model"]}_{x["seed"]}_selection.json'
            previous=read(sel) if sel.exists() else None
            if previous is None or score>previous['score']:
                write(sel,dict(**x,score=score));shutil.copy2(out/'checkpoints'/f'{x["model"]}_{x["seed"]}_r{round_number}.pt',out/'checkpoints'/f'{x["model"]}_{x["seed"]}_selected.pt')

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['init','collect','train','dev','freeze','test']);p.add_argument('--out',required=True);p.add_argument('--round',type=int,default=0);p.add_argument('--count',type=int,default=60);p.add_argument('--updates',type=int,default=1800);p.add_argument('--seeds',type=int,nargs='+',default=[41]);p.add_argument('--old',action='store_true');p.add_argument('--models',nargs='+');p.add_argument('--workers',type=int);a=p.parse_args()
    torch.set_num_threads(1);out=ROOT/a.out
    if a.stage=='init':initialize(out)
    elif a.stage=='collect':collect(out,a.round,a.count,a.seeds[0])
    elif a.stage=='train':train(out,a.round,a.updates,a.seeds)
    elif a.stage=='freeze':
        cfg=read(out/'config.json');write(out/'selection_frozen.json',[read(out/'checkpoints'/f'{name}_{seed}_selection.json') for name in cfg['models'] for seed in a.seeds])
        for f in MODULE.glob('engineer_*'):shutil.copy2(f,out/'code'/f.name)
    else:evaluate(out,a.round,a.stage,a.count,a.seeds,a.old,a.models,a.workers)

if __name__=='__main__':main()
