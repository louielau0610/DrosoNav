"""Frozen first-batch orchestration: image conditioning, local learning and controls."""
import argparse
import copy
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter
import numpy as np
from research.flynav_v03.features import ROOT,Frontend
from research.flynav_v03.world import World,make_scene
from research.flynav_v03.dopamine import DopamineMemory,observation_vector,replay_controls
from research.flynav_v03.dopamine_run import rollout,dump

MODULE=Path(__file__).resolve().parent
ARMS=['paired','frozen','no_dopamine','time_shifted','no_eligibility']


def save_rows(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def initialize(out):
    out.mkdir(parents=True,exist_ok=False)
    for name in ['dopamine_config.json','config.json','formal_protocol.md']:
        shutil.copy2(MODULE/name,out/name)
    shutil.copytree(MODULE,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['models','train','test','conditioning']:(out/name).mkdir()


def cue_vector(scene,world):
    env=World(scene,world);front=Frontend();record=None
    for _ in range(9):
        image,valid=env.render();record=front.step(image,world['dt'],valid);env.step(0)
    return observation_vector(record,env.context()),image,float(record['valid'].mean())


def conditioning(out,config,world,arms=None):
    rows=[];images=[];scene_rows=[]
    for pair in range(12):
        scenes=[make_scene(world['scene_seed']+2*pair+i,world) for i in range(2)]
        cues=[cue_vector(s,world) for s in scenes]
        scene_rows.append(dict(pair=pair,scenes=scenes,target=pair%2))
        images.extend([x[1] for x in cues])
        for seed in config['training_seeds']:
            source=DopamineMemory(config,seed)
            codes=[source.encode(v[0])[0] for v in cues]
            target=pair%2;other=1-target
            overlap=float(np.minimum(codes[0],codes[1]).sum()/np.maximum(codes[0],codes[1]).sum())
            for arm in (ARMS+['backward'] if arms is None else arms):
                cfg=dict(config)
                if arm=='no_eligibility':cfg['eligibility_seconds']=1e-9
                model=DopamineMemory(cfg,seed)
                # CS+ precedes US; terminal US interval has no new KC coactivity.
                pre=np.zeros((30,config['kc_units']));pre[3:9]=codes[target]
                dopamine=np.zeros((30,2));dopamine[9:11]=1
                if arm=='backward':
                    dopamine[:]=0;dopamine[:2]=1
                if arm=='time_shifted':dopamine=np.roll(dopamine,15,axis=0)
                if arm=='no_dopamine':dopamine[:]=0
                for k,d in zip(pre,dopamine):
                    model.trace(k,np.ones(2),world['dt']);model.update(d,world['dt'],arm!='frozen')
                values=model.readout(np.array([codes[target],codes[other]])).mean(1)
                rows.append(dict(pair=pair,seed=seed,arm=arm,target_depression=float(1-values[0]),
                    control_depression=float(1-values[1]),selectivity=float(values[1]-values[0]),
                    kc_jaccard=overlap,flow_coverage=float(np.mean([x[2] for x in cues])),
                    dose_left=float(model.total_dose[0]),dose_right=float(model.total_dose[1])))
    suffix='' if arms is None else '_'+arms[0]+'_corrected'
    save_rows(out/f'conditioning/results{suffix}.csv',rows)
    if arms is None:
        np.savez_compressed(out/'conditioning/images.npz',images=np.array(images))
        dump(out/'conditioning/scenes.json',scene_rows)
    print(f'Image-driven conditioning complete: 12 independent pairs x 3 seeds, arms={arms or ARMS+["backward"]}',flush=True)


def matched_gradient(parts,config,seed):
    """Same fixed KC code/support and observed contacts; explicit Monte Carlo target."""
    import torch
    torch.set_num_threads(1)
    model=DopamineMemory(config,seed);features=[];targets=[]
    for part in parts:
        for vector,action,time in zip(part['vectors'],part['actions'],part['times']):
            # Non-collision truncations censor the last two seconds of an episode.
            if not np.isfinite(part['contact_time']) and time>part['times'][-1]-2:continue
            kc=model.encode(vector)[action];counts=kc@model.support.astype(float)
            coeff=kc*np.sum(model.support/np.maximum(counts,1)[None,:],axis=1)/2
            lag=float(part['contact_time'])-time
            targets.append(np.exp(-lag) if 0<lag<=2 else 0.)
            features.append(coeff)
    x=torch.tensor(np.array(features),dtype=torch.float32);y=torch.tensor(targets,dtype=torch.float32)
    torch.manual_seed(seed);weights=torch.nn.Parameter(torch.ones(config['kc_units']))
    opt=torch.optim.Adam([weights],lr=.01);curve=[]
    for epoch in range(32):
        losses=[]
        for ids in torch.randperm(len(x)).split(256):
            prediction=x[ids]@(1-weights)
            loss=(prediction-y[ids]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():weights.clamp_(config['minimum_weight'],1.)
            losses.append(loss.item())
        curve.append(dict(seed=seed,epoch=epoch+1,mse=float(np.mean(losses)),samples=len(x)))
    model.weights[model.support]=weights.detach().numpy()
    return model,curve


def train(out,config,world):
    rows=[];checks=[];gradient_curves=[];began=perf_counter()
    for seed in config['training_seeds']:
        model=DopamineMemory(config,seed);parts=[];starts=[];offset=0
        for episode in range(config['train_episodes']):
            scene=make_scene(world['scene_seed']+episode,world)
            metrics,log,part=rollout(model,scene,world,plastic=True,explore=True,capture=True)
            starts.append(offset);offset+=len(part['kc']);parts.append(part)
            rows.append(dict(seed=seed,episode=episode+1,scene=scene['seed'],**metrics))
            dump(out/'train'/f'{seed}_{episode:03d}.json',dict(scene=scene,trajectory=log))
            np.savez_compressed(out/'train'/f'{seed}_{episode:03d}.npz',**part)
            if episode+1==30:model.save(out/'models'/f'quarter_{seed}.npz')
            if (episode+1)%10==0:
                save_rows(out/'training.csv',rows)
                print(f'DA train seed={seed}: {episode+1}/120, elapsed={perf_counter()-began:.1f}s',flush=True)
        model.save(out/'models'/f'online_{seed}.npz')
        joined={key:np.concatenate([p[key] for p in parts]) for key in ['kc','post','dopamine']}
        controls=replay_controls(joined['kc'],joined['post'],joined['dopamine'],world['dt'],config,seed,starts)
        np.testing.assert_allclose(controls['paired'].weights,model.weights,atol=1e-10,rtol=0)
        np.testing.assert_allclose(controls['paired'].total_dose,controls['time_shifted'].total_dose,atol=1e-10,rtol=0)
        checks.append(dict(seed=seed,online_reproduced=True,equal_dose=True,
            dose=controls['paired'].total_dose,episodes=len(parts),replay_frames=len(joined['kc'])))
        for arm,candidate in controls.items():candidate.save(out/'models'/f'{arm}_{seed}.npz')
        # Same source actions, post activity and DA; only LC4 representation is replaced.
        for variant,name in enumerate(['LC4ScrambledReplay','MOMENTReplay']):
            alt_pre=[]
            for p in parts:
                memory=DopamineMemory(config,seed)
                # Replay excludes two camera-warmup steps. The last selected command
                # has not executed when an episode ends, and must not receive credit.
                encoded=[memory.encode(v)[a] for v,a in zip(p['alternatives'][:-1,variant],p['actions'][:-1])]
                while len(encoded)<len(p['kc']):encoded.append(np.zeros(config['kc_units']))
                alt_pre.extend(encoded)
            memory=DopamineMemory(config,seed)
            boundaries=set(starts)
            for index,(k,post,d) in enumerate(zip(alt_pre,joined['post'],joined['dopamine'])):
                if index in boundaries:memory.eligibility.fill(0.)
                memory.trace(k,post,world['dt']);memory.update(d,world['dt'])
            memory.save(out/'models'/f'{name}_{seed}.npz')
        gradient,curve=matched_gradient(parts,config,seed)
        gradient.save(out/'models'/f'MatchedGradient_{seed}.npz');gradient_curves.extend(curve)
        save_rows(out/'matched_gradient_curves.csv',gradient_curves);dump(out/'replay_checks.json',checks)
    save_rows(out/'training.csv',rows)


def evaluate(out,config,world):
    rows=[];scenes=[make_scene(world['scene_seed']+20000+i,world) for i in range(30)]
    dump(out/'test/scenes.json',scenes)
    names=ARMS+['MatchedGradient','LC4ScrambledReplay','MOMENTReplay','quarter']
    for seed in config['training_seeds']:
        baseline=None;baseline_rows={}
        for arm in names:
            memory=DopamineMemory.load(out/'models'/f'{arm}_{seed}.npz')
            conditions=['clean'] if arm=='quarter' else ['clean']+world['ood']
            identical=baseline is not None and np.array_equal(memory.weights,baseline.weights) and np.array_equal(memory.projection,baseline.projection)
            for condition in conditions:
                for scene in (scenes if condition=='clean' else scenes[:6]):
                    key=(condition,scene['seed'])
                    if identical and key in baseline_rows:
                        row=dict(baseline_rows[key],arm=arm,trajectory_reused_from='frozen')
                    else:
                        variant={'LC4ScrambledReplay':0,'MOMENTReplay':1}.get(arm)
                        metrics,log,_=rollout_variant(memory,scene,world,condition,variant)
                        row=dict(arm=arm,seed=seed,condition=condition,scene=scene['seed'],
                                 trajectory_reused_from='',**metrics)
                        dump(out/'test'/f'{arm}_{seed}_{condition}_{scene["seed"]}.json',dict(scene=scene,trajectory=log))
                    rows.append(row)
                    if arm=='frozen':baseline_rows[key]=row
                selected=[r for r in rows if r['arm']==arm and r['seed']==seed and r['condition']==condition]
                print(f'DA test {arm} seed={seed} {condition}: success={np.mean([r["success"] for r in selected]):.3f} collision={np.mean([r["collision"] for r in selected]):.3f}',flush=True)
                save_rows(out/'episodes.csv',rows)
            if arm=='frozen':baseline=copy.deepcopy(memory)


def rollout_variant(memory,scene,world,condition,variant):
    if variant is None:return rollout(memory,scene,world,condition=condition)
    data=Frontend().data
    def adapted(observation,context):
        vector=observation_vector(observation,context)
        if variant==0:
            c=observation['scrambled_cells'];raw=np.r_[c[:71]@data['L'].bio,c[71:]@data['R'].bio]
        else:
            raw=[]
            for side,c in [('L',observation['cells'][:71]),('R',observation['cells'][71:])]:
                raw.extend([c.mean(),float(c@data[side].cell_q)/(float(c.sum())+1e-6)])
            raw=np.array(raw)
        vector[:4]=raw/(1+np.abs(raw));return vector
    return rollout(memory,scene,world,condition=condition,vectorizer=adapted)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--stage',choices=['init','conditioning','train','evaluate'],required=True);a=p.parse_args()
    out=ROOT/a.out
    if a.stage=='init':initialize(out);return
    config=json.loads((out/'dopamine_config.json').read_text());world=json.loads((out/'config.json').read_text())
    if a.stage=='conditioning':conditioning(out,config,world)
    elif a.stage=='train':train(out,config,world)
    else:evaluate(out,config,world)


if __name__=='__main__':main()
