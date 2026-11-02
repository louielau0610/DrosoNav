"""Index existing labelled states; geometry creates sampling metadata only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import numpy as np
from research.flynav_v03.features import ROOT
from research.flynav_v03.dagger_collect import KEYS,world_snapshot,restore_world
from research.flynav_v03.dagger_train import original_bank
from research.flynav_v03.world import World,make_scene,ACTIONS
from research.flynav_v03.experiment import save_json
from research.flynav_v03.formal import save_rows

TYPES=['normal','near_obstacle_recovery','stalled','post_turn_misaligned']
MODULE=Path(__file__).resolve().parent


def geometry(scene,world,state):
    d=np.array(scene['goal'])-state['position'];angle=np.arctan2(d[1],d[0])-state['heading']
    gap=np.min(np.linalg.norm(np.array(state['obstacles'])-state['position'],axis=1)-np.array(scene['radii'])-world['robot_radius'])
    return float(np.linalg.norm(d)),float(np.arctan2(np.sin(angle),np.cos(angle))),float(gap)


def classify(scene,world,history,cfg):
    state=history[-1];distance,bearing,gap=geometry(scene,world,state)
    if distance<=world['goal_tolerance'] or gap<=0:return 0
    closing=len(history)>=3 and geometry(scene,world,history[-3])[2]-gap>.01
    demand=max(state['motion'][0],state['pending'][0])>cfg['near_motion'] or abs(bearing)>=np.deg2rad(cfg['misaligned_degrees']) or closing
    if gap<=cfg['near_gap'] and demand:return 1
    window=round(cfg['history_seconds']/world['dt'])+1
    if len(history)<window:return 0
    past=history[-window:];progress=geometry(scene,world,past[0])[0]-distance
    if distance>cfg['stalled_goal_distance'] and progress<cfg['stalled_progress']:return 2
    turn=np.abs(np.diff([s['heading'] for s in past])).sum()
    if turn>=np.deg2rad(cfg['turn_history_degrees']) and abs(bearing)>=np.deg2rad(cfg['misaligned_degrees']):return 3
    return 0


def initialize(out):
    out.mkdir(parents=True,exist_ok=False);cfg=json.loads((MODULE/'recovery_config.json').read_text())
    source=ROOT/cfg['source'];world=json.loads((source/'world.json').read_text())
    for name in ['data','checkpoints','figures','trajectories','plans','snapshots','parts']:(out/name).mkdir()
    save_json(out/'config.json',cfg);save_json(out/'world.json',world)
    shutil.copy2(MODULE/'recovery_protocol.md',out/'recovery_protocol.md')
    shutil.copy2('C:/Users/86138/Desktop/FLYNAV_V03_RECOVERY_DAGGER_EXPERIMENT_DESIGN.md',out/'user_design_reference.md')
    shutil.copytree(MODULE,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
    previous=json.loads((source/'splits.json').read_text());groups={}
    for key,n,offset in [('validation',cfg['validation_groups'],cfg['validation_base_seed']),
                         ('sealed_test',cfg['test_groups'],cfg['test_base_seed']),
                         ('snapshot_candidates',cfg['snapshot_candidate_groups'],cfg['snapshot_base_seed'])]:
        groups[key]=list(range(offset,offset+n))
    groups['train']=previous['train'];all_sets=[set(v) for v in groups.values()]
    assert all(not a&b for i,a in enumerate(all_sets) for b in all_sets[i+1:])
    past=set(previous['validation']+previous['sealed_test'])|set(range(333029,333059))
    assert not past&(set(groups['sealed_test'])|set(groups['snapshot_candidates'])|set(groups['validation']))
    save_json(out/'splits.json',groups)
    for name in ['validation','sealed_test','snapshot_candidates']:
        save_json(out/f'{name}_scenes.json',[make_scene(g,world) for g in groups[name]])
    save_json(out/'stage_status.json',dict(stage='R0',final_test_opened=False))


def metadata_arrays(bank,source):
    shape=bank['loss_valid'].shape
    for key in ['_episode','_segment','_type']:bank[key]=np.full(shape,-1,np.int32)
    bank['_source']=np.full(shape,source,np.int8)


def index_episode(bank,positions,trace,scene,world,cfg,identity,episode_code,segment_start,block_offset,source_path):
    history=[];rows=[];candidates=[];ready=0;previous=-1;segment=segment_start-1
    for tr in trace:
        history.append(tr['before'])
        if not tr['ready']:continue
        w,t=positions[ready];ready+=1;kind=classify(scene,world,history,cfg)
        assert int(bank['action'][w,t])==tr['expert_action']
        if kind!=previous:segment+=1;previous=kind
        bank['_episode'][w,t]=episode_code;bank['_segment'][w,t]=segment;bank['_type'][w,t]=kind
        dist,bearing,gap=geometry(scene,world,tr['before'])
        row=dict(state_id=(w+block_offset)*16+t,episode_code=episode_code,episode_id=identity['episode_id'],
            scene_group_id=scene['seed'],source=identity['rollout_source'],source_strategy=identity['strategy'],
            policy_version=identity['policy_version'],collection_round=identity['round'],step=tr['step'],
            observation_time=tr['before']['time'],block=int(w),frame=int(t),source_path=source_path,
            expert_action=tr['expert_action'],queued_action=tr['queued_action'],executed_action=tr['executed_action'],
            recovery_type=TYPES[kind],segment_id=segment,goal_distance=dist,goal_bearing=bearing,gap_m=gap)
        rows.append(row)
        if kind and not any(c['type']==kind for c in candidates):
            candidates.append(dict(type=kind,episode_id=identity['episode_id'],episode_code=episode_code,
                scene_group_id=scene['seed'],state_id=row['state_id'],scene=scene,state=tr['before']))
    assert ready==len(positions)
    return rows,candidates,segment+1


def build_legacy(out,cfg,world,allowed):
    bank=original_bank(ROOT/cfg['original_data']);metadata_arrays(bank,0)
    with np.load(ROOT/cfg['original_data']) as original:episodes=original['episode'][original['split']=='train']
    scenes=json.loads((ROOT/cfg['original_data']).with_name('policy_scenes.json').read_text())
    rows=[];candidates=[];segment=0;warmup_calls=0
    for code,old_id in enumerate(np.unique(episodes)):
        item=scenes[int(old_id)];scene=item['scene'];assert item['split']=='train' and scene['seed'] in allowed
        windows=np.flatnonzero(episodes==old_id);positions=np.array([(w,t) for w in windows for t in range(16) if bank['loss_valid'][w,t]])
        env=World(scene,world);first=env.teacher();warmup_calls+=1
        trace=[dict(before=world_snapshot(env),ready=False)];env.step(first)
        for w,t in positions:
            np.testing.assert_allclose(env.context(),bank['context'][w,t],atol=2e-5,rtol=1e-5)
            action=int(bank['action'][w,t]);before=world_snapshot(env)
            executed=int(np.argmin(np.linalg.norm(ACTIONS-env.pending,axis=1)))
            trace.append(dict(before=before,ready=True,step=env.steps,expert_action=action,queued_action=action,executed_action=executed))
            result=env.step(action)
        assert bool(result['success'])==bool(item['success']) and bool(result['collision'])==bool(item['collision'])
        identity=dict(episode_id=f'legacy_policy_{int(old_id)}',strategy='historical_geometry_teacher',round=0,policy_version=-1,rollout_source='original_expert')
        r,c,segment=index_episode(bank,positions,trace,scene,world,cfg,identity,code,segment,0,cfg['original_data'])
        rows+=r;candidates+=c
    np.savez_compressed(out/'data/old_pool.npz',**bank)
    save_rows(out/'data/old_index.csv',rows)
    save_json(out/'legacy_reconstruction.json',dict(episodes=len(np.unique(episodes)),valid_states=len(rows),warmup_diagnostic_queries=warmup_calls,contexts_and_endpoints_match=True))
    return bank,rows,candidates,segment


def coverage(rows,seed):
    result=[]
    for kind in TYPES:
        sub=[r for r in rows if r['recovery_type']==kind]
        result.append(dict(seed=seed,recovery_type=kind,states=len(sub),episodes=len({r['episode_id'] for r in sub}),
            segments=len({r['segment_id'] for r in sub}),worlds=len({r['scene_group_id'] for r in sub})))
    return result


def probe_candidates(candidates,cfg,world,seed):
    rng=np.random.default_rng(seed+8800);result=[]
    for kind in [1,2,3]:
        source=[c for c in candidates if c['type']==kind];rng.shuffle(source);chosen=[];seen=set()
        for c in source:
            if c['scene_group_id'] not in seen:chosen.append(c);seen.add(c['scene_group_id'])
            if len(chosen)==cfg['probe_episodes_per_type']:break
        chosen_ids={c['episode_id'] for c in chosen}
        if len(chosen)<cfg['probe_episodes_per_type']:
            chosen.extend(c for c in source if c['episode_id'] not in chosen_ids)
            chosen=chosen[:cfg['probe_episodes_per_type']]
        for c in chosen:
            env=restore_world(c['scene'],world,c['state']);calls=0
            for _ in range(world['policy_steps']-env.steps):
                terminal=env.step(env.teacher());calls+=1
                if terminal['success'] or terminal['collision']:break
            result.append(dict(seed=seed,recovery_type=TYPES[kind],episode_id=c['episode_id'],scene=c['scene_group_id'],
                state_id=c['state_id'],success=int(terminal['success']),collision=int(terminal['collision']),
                timeout=int(not terminal['success'] and not terminal['collision']),diagnostic_queries=calls))
    return result


def build(out):
    cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    allowed=set(json.loads((out/'splits.json').read_text())['train']);old,old_rows,old_candidates,first_segment=build_legacy(out,cfg,world,allowed)
    all_coverage=[];all_probes=[];source=ROOT/cfg['source']
    for seed in cfg['training_seeds']:
        parts=[];rows=[];candidates=[];segment=first_segment;offset=len(old['action']);episode_code=len({r['episode_code'] for r in old_rows})
        paths=sorted((source/'data').glob(f'da_*_{seed}_r*_g*.npz'))
        assert len(paths)==640
        for path in paths:
            with np.load(path) as data:bank={k:data[k] for k in KEYS+['action','loss_valid','startup']}
            metadata_arrays(bank,1);saved=json.loads((source/'trajectories'/(path.stem+'.json')).read_text())
            identity=saved['identity'];scene=saved['scene'];assert scene['seed'] in allowed and identity['seed']==seed
            positions=np.argwhere(bank['loss_valid'])
            r,c,segment=index_episode(bank,positions,saved['trajectory'],scene,world,cfg,identity,episode_code,segment,offset,str(path.relative_to(ROOT)).replace('\\','/'))
            rows+=r;candidates+=c;offset+=len(bank['action']);episode_code+=1;parts.append(bank)
        combined={k:np.concatenate([b[k] for b in parts]) for k in parts[0]}
        np.savez_compressed(out/f'data/new_pool_{seed}.npz',**combined)
        save_rows(out/f'data/state_index_{seed}.csv',old_rows+rows)
        support=coverage(old_rows+rows,seed);all_coverage+=support
        save_json(out/f'data/pool_manifest_{seed}.json',dict(seed=seed,old_states=len(old_rows),new_states=len(rows),
            student_episodes=len(paths),train_worlds=sorted(allowed),source_files=[str(p.relative_to(ROOT)).replace('\\','/') for p in paths]))
        probes=probe_candidates(old_candidates+candidates,cfg,world,seed);all_probes+=probes
        print(f'R1 seed={seed}: old={len(old_rows)}, new={len(rows)}, recovery_support={support[1:]}',flush=True)
    save_rows(out/'coverage.csv',all_coverage);save_rows(out/'training_teacher_probes.csv',all_probes)
    save_json(out/'data_complete.json',dict(new_label_queries=0,metadata_only=True,source_test_worlds_in_pool=False))


def load_pool(out,seed):
    with np.load(out/'data/old_pool.npz') as f:old={k:f[k] for k in f.files}
    with np.load(out/f'data/new_pool_{seed}.npz') as f:new={k:f[k] for k in f.files}
    return {k:np.concatenate([old[k],new[k]]) for k in old}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=['init','index'],required=True);a=p.parse_args()
    (initialize if a.stage=='init' else build)(ROOT/a.out)
