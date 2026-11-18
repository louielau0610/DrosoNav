"""Train static passage with episode-balanced credit and a causal value head.

All courses are editable development tasks derived from existing geometry.
This experiment changes learning, not the deployed v15 motor organization.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil

import torch

from common.experiment import save_json
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_learning import read,mirror_case,evaluate
from channel_competition.fly_navigation import FlyContextValueNetwork
from channel_competition.physical_learning import train


ROOT=Path('channel_competition/results/passage_learning_01')
INITIAL=Path('channel_competition/models/complex_repair_candidate.pt')


def inherit_actor(payload):
    """Extend only the first critic matrix; all actor tensors stay identical."""
    old=model_from_checkpoint(payload)
    model=FlyContextValueNetwork(old.p)
    state=deepcopy(old.state_dict())
    expanded=torch.zeros_like(model.critic[0].weight)
    expanded[:,:old.critic[0].in_features]=state['critic.0.weight']
    state['critic.0.weight']=expanded
    model.load_state_dict(state)
    return model


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=False)
    source=read('channel_competition/evidence/dynamic_mppi_01_cases.json')['evaluation']
    density=deepcopy(next(c for c in source if c['spec']['name']=='new_density'))
    density['extraction']=dict(source='dynamic_mppi_01/new_density',mirrored=False)
    pair=[density,mirror_case(density)]
    short=[]
    for case in pair:
        prefix=deepcopy(case);spec=prefix['spec']
        spec['name']='prefix_'+spec['name'];spec['objects']=spec['objects'][:2]
        spec['goal']=[6.3,0.,0.];spec['length']=6.3
        prefix['extraction']['change']='First two walls, goal 2 m beyond the second wall; normal full reset.'
        short.append(prefix)
    old=read('channel_competition/evidence/complex_repair_01_cases.json')
    five=[]
    for case in old:
        if not case['spec']['name'].startswith('interleaved_5s3d'):continue
        case=deepcopy(case);spec=case['spec']
        spec['name']=spec['name'].replace('interleaved_5s3d','static_five')
        spec['family']='static';spec['pattern']='static_five'
        spec['objects']=[o for o in spec['objects'] if 'motion' not in o]
        case['scene_origin']='Existing five-wall geometry with all three moving actors removed.'
        five.append(case)
    slanted=[c for c in old if c['spec']['name'].startswith('slanted_8s')]
    save_json(folder/'training_cases.json',short+pair+five+slanted)
    save_json(folder/'focus_cases.json',pair+slanted)
    save_json(folder/'density_cases.json',pair)
    payload=torch.load(INITIAL,map_location='cpu',weights_only=False)
    model=inherit_actor(payload)
    payload.update(architecture=model.architecture,model=model.state_dict(),
        training=dict(source=str(INITIAL),new_optimizer_steps=0,actor_identical_to_v15=True))
    torch.save(payload,folder/'initial.pt')
    save_json(folder/'protocol.json',dict(source=str(INITIAL),architecture=model.architecture,
        change='Training-only value context, route-normalized progress and equal total loss weight per episode.',
        actor='Same v15 directional populations, persistent renewal intent, PFL comparison, fast/sustained states, braking and full motor authority.',
        training='Eight fresh physical collections of eight static tasks; first collection fits only the critic. Then current-policy PPO plus 24 critic fits per collection.',
        learning_rate_scale=.2,critic_steps=24,critic_warmup_collections=1,training_seed=112101,
        curriculum='Two-wall prefixes, four-wall density, five alternating walls and eight slanted walls, each with its mirror. Balanced mixed-difficulty practice.',
        reward='2*distance progress/max(initial goal distance,1m) -.01 per .1s -.005 command change squared; +12 safe passage, -8 contact, -8 tilt, -8 first map crossing.',
        evaluation='Four fixed development tasks after learning; two existing v15 slanted records reused, only two density reference episodes are new.',
        selection='Prefer more safe passages; if tied prefer lower sum of passage times with each failure assigned the 110 s deadline.',
        limits='Editable development only. Weighted credit is a learning design change; negative advantage on a successful episode alone is not proof of an invalid PPO estimator.',
        speed_limit_mps=model.p.forward_limit_mps,deadline_s=90.,currency_cost=None))
    snapshot(folder)
    print('Prepared eight static training courses; v19 changes only the critic before training.',flush=True)


def reference(folder,workers):
    rows=evaluate(folder,'reference_density',INITIAL,'density',workers)
    prior=read('channel_competition/results/complex_repair_01/final/episodes.json')
    reused=[r for r in prior if r['task'].startswith('slanted_8s')]
    assert len(reused)==2
    save_json(folder/'reference_episodes.json',rows+reused)


def compact(row):
    return dict(task=row['task'],seed=row['seed'],safe_completed=row['safe_completed'],
        collision_free_completed=row['collision_free_completed'],collision=row['collision'],
        map_crossing=row['footprint_boundary_violation'],tilt=row['tilt_violation'],
        passage_s=row['obstacle_passage_s'],elapsed_s=row['elapsed_s'],source=row['source'])


def finalize(folder):
    reference_rows=read(folder/'reference_episodes.json')
    groups={'reference_v15':reference_rows}
    for stage in ('update04','trained','refined'):
        path=folder/stage/'episodes.json'
        if path.exists():groups[stage]=read(path)
    def score(rows):
        return (sum(r['safe_completed'] for r in rows),
                -sum(r['obstacle_passage_s'] if r['safe_completed'] else 110. for r in rows))
    selected=max(groups,key=lambda name:score(groups[name]))
    target=Path('channel_competition/models/passage_learning_01');target.mkdir(exist_ok=True)
    candidates={'initial':folder/'initial.pt','trained':folder/'training/controller.pt'}
    for stage in ('update04','refined'):
        if stage in groups:candidates[stage]=folder/stage/'controller.pt'
    for name,path in candidates.items():shutil.copy2(path,target/f'{name}.pt')
    selected_path=INITIAL if selected=='reference_v15' else target/f'{selected}.pt'
    save_json(target/'selection.json',dict(selected_stage=selected,selected_checkpoint=str(selected_path),
        default_replaced=False,usage='Static development candidate; retain v15 as the earlier mixed-scene reference.',
        scope='Four already-viewed development cases; no generalization or baseline-superiority claim.'))
    training={}
    new_rows=[]
    for name in ('training','refinement'):
        directory=folder/name
        if not (directory/'completion.json').exists():continue
        training[name]=dict(costs=read(directory/'completion.json'),history=read(directory/'learning.json'))
        for path in sorted(directory.glob('update_*/episodes.json')):new_rows+=read(path)
    new_rows+=read(folder/'reference_density/episodes.json')
    for name,rows in groups.items():
        if name!='reference_v15':new_rows+=rows
    evidence=dict(protocol=read(folder/'protocol.json'),groups={k:[compact(r) for r in v] for k,v in groups.items()},
        training=training,selection=read(target/'selection.json'),
        optimizer_repair=dict(observed='Initial stage collection 2 retained an update whose next replay KL was 0.138568, above 0.03.',
            change='Refinement checks KL after every update; rejects and restores both model and Adam state, retrying at half rates up to three times.',
            scope='Four fresh refinement collections start from the eight-collection weights with a new Adam optimizer; not a matched ablation.'),
        validation=dict(targeted_unique_tests=15,
            coverage='Actor inheritance, pre-choice value/gradient isolation, task-normalized credit, unequal episode weights, critic fitting, recurrent PPO, Adam rollback, old motor density and temporal network contracts.',
            policy_validation='Four fixed-seed development courses; no new baseline training, held-out suite or formal ablation.'),
        costs=dict(new_physical_episodes=len(new_rows),reused_reference_episodes=2,
            new_optimizer_steps=sum(t['costs']['new_optimizer_steps'] for t in training.values()),
            actor_optimizer_steps=sum(t['costs']['actor_optimizer_steps'] for t in training.values()),
            additional_value_optimizer_steps=sum(t['costs']['additional_value_optimizer_steps'] for t in training.values()),
            rejected_optimizer_attempts=sum(t['costs'].get('rejected_optimizer_attempts',0) for t in training.values()),
            simulated_seconds=sum(r['simulated_seconds'] for r in new_rows),
            worker_wall_seconds=sum(r['wall_seconds'] for r in new_rows),currency_cost=None))
    if (folder/'video/comparison.json').exists():
        evidence['video']=read(folder/'video/comparison.json')
        evidence['video']['scope']='Preselected original new_density case; all four outcomes reported separately.'
        evidence['costs']['render_wall_seconds']=sum(read(p)['render_wall_seconds'] for p in
            (folder/'video').glob('*.json') if p.name!='manifest.json' and 'render_wall_seconds' in read(p))
        evidence['costs']['render_physical_reexecutions']=0
    save_json(Path('channel_competition/evidence/passage_learning_01.json'),evidence)
    save_json(Path('channel_competition/evidence/passage_learning_01_cases.json'),dict(
        training=read(folder/'training_cases.json'),focus=read(folder/'focus_cases.json')))
    snapshot(folder/'final_source')
    print('Selected',selected,flush=True)
    for name,rows in groups.items():print(name,score(rows),flush=True)


def video(folder,stage):
    """Preselected original density layout, full before/after recorded episodes."""
    from common.go2.clearance_audit import audit
    from common.go2.simulation_video import render
    from common.go2.comparison_video import compose
    target=folder/'video';target.mkdir(exist_ok=True)
    manifest=[]
    sources=[('reference','训练前 v15',read(folder/'reference_episodes.json')),
             ('candidate','学习修正后 v19',read(folder/stage/'episodes.json'))]
    for name,label,rows in sources:
        row=next(r for r in rows if r['task']=='new_density')
        source=Path(row['source']);gap=target/(name+'_audit.npz');movie=target/(name+'.mp4')
        if not gap.exists():audit(source,gap.with_suffix(''))
        if not movie.exists():render(source,movie,name,gap)
        manifest.append(dict(source=str(source),video=str(movie),audit=str(gap),label=label))
    save_json(target/'manifest.json',manifest)
    return compose(target/'manifest.json',target/'comparison.mp4',Path('C:/Windows/Fonts/msyh.ttc'),
        title='四墙密集绕行：学习修正前后',
        subtitle='同场景、同种子、足式 Go2、1 倍仿真时间｜前进上限 0.9 m/s',
        footer='已看开发任务；仅评价无碰撞通过障碍区，终点不计分。此例视频须结合四任务完整结果阅读。')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train','refine','reference','evaluate','video','finalize'])
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--stage',default='trained')
    parser.add_argument('--checkpoint',type=Path)
    args=parser.parse_args();folder=args.output
    if args.action=='prepare':prepare(folder)
    elif args.action=='train':
        train(folder/'training',folder/'initial.pt',updates=8,batch=8,workers=args.workers,seed=112101,
            balanced=True,training_cases=folder/'training_cases.json',heading_cue='object_axis',align_start=True,
            # Preserve this recorded first stage; new training defaults to the
            # post-update guard exercised by the refinement stage below.
            deadline=90.,rate_scale=.2,credit_mode='episode',critic_steps=24,critic_warmup=1,max_backtracks=0)
    elif args.action=='refine':
        train(folder/'refinement',args.checkpoint or folder/'training/controller.pt',updates=4,batch=8,
            workers=args.workers,seed=112201,balanced=True,training_cases=folder/'training_cases.json',
            heading_cue='object_axis',align_start=True,deadline=90.,rate_scale=.2,
            credit_mode='episode',critic_steps=24,max_backtracks=3)
    elif args.action=='reference':reference(folder,args.workers)
    elif args.action=='evaluate':
        evaluate(folder,args.stage,args.checkpoint or folder/'training/controller.pt','focus',args.workers)
    elif args.action=='video':video(folder,args.stage)
    else:finalize(folder)


if __name__=='__main__':main()
