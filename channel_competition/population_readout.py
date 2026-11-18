"""Targeted static learning after removing unit-bearing amplification.

Reuse recorded failures of fluency for diagnosis, collect fresh physical PPO
experience, then revisit four known development tasks. No baseline retraining.
"""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from common.experiment import save_json
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_learning import read,evaluate
from channel_competition.fly_navigation import FlyPopulationReadoutNetwork,FlyBoundedPopulationNetwork
from channel_competition.physical_learning import train
from channel_competition.passage_learning import compact


ROOT=Path('channel_competition/results/population_readout_01')
PREVIOUS=Path('channel_competition/results/passage_learning_01')
INITIAL=Path('channel_competition/models/passage_learning_01/trained.pt')


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=False)
    payload=torch.load(INITIAL,map_location='cpu',weights_only=False)
    old=model_from_checkpoint(payload);model=FlyPopulationReadoutNetwork(old.p)
    model.load_state_dict(old.state_dict())
    payload.update(architecture=model.architecture,model=model.state_dict(),
        training=dict(source=str(INITIAL),new_optimizer_steps=0,all_parameter_tensors_inherited=True))
    torch.save(payload,folder/'initial.pt')
    cases=read('channel_competition/evidence/passage_learning_01_cases.json')
    for name in ('training','focus'):save_json(folder/(name+'_cases.json'),cases[name])
    focus=read(folder/'focus_cases.json')
    save_json(folder/'probe_cases.json',[c for c in focus if c['spec']['name'] in ('new_density','slanted_8s_left')])
    if (PREVIOUS/'trained/episodes.json').exists():
        shutil.copy2(PREVIOUS/'trained/episodes.json',folder/'reference_episodes.json')
    save_json(folder/'protocol.json',dict(initial=str(INITIAL),architecture=model.architecture,
        change='Preserve the first-harmonic population vector, including its magnitude, through goal comparison and travel alignment. No new parameters or memory.',
        unchanged='Persistent renewal intention, fast/sustained bilateral circuit, neural braking, causal sensing, frozen legged Go2 body, speed limits and episode-balanced passage reward.',
        training='Eight fresh collections of the previous eight static courses, 90 s per episode, first collection critic-only; 24 value fits per collection and at most three joint PPO epochs thereafter.',
        training_seed=112301,learning_rate_scale=.2,critic_steps=24,critic_warmup=1,max_backtracks=3,
        evaluation='Two zero-update probes, four fixed development tasks after training. Reuse the four selected-v19 records.',
        reproduction='Courses come from packaged evidence. If historical trajectories are absent, run the explicit reference action before diagnose/video/finalize; account for those four new physical episodes.',
        selection='Prefer more safe completed tasks, then lower sum of passage times; assign each failure 110 s. Keep the old candidate if the new one does not improve.',
        interpretation='Low population norm is a recorded association with hesitation, not proof of collision causation. Closed-loop before/after tests remain necessary.',
        perception='Existing object_axis heading cue and aligned start; object axes have no extra angular noise and actors do not rotate.',
        speed_limit_mps=model.p.forward_limit_mps,scope='Known static development geometry only; no generalization or structural superiority claim.',currency_cost=None))
    snapshot(folder)
    print('Prepared v20: inherited tensors, graded population readout.',flush=True)


def diagnose(folder):
    """Same saved input/state/intent; this does not simulate new trajectories."""
    torch.set_num_threads(1)
    old=model_from_checkpoint(torch.load(INITIAL,map_location='cpu',weights_only=False)).eval()
    new=model_from_checkpoint(torch.load(folder/'initial.pt',map_location='cpu',weights_only=False)).eval()
    summaries=[];replays=[]
    for row in read(folder/'reference_episodes.json'):
        trace=read(row['controller']['trace'])
        pop=np.asarray([r['local_goal_population'] for r in trace]);vector=pop@old.directions.numpy()
        norm=np.linalg.norm(vector,axis=-1);angle=np.arctan2(vector[:,1],vector[:,0])
        jumps=np.abs(np.angle(np.exp(1j*np.diff(angle))))
        commands=np.asarray([r['command'] for r in trace]);low=norm<.2
        summaries.append(dict(task=row['task'],steps=len(trace),low_resultant_steps=int(low.sum()),
            angle_jumps_over_point6_rad=int((jumps>.6).sum()),
            mean_command_mps=float(commands[:,0].mean()),
            mean_command_low_resultant_mps=float(commands[low,0].mean()) if low.any() else None))
        if row['task']!='slanted_8s_left':continue
        archive=np.load(row['source'])
        indices=np.array([np.abs(archive['time']-r['time_s']).argmin() for r in trace])
        pose=archive['pose'][indices]
        summaries[-1]['hesitation_10_to_35_s']=dict(
            start_position=pose[100,:2].tolist(),end_position=pose[350,:2].tolist(),
            forward_change_m=float(pose[350,0]-pose[100,0]),
            low_resultant_steps=int(low[100:350].sum()))
        for j in (20,106,107,194,195):
            r=trace[j];pre=trace[j-1]
            state=tuple(torch.tensor(pre[k])[None] for k in ('fast','adaptation','sustained','intent'))
            ego=torch.tensor(r['observation'])[None];objects=torch.tensor(r['objects'])[None]
            choices=dict(intent=torch.tensor(r['intent'])[None],refresh=torch.tensor(r['intent_refresh'])[None])
            outputs={}
            for name,model in (('old',old),('graded',new)):
                with torch.no_grad():
                    mean,_,_,neural=model.policy(ego,objects,state,with_value=False,**choices)
                    command=model.motor_command(mean,neural)[0]
                population=torch.tensor(r['local_goal_population'])[None].requires_grad_()
                distance=(.1*torch.sinh(3.*ego[:,:2])).norm(dim=-1,keepdim=True)
                def response(p):
                    goal,advance,pfl2,alignment=model.local_goal_readout(p,ego,distance)
                    return torch.cat((goal.flatten(),alignment))
                jac=torch.autograd.functional.jacobian(response,population)
                outputs[name]=dict(command=command.tolist(),goal_projection=neural['effective_goal_projection'][0].tolist(),
                    alignment=float(neural['goal_alignment'][0]),readout_jacobian_max=float(jac.abs().max()))
            error=float(np.max(np.abs(np.asarray(outputs['old']['command'])-r['command'])))
            if error>1e-5:raise ValueError(f'Saved-state replay mismatch at {j}: {error}')
            replays.append(dict(step=j,time_s=r['time_s'],resultant_norm=float(norm[j]),
                intent=r['intent'],replay_error=error,outputs=outputs))
    save_json(folder/'diagnosis.json',dict(summary=summaries,fixed_state_readout=replays,
        limits='No new physical episode. Jacobians treat the saved population as input; not a full closed-loop sensitivity or collision attribution.'))
    print('Recorded diagnosis',summaries,flush=True)
    print('Readout derivatives',[(r['time_s'],r['outputs']['old']['readout_jacobian_max'],r['outputs']['graded']['readout_jacobian_max']) for r in replays],flush=True)


def prepare_bounded(folder):
    """One response to observed weakening of otherwise clear directions."""
    payload=torch.load(INITIAL,map_location='cpu',weights_only=False)
    old=model_from_checkpoint(payload);model=FlyBoundedPopulationNetwork(old.p)
    state=model.state_dict();state.update(old.state_dict());model.load_state_dict(state)
    payload.update(architecture=model.architecture,model=model.state_dict(),
        training=dict(source=str(INITIAL),new_optimizer_steps=0,population_background=.2))
    torch.save(payload,folder/'bounded_initial.pt')
    save_json(folder/'bounded_protocol.json',dict(source=str(INITIAL),architecture=model.architecture,
        change='One learned positive background in divisive normalization: q = v*sqrt(1+b*b)/sqrt(dot(v,v)+b*b), initialized b=.2. A concentrated direction keeps unit gain; cancellation has finite gain.',
        rationale='The raw v20 population projection reduced singular sensitivity but also weakened clear steering; the original density probe timed out and training still produced repeated density/prefix timeouts.',
        training='Four fresh physical collections, original eight static courses and passage reward; one critic calibration collection, 24 critic steps each, post-update KL rollback.',
        training_seed=112401,rate_scale=.2,background_initial=.2,
        probes='Same two zero-update probes, then same four fixed development cases after training.',
        selection='Same safe-count then total-passage-time rule, with the v19 reference retained if not improved.',
        scope='Sequential development revision, not an independently matched ablation. No body, sensing, task reward or action-authority change.'))
    snapshot(folder/'bounded_source')


def finalize(folder):
    groups={'reference':read(folder/'reference_episodes.json'),
            'graded':read(folder/'trained/episodes.json'),
            'bounded':read(folder/'bounded_trained/episodes.json')}
    def score(rows):
        return (sum(r['safe_completed'] for r in rows),
                -sum(r['obstacle_passage_s'] if r['safe_completed'] else 110. for r in rows))
    selected=max(groups,key=lambda k:score(groups[k]))
    target=Path('channel_competition/models')/folder.name;target.mkdir(exist_ok=True)
    paths={'graded_initial':folder/'initial.pt','graded':folder/'training/controller.pt',
           'bounded_initial':folder/'bounded_initial.pt','bounded':folder/'bounded_training/controller.pt'}
    for name,path in paths.items():shutil.copy2(path,target/(name+'.pt'))
    chosen=INITIAL if selected=='reference' else target/(selected+'.pt')
    selection=dict(selected=selected,checkpoint=str(chosen),scores={k:score(v) for k,v in groups.items()},
        scope='Four previously seen static development tasks; default navigation.pt and mixed-scene v15 are not replaced.',
        rule=read(folder/'protocol.json')['selection'])
    if selected!='reference':
        stage='bounded_training' if selected=='bounded' else 'training'
        trained=read(folder/stage/'completion.json')
        selection['new_training_inherited']=dict(source=str(INITIAL),
            physical_episodes=trained['physical_episodes'],joint_ppo_steps=trained['actor_optimizer_steps'],
            critic_steps=trained['additional_value_optimizer_steps'],
            rejected_attempts_not_in_weights=trained['rejected_optimizer_attempts'])
    save_json(target/'selection.json',selection)
    training=[read(folder/name/'completion.json') for name in ('training','bounded_training')]
    histories={name:read(folder/name/'learning.json') for name in ('training','bounded_training')}
    train_rows=[r for name in histories for f in sorted((folder/name).glob('update_*/episodes.json')) for r in read(f)]
    evaluation=[r for name in ('zero_update','trained','bounded_zero','bounded_trained') for r in read(folder/name/'episodes.json')]
    new_reference=(folder/'reference/episodes.json').exists()
    if new_reference:evaluation+=groups['reference']
    bounded=model_from_checkpoint(torch.load(paths['bounded'],map_location='cpu',weights_only=False))
    costs={k:sum(c.get(k,0) for c in training) for k in ('new_optimizer_steps','actor_optimizer_steps',
        'rejected_optimizer_attempts','additional_value_optimizer_steps','active_physical_transitions','wall_seconds')}
    costs.update(new_training_episodes=len(train_rows),new_evaluation_episodes=len(evaluation),
        reused_reference_episodes=0 if new_reference else len(groups['reference']),new_physical_episodes=len(train_rows)+len(evaluation),
        simulated_seconds=sum(r['simulated_seconds'] for r in train_rows+evaluation),
        worker_wall_seconds=sum(r['wall_seconds'] for r in train_rows+evaluation),currency_cost=None)
    evidence=dict(protocol=read(folder/'protocol.json'),bounded_revision=read(folder/'bounded_protocol.json'),
        diagnosis=read(folder/'diagnosis.json'),selection=selection,
        results={k:[compact(r) for r in v] for k,v in groups.items()},
        zero_update={k:[compact(r) for r in read(folder/k/'episodes.json')] for k in ('zero_update','bounded_zero')},
        training=dict(stages=training,histories=histories,safe=sum(r['safe_completed'] for r in train_rows),
            contacts=sum(r['collision'] for r in train_rows),timeouts=sum(not r['safe_completed'] and not r['collision'] for r in train_rows),
            bounded_learned_background=float(torch.nn.functional.softplus(bounded.raw_population_floor).detach())),
        costs=costs,validation=dict(distinct_tests=11,
            coverage='Cancellation continuity, concentrated/zero-goal behavior, checkpoints, renewal likelihood, PPO gradients, existing motor transform and v19 actor inheritance.',
            saved_state_replays=5),
        limitations='Known static tasks and sequential design revisions. No new baseline, mixed-task, motion-schedule or independent generalization evaluation. Same seed does not imply identical sensed data on different paths.')
    if (folder/'video/comparison.json').exists():
        evidence['video']=read(folder/'video/comparison.json')
        evidence['video']['all_render_wall_seconds']=sum(read(folder/'video'/name)['render_wall_seconds'] for name in ('reference.json','candidate.json','comparison.json'))
    save_json(Path('channel_competition/evidence')/(folder.name+'.json'),evidence)
    save_json(Path('channel_competition/evidence')/(folder.name+'_cases.json'),
        dict(training=read(folder/'training_cases.json'),focus=read(folder/'focus_cases.json')))
    snapshot(folder/'final_source')
    print('Selected',selected,'scores',{k:score(v) for k,v in groups.items()},flush=True)
    print('Costs',costs,flush=True)


def video(folder):
    """Show the originally diagnosed slanted-left hesitation, with full time."""
    from common.go2.clearance_audit import audit
    from common.go2.simulation_video import render
    from common.go2.comparison_video import compose
    target=folder/'video';target.mkdir(exist_ok=True)
    manifest=[]
    for name,label,path in (('reference','修正前 v19',folder/'reference_episodes.json'),
                            ('candidate','有界群体读出＋训练 v21',folder/'bounded_trained/episodes.json')):
        row=next(r for r in read(path) if r['task']=='slanted_8s_left')
        source=Path(row['source']);gap=target/(name+'_audit.npz');movie=target/(name+'.mp4')
        if not gap.exists():audit(source,gap.with_suffix(''))
        if not movie.exists():render(source,movie,name,gap)
        manifest.append(dict(source=str(source),video=str(movie),audit=str(gap),label=label))
    save_json(target/'manifest.json',manifest)
    return compose(target/'manifest.json',target/'comparison.mp4',Path('C:/Windows/Fonts/msyh.ttc'),
        title='八斜墙连续绕行：方向群体读出修正',
        subtitle='同布局、同种子、足式 Go2、1 倍共同时间｜前进上限 0.9 m/s',
        footer='已看开发任务；仅评价无碰撞通过障碍区。请结合四任务完整结果，包含未采用候选的停滞。')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','reference','diagnose','probe','train','evaluate','bound','bounded_probe','bounded_train','bounded_evaluate','finalize','video'])
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();folder=args.output
    if args.action=='prepare':prepare(folder)
    elif args.action=='reference':
        rows=evaluate(folder,'reference',INITIAL,'focus',args.workers)
        save_json(folder/'reference_episodes.json',rows)
    elif args.action=='diagnose':diagnose(folder)
    elif args.action=='probe':evaluate(folder,'zero_update',folder/'initial.pt','probe',args.workers)
    elif args.action=='bound':prepare_bounded(folder)
    elif args.action=='bounded_probe':evaluate(folder,'bounded_zero',folder/'bounded_initial.pt','probe',args.workers)
    elif args.action=='bounded_train':
        train(folder/'bounded_training',folder/'bounded_initial.pt',updates=4,batch=8,workers=args.workers,seed=112401,
            balanced=True,training_cases=folder/'training_cases.json',heading_cue='object_axis',align_start=True,
            deadline=90.,rate_scale=.2,credit_mode='episode',critic_steps=24,critic_warmup=1,max_backtracks=3)
    elif args.action=='bounded_evaluate':evaluate(folder,'bounded_trained',folder/'bounded_training/controller.pt','focus',args.workers)
    elif args.action=='finalize':finalize(folder)
    elif args.action=='video':video(folder)
    elif args.action=='train':
        train(folder/'training',folder/'initial.pt',updates=8,batch=8,workers=args.workers,seed=112301,
            balanced=True,training_cases=folder/'training_cases.json',heading_cue='object_axis',align_start=True,
            deadline=90.,rate_scale=.2,credit_mode='episode',critic_steps=24,critic_warmup=1,max_backtracks=3)
    else:evaluate(folder,'trained',folder/'training/controller.pt','focus',args.workers)


if __name__=='__main__':main()
