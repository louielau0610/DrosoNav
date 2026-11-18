"""Bounded development round: intention feedback and fresh legged-Go2 learning."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import shutil

import numpy as np
import torch

from common.experiment import save_json
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.encounter_learning import read,evaluate,mirror_case
from channel_competition.fly_navigation import FlyIntentFeedbackNetwork
from channel_competition.passage_learning import compact
from channel_competition.physical_learning import train


ROOT=Path('channel_competition/results/intent_feedback_01')
PREVIOUS=Path('channel_competition/results/population_readout_01')
INITIAL=Path('channel_competition/models/population_readout_01/bounded.pt')


def inherit(old):
    """Keep every inherited synapse; append eight zero inputs to each head."""
    model=FlyIntentFeedbackNetwork(old.p)
    state=model.state_dict()
    for name,value in old.state_dict().items():
        if name in ('intent_target.weight','intent_timescale.weight'):
            state[name].zero_();state[name][:,:value.shape[1]].copy_(value)
        else:state[name]=value
    model.load_state_dict(state)
    return model


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=True)
    payload=torch.load(INITIAL,map_location='cpu',weights_only=False)
    old=model_from_checkpoint(payload);model=inherit(old)
    torch.save(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict(),
        training=dict(source=str(INITIAL),new_optimizer_steps=0)),folder/'initial.pt')
    cases=read(Path('channel_competition/evidence/population_readout_01_cases.json'))
    short=deepcopy(cases['training'][:2])
    tail=deepcopy(cases['focus'][0]);spec=tail['spec']
    spec['name']='tail_new_density';spec['objects']=spec['objects'][2:]
    spec['start']=[4.8,0.,.12];spec['length']=spec['goal'][0]-spec['start'][0]
    tail['extraction'].update(change='Last two walls, normal reset at x=4.8 m; not a saved physical/neural state.')
    short.extend((tail,mirror_case(tail)))
    save_json(folder/'training_cases.json',short+cases['focus'])
    save_json(folder/'focus_cases.json',cases['focus'])
    shutil.copy2(PREVIOUS/'bounded_trained/episodes.json',folder/'reference_episodes.json')
    save_json(folder/'protocol.json',dict(source=str(INITIAL),architecture=model.architecture,
        change='Eight pre-choice intention/population/body signals enter proposal and renewal heads via 16 zero-initialized synapses.',
        feedback=list(model.intent_feedback_names),
        progress_input='Measured forward body velocity projected onto the current sensed goal bearing; no true position, future state or completion label.',
        retained='PFL comparator, bounded directional population readout, fast/sustained neural organization, braking, motor exploration, physical reward, causal sensing and frozen legged-Go2 body.',
        training='32 fresh physical episodes: four collections of eight, each with four short two-wall courses and four original full courses. Intent target/timescale and critic only; motor and intention noise scales remain fixed.',
        stages='First two collections at inherited rate scale .2, first collection critic-only. Inspect proposal changes before choosing the rate/epochs of the remaining two collections.',
        deadline_s=90.,speed_limit_mps=model.p.forward_limit_mps,critic_steps=24,max_backtracks=3,
        evaluation='Four original fixed cases; then a small paired intention-seed check if the fixed-case result supports adoption. No new baseline training.',
        selection='Prefer safe completion count, then smaller sum of passage times with 110 s assigned to failures; retain v21 unless the candidate improves.',
        perception='Existing object_axis heading cue and aligned start; no added axis angle noise, no object rotation.',
        interpretation='Previously seen static development geometry; no claim of generalization or structural superiority. Different paths do not imply identical sensory observations even with equal environment seeds.',
        currency_cost=None))
    snapshot(folder)
    print('Prepared v22; 16 new zero synapses; eight courses.',flush=True)


def learning_change(folder,stage):
    """Use freshly collected states to measure head changes, never as new PPO."""
    directory=folder/stage
    old=model_from_checkpoint(torch.load(directory/'initial.pt',map_location='cpu',weights_only=False)).eval()
    new=model_from_checkpoint(torch.load(directory/'controller.pt',map_location='cpu',weights_only=False)).eval()
    torch.set_num_threads(1)
    changes={name:float((value-old.state_dict()[name]).abs().max()) for name,value in new.state_dict().items()}
    fixed={k:v for k,v in changes.items() if v and not k.startswith(('intent_target.','intent_timescale.','critic.'))}
    if fixed:raise ValueError(f'Unintended parameter changes: {fixed}')
    effects=[]
    for path in sorted(directory.glob('update_*/episodes.json')):
        for row in read(path):
            trace=read(row['controller']['trace']);points=range(0,len(trace),5)
            ego=torch.tensor([trace[j]['observation'] for j in points])
            objects=torch.tensor([trace[j]['objects'] for j in points])
            initial=old.initial(1)
            states=tuple(torch.stack([torch.tensor(trace[j-1][key]) if j else initial[i][0]
                for j in points]) for i,key in enumerate(('fast','adaptation','sustained','intent')))
            with torch.no_grad():
                f,_=old.features(ego,objects)
                _,before,rate_before=old.intention_distribution(f,states)
                _,after,rate_after=new.intention_distribution(f,states)
            effects.append(dict(task=row['task'],seed=row['seed'],safe=row['safe_completed'],
                mean_absolute_target_change=float((after-before).abs().mean()),
                maximum_absolute_target_change=float((after-before).abs().max()),
                mean_absolute_renewal_change=float((rate_after-rate_before).abs().mean())))
    result=dict(stage=stage,parameter_max_absolute_changes={k:v for k,v in changes.items() if v},
        frozen_parameters_unchanged=not fixed,effects=effects,
        new_synapses={k:getattr(new,k).weight[:,-8:].detach().tolist() for k in ('intent_target','intent_timescale')})
    save_json(directory/'learning_effect.json',result)
    print(stage,'target mean absolute changes',round(float(np.mean([r['mean_absolute_target_change'] for r in effects])),6),
        'maximum',round(max(r['maximum_absolute_target_change'] for r in effects),6),
        'all other actor parameters unchanged',not fixed,flush=True)
    return result


def repeat_intentions(folder,workers,candidate=None):
    """Run two extra intention streams and reuse the recorded reference for a new candidate."""
    target=folder/'repeats';target.mkdir()
    cases=read(folder/'focus_cases.json')[:2]
    jobs=[]
    checkpoints=(('trained',candidate),) if candidate is not None else (
        ('reference',INITIAL),('trained',folder/'training_b/controller.pt'))
    for label,checkpoint in checkpoints:
        for case in cases:
            for intent_seed in (112701,112702):
                episode=target/f'episode_{len(jobs)+1:02}';episode.mkdir()
                plan=protocol('object_axis')
                plan.update(bio_checkpoint=str(checkpoint.resolve()),deadline_s=110.,sampling_mode='deployment',
                    align_start_after_warmup=True,stop_on_contact=True,intent_seed=intent_seed)
                jobs.append((episode,case,plan,label))
    rationale=('Paired four-wall runs with the two previously declared extra intention streams.' if candidate is not None else
        'Fixed four-case improvement was only 0.15 s in the mean; test whether the direction of the four-wall improvement survives two extra intention streams.')
    save_json(target/'protocol.json',dict(jobs=[dict(folder=str(p),case=c,plan=s,method=l) for p,c,s,l in jobs],
        rationale=rationale,
        limits='Same environment seed keeps environment RNG initialization fixed; observations still depend on trajectories and visibility. Motor stream is unchanged and deployment omits its residual.'))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(run_job,job):job for job in jobs}
        for future in as_completed(pending):
            row=future.result();row['intent_seed']=pending[future][2]['intent_seed'];rows.append(row)
            save_json(target/'episodes.json',rows)
            print('repeat',row['comparison_method'],row['task'],row['intent_seed'],
                row['safe_completed'],row['obstacle_passage_s'],flush=True)
    return rows


def detail(row):
    trace=read(row['controller']['trace'])
    ends=[r['time_s'] for r in trace[1:]]+[row['elapsed_s']]
    reverse=sum(end-r['time_s'] for r,end in zip(trace,ends) if r['command'][0]<-.03)
    return dict(**compact(row),intent_seed=row.get('intent_seed'),passages=row['true_object_passages'],
                reverse_command_seconds=reverse)


def passage_score(rows):
    return [sum(r['safe_completed'] for r in rows),
            round(sum(r['obstacle_passage_s'] if r['safe_completed'] else 110. for r in rows),2)]


def select_candidate(old,new):
    improves=(new['fixed'][0]>old['fixed'][0] or
              (new['fixed'][0]==old['fixed'][0] and new['fixed'][1]<old['fixed'][1]))
    retains=new['repeated'][0]>=old['repeated'][0] and new['repeated'][1]<=old['repeated'][1]
    return 'trained' if improves and retains else 'reference'


def finalize(folder):
    fixed={name:read(folder/path) for name,path in
           (('reference','reference_episodes.json'),('trained','trained/episodes.json'))}
    repeated=read(folder/'repeats/episodes.json')
    groups={name:[r for r in repeated if r['comparison_method']==name] for name in fixed}
    scores={name:dict(fixed=passage_score(fixed[name]),repeated=passage_score(groups[name])) for name in fixed}
    selected=select_candidate(scores['reference'],scores['trained'])
    target=Path('channel_competition/models')/folder.name;target.mkdir(exist_ok=True)
    for name,path in (('initial',folder/'initial.pt'),('stage_a',folder/'training_a/controller.pt'),
                      ('trained',folder/'training_b/controller.pt')):
        shutil.copy2(path,target/(name+'.pt'))
    checkpoint=target/'trained.pt' if selected=='trained' else INITIAL
    selection=dict(selected=selected,checkpoint=str(checkpoint),scores=scores,
        rule=read(folder/'repeats/selection_rule.json')['rule'],
        scope='Eight paired known static development executions per model, four original and four extra intention streams. No formal superiority claim.',
        default_navigation_file_replaced=False)
    save_json(target/'selection.json',selection)
    stages=[read(folder/s/'completion.json') for s in ('training_a','training_b')]
    training=[r for s in ('training_a','training_b') for p in sorted((folder/s).glob('update_*/episodes.json')) for r in read(p)]
    evaluation=fixed['trained']+repeated
    costs={key:sum(s.get(key,0) for s in stages) for key in ('new_optimizer_steps','actor_optimizer_steps',
        'rejected_optimizer_attempts','additional_value_optimizer_steps','active_physical_transitions','wall_seconds')}
    costs.update(new_training_episodes=len(training),new_evaluation_episodes=len(evaluation),
        reused_reference_episodes=len(fixed['reference']),new_physical_episodes=len(training)+len(evaluation),
        simulated_seconds=sum(r['simulated_seconds'] for r in training+evaluation),
        worker_wall_seconds=sum(r['wall_seconds'] for r in training+evaluation),currency_cost=None)
    evidence=dict(protocol=read(folder/'protocol.json'),stage_b_decision=read(folder/'stage_b_decision.json'),
        diagnosis=read(folder/'diagnosis.json'),post_training_diagnosis=read(folder/'post_training_diagnosis.json'),
        selection=selection,results={name:dict(fixed=[detail(r) for r in fixed[name]],repeated=[detail(r) for r in groups[name]]) for name in fixed},
        training=dict(stages=stages,histories={s:read(folder/s/'learning.json') for s in ('training_a','training_b')},
            effects={s:read(folder/s/'learning_effect.json') for s in ('training_a','training_b')},
            safe=sum(r['safe_completed'] for r in training),contacts=sum(r['collision'] for r in training),
            timeouts=sum(not r['safe_completed'] and not r['collision'] for r in training)),
        costs=costs,validation=dict(distinct_tests=11,saved_state_replays=12,
            coverage='Zero-synapse inheritance, pre-choice feedback/value causality, targeted PPO/likelihood and frozen parameters, independent intention stream, inherited bounded readout and passage-learning tests.'),
        next_step='Use fresh failed experience for actor updates instead of discarding the critic-warmup collection; examine head saturation before another training round. Motor-noise causality remains untested.',
        limitations='Feedback, targeted learning and course mixture changed together; no structural attribution. Extra intention streams revealed a failure despite four fixed passes. Training noise and deployment differ; no matched motor-noise causal test, mixed regression, other-network training or formal ablation.')
    if (folder/'video/comparison.json').exists():
        evidence['video']=read(folder/'video/comparison.json')
        evidence['video']['all_render_wall_seconds']=sum(read(folder/'video'/p)['render_wall_seconds'] for p in ('reference.json','trained.json','comparison.json'))
    save_json(Path('channel_competition/evidence')/(folder.name+'.json'),evidence)
    save_json(Path('channel_competition/evidence')/(folder.name+'_cases.json'),
        dict(training=read(folder/'training_cases.json'),focus=read(folder/'focus_cases.json')))
    snapshot(folder/'final_source')
    print('Selection',selection,flush=True)
    print('Costs',costs,flush=True)


def video(folder):
    """Show the failed repeat rather than only the slightly faster fixed case."""
    from common.go2.clearance_audit import audit
    from common.go2.simulation_video import render
    from common.go2.comparison_video import compose
    rows=read(folder/'repeats/episodes.json')
    failure=next(r for r in rows if r['comparison_method']=='trained' and not r['safe_completed'])
    target=folder/'video';target.mkdir(exist_ok=True);manifest=[]
    for name,label in (('reference','保留的 v21'),('trained','本轮 v22：未采用')):
        row=next(r for r in rows if r['comparison_method']==name and r['task']==failure['task'] and r['intent_seed']==failure['intent_seed'])
        source=Path(row['source']);gap=target/(name+'_audit.npz');movie=target/(name+'.mp4')
        if not gap.exists():audit(source,gap.with_suffix(''))
        if not movie.exists():render(source,movie,name,gap)
        manifest.append(dict(source=str(source),video=str(movie),audit=str(gap),label=label))
    save_json(target/'manifest.json',manifest)
    return compose(target/'manifest.json',target/'comparison.mp4',Path('C:/Windows/Fonts/msyh.ttc'),
        title='四墙连续绕行：本轮训练后的停滞复现',
        subtitle='相同环境种子与意图种子｜足式 Go2｜1 倍共同时间｜上限 0.9 m/s',
        footer='旧 v21 通过；新 v22 无接触但超时，未替换旧模型。已看开发任务，不作为泛化结论。')


def prefit_pilot(folder,workers):
    """One fresh collection from the v21-equivalent actor, with eight paired static checks."""
    folder.mkdir(parents=True,exist_ok=False)
    evidence_dir=Path('channel_competition/evidence')
    reference_file=evidence_dir/'intent_feedback_01.json'
    source=Path('channel_competition/models/intent_feedback_01/initial.pt')
    courses_file=evidence_dir/'intent_feedback_01_cases.json'
    cases=read(courses_file)
    for group in ('training','focus'):
        save_json(folder/f'{group}_cases.json',cases[group])
    archive=read(reference_file)
    previous=archive['selection']
    run_plan=dict(initial=str(source),parent=str(INITIAL),courses=str(courses_file),training_seed=112801,
        budget='One new collection of eight episodes, four short and four full static courses. No historical PPO samples.',
        comparison='Four fixed courses and four extra intention streams in deployment. Reuse the eight v21 reference rows.',
        reference_evidence=str(reference_file),selection_rule=previous['rule'])
    save_json(folder/'protocol.json',run_plan)
    training=folder/'training'
    train(training,source,updates=1,batch=8,workers=workers,seed=run_plan['training_seed'],balanced=True,
        training_cases=folder/'training_cases.json',heading_cue='object_axis',align_start=True,deadline=90.,
        rate_scale=.2,credit_mode='episode',critic_steps=24,critic_prefit_first=True,max_backtracks=3,
        training_scope='intent',ppo_epochs=12,intent_rate_multiplier=10.)
    effects=learning_change(folder,'training')
    checkpoint=training/'controller.pt'
    fixed=evaluate(folder,'fixed',checkpoint,'focus',workers)
    repeated=repeat_intentions(folder,workers,candidate=checkpoint)
    old=previous['scores']['reference']
    new=dict(fixed=passage_score(fixed),repeated=passage_score(repeated))
    selected=select_candidate(old,new)
    episodes=read(training/'update_01/episodes.json')
    rows=episodes+fixed+repeated
    costs=read(training/'completion.json')
    costs.update(new_training_episodes=len(episodes),new_evaluation_episodes=len(fixed)+len(repeated),
        reused_v21_evaluations=sum(len(group) for group in archive['results']['reference'].values()),new_physical_episodes=len(rows),
        total_simulated_seconds=sum(r['simulated_seconds'] for r in rows),
        total_worker_wall_seconds=sum(r['wall_seconds'] for r in rows))
    save_json(folder/'summary.json',dict(plan=run_plan,training_protocol=read(training/'protocol.json'),
        learning=read(training/'learning.json')[0],effects=effects,training=[compact(r) for r in episodes],
        paired_evaluation=dict(fixed=[detail(r) for r in fixed],repeated=[detail(r) for r in repeated]),
        scores=dict(reference=old,trained=new),selected=selected,candidate=str(checkpoint),
        selected_checkpoint=str(checkpoint if selected=='trained' else INITIAL),costs=costs))
    print('Paired static development',new,'selected',selected,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train_a','train_b','change_a','change_b','evaluate','repeats','video','finalize','prefit'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--rate-scale',type=float,default=.2)
    parser.add_argument('--ppo-epochs',type=int,default=3)
    parser.add_argument('--intent-rate-multiplier',type=float,default=1.)
    args=parser.parse_args()
    folder=args.output or (ROOT.with_name('intent_prefit_01') if args.action=='prefit' else ROOT)
    if args.action=='prefit':prefit_pilot(folder,args.workers)
    elif args.action=='prepare':prepare(folder)
    elif args.action in ('train_a','train_b'):
        first=args.action=='train_a';stage='training_a' if first else 'training_b'
        initial=folder/'initial.pt' if first else folder/'training_a/controller.pt'
        train(folder/stage,initial,updates=2,batch=8,workers=args.workers,seed=112501 if first else 112601,
            balanced=True,training_cases=folder/'training_cases.json',heading_cue='object_axis',align_start=True,
            deadline=90.,rate_scale=args.rate_scale,credit_mode='episode',critic_steps=24,
            critic_warmup=1 if first else 0,max_backtracks=3,training_scope='intent',ppo_epochs=args.ppo_epochs,
            intent_rate_multiplier=args.intent_rate_multiplier)
        learning_change(folder,stage)
    elif args.action in ('change_a','change_b'):
        learning_change(folder,'training_a' if args.action=='change_a' else 'training_b')
    elif args.action=='repeats':repeat_intentions(folder,args.workers)
    elif args.action=='video':video(folder)
    elif args.action=='finalize':finalize(folder)
    else:evaluate(folder,'trained',folder/'training_b/controller.pt','focus',args.workers)


if __name__=='__main__':main()
