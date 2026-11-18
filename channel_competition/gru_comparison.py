"""Small paired learning study: functional circuit versus ordinary GRU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from common.experiment import save_json
from common.go2.response import load_response
from channel_competition.bio_navigation import BioParameters
from channel_competition.fly_navigation import FlyMotionDirectionNetwork,FlyAdaptiveBodyNetwork,positive_parameter
from channel_competition.gru_navigation import DirectionalGRUNetwork,BodyAwareGRUNetwork
from channel_competition.bio_training import sample_world,rollout
from channel_competition.spatial_training import collect,ppo_update,random_streams
from channel_competition.mixed_training import MixedSequenceWorlds


def cases():
    """Authored development conflicts; only actor timing changes in the probe."""
    training=[];evaluation=[]
    for side in (1,-1):
        name='right' if side==1 else 'left'
        walls=[dict(name=f'wall_{j+1}',center=[4.4+2.2*j,side*(-1)**j*.95],
                    half_size=[.18,.9]) for j in range(2)]
        duration=3.4/.45;delay=7.-duration/2.
        actor=dict(name='crossing',center=[2.8,side*1.7],half_size=[.22,.28],
            motion=dict(times=[0.,delay,delay+duration],offsets=[[0.,0.],[0.,0.],[0.,-side*3.4]],repeat=False))
        for dynamic in (False,True):
            spec=dict(name=f'gru_{"conflict" if dynamic else "static"}_{name}',family='mixed' if dynamic else 'static',
                pattern='conflict' if dynamic else 'static',start=[0.,0.,0.],goal=[8.8,0.,0.],
                length=8.8,limits=[-1.5,10.1,-2.8,2.8],occlusion=True,objects=deepcopy(walls+([actor] if dynamic else [])))
            case=dict(seed=97100+(side<0),spec=spec)
            training.append(case)
            if dynamic:
                for shift in (0.,-2.,2.):
                    probe=deepcopy(case);probe['timing_shift_s']=shift
                    probe['evaluation_group']='nominal' if shift==0 else 'early' if shift<0 else 'late'
                    probe['spec']['name']+=f'_{probe["evaluation_group"]}'
                    probe['spec']['pattern']=probe['evaluation_group']
                    probe['spec']['objects'][-1]['motion']['times'][1:]=[t+shift for t in actor['motion']['times'][1:]]
                    evaluation.append(probe)
                probe=deepcopy(case);probe['evaluation_group']='four_static_transfer';probe['timing_shift_s']=0.
                probe['spec']['name']+= '_four_static_transfer';probe['spec']['pattern']='four_static_transfer'
                probe['spec']['objects'][-1:-1]=[dict(name=f'wall_{j+1}',center=[4.4+2.2*j,side*(-1)**j*.95],half_size=[.18,.9]) for j in (2,3)]
                probe['spec']['goal'][0]=13.2;probe['spec']['length']=13.2;probe['spec']['limits'][1]=14.5
                evaluation.append(probe)
    return training,evaluation


def prepare(folder,success_mode='obstacle_clearance'):
    from channel_competition.bio_experiment import snapshot
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    training,evaluation=cases()
    save_json(folder/'training_cases.json',training);save_json(folder/'evaluation_cases.json',evaluation)
    calibration=load_response();save_json(folder/'response.json',calibration)
    protocol=dict(seeds=[97121,97122,97123],methods=['bio','gru'],warmup=16,updates=32,batch=32,steps=320,
        success_mode=success_mode,
        probe_every=8,device='cuda',parameters=asdict(BioParameters(object_slots=8,forward_limit_mps=.9)),
        phase_span_s=.5,initial_motion_gain=24.,
        initialization='Both freshly initialized; no navigation checkpoint or historical trajectories copied. Circuit motion gain 24 is a disclosed initialization chosen in prior development.',
        shared='Causal perception, 64-direction field, MotionAnticipation code and initial parameters, body response, bounds, rewards, warmup, PPO, task/observation/motor RNG seeds.',
        frontend='MotionAnticipation is independently learnable in both methods at the same rate; representation code/information are shared, learned parameters may diverge.',
        exploration='Circuit retains its learned renewal intention and upstream motor noise; GRU uses ordinary Gaussian motor noise and recurrent memory. Motor std starts equal. This is a full-controller comparison, not an isolated recurrence ablation.',
        optimizer='Warmup Adam 0.0015, PPO Adam 0.0003, shared motion-encoding rate 0.003; same PPO clip/KL/epochs and gradient limits. Actual accepted optimizer steps are recorded.',
        reset_sampling='12.5% near-goal, 12.5% static, 75% full conflict. Same indexed world draws independent of optimizer RNG consumption.',
        evaluation='Nominal and actor schedules shifted by -2/+2 s on both mirrors for all seeds; four-static transfer on the first preselected seed only. Cases are authored development probes, not independent validation.',
        stopping='Fixed final update, no selection of best seed or checkpoint.',
        currency_cost=None)
    save_json(folder/'protocol.json',protocol);snapshot(folder)
    return protocol


def train_pair_member(folder,method,seed,resume_ppo=False):
    folder=Path(folder);plan=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    target=folder/f'{method}_s{seed}';target.mkdir(exist_ok=resume_ppo)
    torch.set_num_threads(2);torch.manual_seed(seed)
    device=plan['device'];p=BioParameters(**plan['parameters'])
    shared_body=plan.get('shared_body_motion',False)
    model=((FlyAdaptiveBodyNetwork(p) if method=='bio' else BodyAwareGRUNetwork(p)) if shared_body else
        (FlyMotionDirectionNetwork(p) if method=='bio' else DirectionalGRUNetwork(p))).to(device)
    if shared_body and method=='gru':
        reference=FlyAdaptiveBodyNetwork(p)
        common={k:v for k,v in reference.state_dict().items() if k in model.state_dict() and
            (k.startswith('anticipation.') or k in ('raw_body_extent','raw_motion_normalization','raw_motion_near_width','raw_body_motion_mix'))}
        model.load_state_dict(common,strict=False)
    if method=='bio':
        with torch.no_grad():model.raw_motion_goal.copy_(positive_parameter(plan['initial_motion_gain']).to(device))
    if plan.get('curriculum')=='short_avoidance':
        from channel_competition.gru_curriculum import AvoidanceCurriculum
        worlds=AvoidanceCurriculum(folder/'training_cases.json',None,device,plan['phase_span_s'])
    else:worlds=MixedSequenceWorlds(folder/'training_cases.json',None,device,plan['phase_span_s'])
    calibration=load_response(folder/'response.json')
    def gen(offset):return torch.Generator(device=device).manual_seed(seed+offset)
    def optimizer(rate):
        return torch.optim.Adam([dict(params=[v for k,v in model.named_parameters() if not k.startswith('anticipation.')],lr=rate),
                                 dict(params=model.anticipation.parameters(),lr=.003)])
    history=[];probes=[];began=time.perf_counter();updates=0;transitions=0;active=0;previous_wall=0.
    if resume_ppo:
        checkpoint=torch.load(target/'before_ppo.pt',map_location=device,weights_only=False)
        model.load_state_dict(checkpoint['model'])
        history=json.loads((target/'learning.json').read_text(encoding='utf-8'))
        if any(row['stage']=='ppo' for row in history):
            raise ValueError('Warmup resume is only for runs interrupted before their first PPO update.')
        cost=checkpoint['training'];updates=cost['new_optimizer_steps'];transitions=cost['proxy_transitions']
        active=cost['active_proxy_transitions'];previous_wall=cost['wall_seconds']
    def save(name):
        costs=dict(seed=seed,method=method,new_optimizer_steps=updates,proxy_transitions=transitions,
            active_proxy_transitions=active,wall_seconds=previous_wall+time.perf_counter()-began,physical_episodes=0,
            initialization='fresh; no transferred navigation weights',currency_cost=None)
        torch.save(dict(architecture=model.architecture,parameters=asdict(p),model=model.state_dict(),training=costs),target/name)
        save_json(target/'learning.json',history);save_json(target/'probes.json',probes)
        save_json(target/'completion.json',costs)
    def probe(update):
        world=worlds.sample(32,gen(9000),calibration)
        world['success_mode']=plan.get('success_mode','goal_marker_overlap')
        _,metrics=collect(model,world,plan['steps'],gen(9100),stochastic=False,streams=random_streams(seed+9200,device))
        probes.append(dict(ppo_update=update,**metrics))
        print(method,seed,'probe',update,'success',round(metrics['proxy_success_fraction'],3),
              'conflict',round(metrics['subtasks']['mixed_full']['proxy_success_fraction'],3),
              'wall_s',round(time.perf_counter()-began,1),flush=True)
    save_json(target/'budget.json',model.budget())
    if not resume_ppo:save('initial.pt')
    opt=optimizer(.0015)
    for i in range(0 if resume_ppo else plan['warmup']):
        world=sample_world(plan['batch'],device,gen(1000+i),'motor',calibration)
        world['success_mode']=plan.get('success_mode','goal_marker_overlap')
        opt.zero_grad(set_to_none=True)
        loss,metrics=rollout(model,world,96,gen(2000+i),gradient_window=32)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step();updates+=1;transitions+=plan['batch']*96;active+=metrics['active_proxy_transitions']
        history.append(dict(stage='warmup',update=i+1,**metrics))
        if (i+1)%4==0:print(method,seed,'warmup',i+1,'arrival',round(metrics['proxy_arrival_fraction'],3),flush=True)
    if not resume_ppo:save('before_ppo.pt')
    probe(0);opt=optimizer(.0003)
    for i in range(plan['updates']):
        options=dict(mixed_fraction=0. if i<4 else .5) if plan.get('curriculum')=='short_avoidance' else {}
        world=worlds.sample(plan['batch'],gen(3000+i),calibration,**options)
        world['success_mode']=plan.get('success_mode','goal_marker_overlap')
        data,metrics=collect(model,world,plan['steps'],gen(4000+i),intent_exploration='renewal',
                             streams=random_streams(seed+5000+i,device))
        learning=ppo_update(model,opt,data,gen(6000+i))
        updates+=learning['optimizer_steps'];transitions+=plan['batch']*plan['steps'];active+=metrics['active_proxy_transitions']
        history.append(dict(stage='ppo',update=i+1,**metrics,**learning))
        if (i+1)%plan['probe_every']==0:
            probe(i+1);save('controller.pt')
        elif (i+1)%4==0:
            print(method,seed,'ppo',i+1,'active',metrics['active_proxy_transitions'],
                  'wall_s',round(time.perf_counter()-began,1),flush=True)
    save('controller.pt')


def physical_job(job):
    from channel_competition.bio_simulation import navigate
    from channel_competition.evaluation import motion_metrics
    folder,case,plan,method,seed=job
    row=navigate((folder,case['spec'],case['seed'],plan,None,True))
    row.update(comparison_method=method,training_seed=seed,evaluation_group=case['evaluation_group'],
               timing_shift_s=case['timing_shift_s'],motion_quality=motion_metrics(row))
    with np.load(row['source']) as a:
        width=50
        distance=np.linalg.norm(a['pose'][:,:2]-np.array(case['spec']['goal'])[:2],axis=-1)
        displacement=np.linalg.norm(a['pose'][width:,:2]-a['pose'][:-width,:2],axis=-1)
        slow=(displacement<.06)&(distance[width:]>1.)
        edges=np.diff(np.r_[False,slow,False].astype(int))
        durations=(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1))*.02
        row['low_progress_far_s']=float(slow.sum()*.02)
        row['longest_low_progress_far_s']=float(durations.max()) if len(durations) else 0.
        row['minimum_goal_distance_m']=float(distance.min())
        row['low_progress_scope']='1 s windows with net XY displacement <6 cm and goal distance >1 m; includes deliberate yielding, not an extra success/failure gate.'
        row['encounters']={}
        for obj in case['spec']['objects']:
            if 'motion' not in obj:continue
            j=row['object_names'].index(obj['name'])
            positions=a['object_centers'][:,j]
            distance_to_actor=np.linalg.norm(a['pose'][:,:2]-positions,axis=-1)
            i=int(distance_to_actor.argmin())
            speed=np.linalg.norm(positions[min(i+1,len(positions)-1)]-positions[max(i-1,0)])/(.02*(min(i+1,len(positions)-1)-max(i-1,0)))
            row['encounters'][obj['name']]=dict(minimum_center_distance_m=float(distance_to_actor[i]),
                closest_time_s=float(a['time'][i]+.02),actor_speed_at_closest_mps=float(speed),
                robot_speed_at_closest_mps=float(a['true_speed_mps'][i]))
    save_json(Path(row['source']).with_suffix('.json'),row)
    return row


def evaluate(folder,workers=3,method_filter=None,seed_filter=None):
    from channel_competition.bio_simulation import protocol
    folder=Path(folder);plan=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    probes=json.loads((folder/'evaluation_cases.json').read_text(encoding='utf-8'))
    saved=folder/'physical_episodes.json'
    rows=json.loads(saved.read_text(encoding='utf-8')) if saved.exists() else []
    completed={(r['comparison_method'],r['training_seed'],r['task']) for r in rows}
    jobs=[]
    for seed in plan['seeds']:
        if seed_filter is not None and seed!=seed_filter:continue
        for method in plan['methods']:
            if method_filter is not None and method!=method_filter:continue
            checkpoint=folder/f'{method}_s{seed}'/'controller.pt'
            progress=json.loads((checkpoint.parent/'probes.json').read_text(encoding='utf-8'))
            if progress[-1]['ppo_update']!=plan['updates']:
                raise RuntimeError(f'{method} seed {seed} has not finished the specified training budget')
            target=checkpoint.parent/'physics';target.mkdir(exist_ok=True)
            physical=protocol();physical.update(bio_checkpoint=str(checkpoint.resolve()),deadline_s=40.,sampling_mode='deployment')
            physical['success_mode']=plan.get('success_mode','goal_marker_overlap')
            for case in probes:
                if case['evaluation_group']=='four_static_transfer' and seed!=plan['seeds'][0]:continue
                if (method,seed,case['spec']['name']) in completed:continue
                current=deepcopy(physical)
                if case['evaluation_group']=='four_static_transfer':current['deadline_s']=55.
                jobs.append((target,case,current,method,seed))
    save_json(folder/'physical_protocol.json',dict(jobs=len(jobs)+len(rows),previously_completed=len(rows),workers=workers,
        deadline_s=40.,four_static_deadline_s=55.,same_environment_seeds=True,
        sensory_scope='Same seed is not a claim of identical visibility-dependent sensor samples along different paths.',
        success='True center within 8 cm; no contact, boundary or excessive tilt. No speed or dwell requirement.',
        contact='1 kHz MuJoCo obstacle contacts; conservative envelope warnings are separate.'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(physical_job,jobs):
            rows.append(row);save_json(folder/'physical_episodes.json',rows)
    return rows


def report(folder):
    folder=Path(folder);plan=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    rows=json.loads((folder/'physical_episodes.json').read_text(encoding='utf-8'))
    runs=[];summary=[]
    for method in plan['methods']:
        for seed in plan['seeds']:
            target=folder/f'{method}_s{seed}'
            learning=json.loads((target/'learning.json').read_text(encoding='utf-8'))
            probes=json.loads((target/'probes.json').read_text(encoding='utf-8'))
            metric='proxy_success_fraction' if 'proxy_success_fraction' in probes[0] else 'proxy_arrival_fraction'
            successes=[p['ppo_update'] for p in probes if p['subtasks']['mixed_full'][metric]>0]
            runs.append(dict(method=method,seed=seed,budget=json.loads((target/'budget.json').read_text(encoding='utf-8')),
                costs=json.loads((target/'completion.json').read_text(encoding='utf-8')),
                first_probe_with_conflict_success=successes[0] if successes else None,
                deployment_probes=probes,training_conflict_successes=sum(
                    p['subtasks']['mixed_full'][metric]*p['subtasks']['mixed_full']['count']
                    for p in learning if p['stage']=='ppo'),
                scope='Probe 0 follows 16 common warmup updates; later probes are fixed, not checkpoint selection.'))
        for group in ('nominal','early','late','four_static_transfer'):
            selected=[r for r in rows if r['comparison_method']==method and r['evaluation_group']==group]
            safe=[r for r in selected if r['physical_event_free_completed']]
            moving_names={obj['name'] for r in selected for obj in r['spec']['objects'] if 'motion' in obj}
            summary.append(dict(method=method,group=group,episodes=len(selected),safe_completed=len(safe),
                all_objects_passed_without_prior_event=sum(all(r['motion_quality']['safe_prefix_object_passages'].values()) for r in selected),
                collided=sum(r['collision'] for r in selected),boundary=sum(r['footprint_boundary_violation'] for r in selected),
                dynamic_contact_episodes=sum(any(moving_names.intersection(e['pair']) for e in r['contact_events']) for r in selected),
                actor_moving_at_closest_episodes=sum(any(e['actor_speed_at_closest_mps']>.01 for e in r['encounters'].values()) for r in selected),
                tilt=sum(r['tilt_violation'] for r in selected),
                mean_success_time_s=float(np.mean([r['elapsed_s'] for r in safe])) if safe else None,
                mean_low_progress_far_s=float(np.mean([r['low_progress_far_s'] for r in selected])),
                mean_longest_low_progress_far_s=float(np.mean([r['longest_low_progress_far_s'] for r in selected])),
                mean_minimum_goal_distance_m=float(np.mean([r['minimum_goal_distance_m'] for r in selected])),
                mean_path_length_m=float(np.mean([r['path_length_m'] for r in selected])),
                deadline_penalized_time_s=float(np.mean([r['elapsed_s'] if r['physical_event_free_completed'] else
                    (55. if group=='four_static_transfer' else 40.) for r in selected]))))
    videos={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in
            (folder/'video').glob('*.json') if p.stem in ('bio','gru','comparison')}
    audits={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in (folder/'video').glob('*_audit.json')}
    result=dict(scope='Paired development comparison, not independent validation or isolated recurrence attribution.',
        protocol=plan,runs=runs,physical_summary=summary,physical_episodes=rows,
        illustration=dict(selection='First preselected training seed 97121, right nominal case; no best-seed selection.',
                          videos=videos,offline_geometry_audits=audits),
        costs=dict(physical_episodes=len(rows),physical_simulated_seconds=sum(r['simulated_seconds'] for r in rows),
            physical_worker_wall_seconds=sum(r['wall_seconds'] for r in rows),
            new_optimizer_steps=sum(r['costs']['new_optimizer_steps'] for r in runs),
            training_proxy_transitions=sum(r['costs']['proxy_transitions'] for r in runs),
            active_training_proxy_transitions=sum(r['costs']['active_proxy_transitions'] for r in runs),
            summed_training_wall_seconds=sum(r['costs']['wall_seconds'] for r in runs),
            probe_episodes=len(runs)*5*32,probe_capacity_transitions=len(runs)*5*32*plan['steps'],
            render_wall_seconds=sum(v['render_wall_seconds'] for v in videos.values()),
            rendered_episodes=sum(k!='comparison' for k in videos),offline_geometry_audits=len(audits),
            render_physical_reexecutions=0,currency_cost=None))
    save_json(folder/'comparison.json',result)
    learning_figure(runs,folder/'learning.png')
    trajectory_figure(rows,folder/'trajectories.png')
    print(json.dumps(summary),flush=True)
    return result


def learning_figure(runs,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for method,label,colour in (('bio','Functional circuit','#168c94'),('gru','GRU','#bd5a28')):
        selected=[r for r in runs if r['method']==method]
        x=[p['ppo_update'] for p in selected[0]['deployment_probes']]
        metric='proxy_success_fraction' if 'proxy_success_fraction' in selected[0]['deployment_probes'][0] else 'proxy_arrival_fraction'
        curves=[np.array([[p['subtasks']['mixed_full'][metric],
            p['subtasks']['mixed_full']['safety_failure_fraction'],
            p['subtasks']['mixed_full']['mean_final_distance_m']] for p in r['deployment_probes']]) for r in selected]
        values=np.stack(curves)
        for j,ax in enumerate(axes):
            for curve in curves:ax.plot(x,curve[:,j],color=colour,alpha=.25,linewidth=1.)
            ax.plot(x,values[:,:,j].mean(0),'o-',color=colour,label=label,linewidth=2.)
    for ax,title in zip(axes,('Proxy conflict completion','Proxy penetration / boundary failure','Remaining goal distance (m)')):
        ax.set_title(title,fontsize=11);ax.set_xlabel('PPO collection updates');ax.grid(alpha=.2)
    axes[0].set_ylim(-.02,1.02);axes[1].set_ylim(-.02,1.02);axes[0].legend(frameon=False)
    fig.suptitle('Paired development study: 3 seeds; update 0 follows 16 common warmup updates',fontsize=12)
    fig.savefig(output,dpi=160);fig.savefig(Path(output).with_suffix('.svg'));plt.close(fig)


def trajectory_figure(rows,output):
    """All training seeds on the paired physical timing probes, including failures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(2,3,figsize=(14,6),layout='constrained')
    colours={'bio':'#168c94','gru':'#bd5a28'}
    seeds=sorted({r['training_seed'] for r in rows});styles=['-','--',':']
    for side,axis_row in zip(('right','left'),axes):
        for group,ax in zip(('early','nominal','late'),axis_row):
            selected=[r for r in rows if r['evaluation_group']==group and f'_{side}_' in r['task']]
            spec=selected[0]['spec']
            for obj in spec['objects']:
                center=np.array(obj['center']);half=np.array(obj['half_size'])
                if 'motion' in obj:
                    track=center+np.array(obj['motion']['offsets'])
                    ax.plot(track[:,0],track[:,1],color='#617ab0',linewidth=3,alpha=.35)
                else:ax.add_patch(Rectangle(center-half,*(2*half),color='#6b7078',alpha=.7))
            for row in selected:
                with np.load(row['source']) as a:path=a['pose'][:,:2]
                ax.plot(path[:,0],path[:,1],color=colours[row['comparison_method']],
                        linestyle=styles[seeds.index(row['training_seed'])],linewidth=1.5,alpha=.85)
                ax.plot(*path[-1],marker='s',color=colours[row['comparison_method']],markersize=4)
            ax.plot(*spec['start'][:2],'ko',markersize=4);ax.plot(*spec['goal'][:2],'*',color='#508a34',markersize=12)
            ax.set_title(f'{side.capitalize()} mirror | {group}');ax.set_aspect('equal')
            ax.set_xlim(spec['limits'][:2]);ax.set_ylim(spec['limits'][2:]);ax.grid(alpha=.15)
            ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    handles=[Line2D([0],[0],color=colours[m],label=label) for m,label in (('bio','Functional circuit'),('gru','GRU'))]
    handles += [Line2D([0],[0],color='grey',linestyle=style,label=f'Seed {seed}') for seed,style in zip(seeds,styles)]
    fig.legend(handles=handles,loc='outside lower center',ncols=5,frameon=False)
    fig.suptitle('All 36 physical timing probes | squares: episode end | blue segment: moving obstacle path',fontsize=13)
    fig.savefig(output,dpi=160);fig.savefig(Path(output).with_suffix('.svg'));plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','train','evaluate','report'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--method',choices=('bio','gru'));parser.add_argument('--seed',type=int)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume-ppo',action='store_true',help='Reuse saved warmup after an interruption before PPO update one.')
    parser.add_argument('--success-mode',choices=('obstacle_clearance','goal_marker_overlap'),default='obstacle_clearance',
        help='New runs use avoidance; marker mode is only for explicit historical reproduction.')
    args=parser.parse_args()
    if args.phase=='prepare':prepare(args.output,args.success_mode)
    elif args.phase=='train':train_pair_member(args.output,args.method,args.seed,args.resume_ppo)
    elif args.phase=='evaluate':evaluate(args.output,args.workers,args.method,args.seed)
    else:report(args.output)


if __name__=='__main__':main()
