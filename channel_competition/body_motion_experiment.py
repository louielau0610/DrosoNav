"""Bounded turning-body repair, learning and controller comparison development."""
import argparse
from dataclasses import asdict
from pathlib import Path
import shutil

import numpy as np
import torch

from common.experiment import save_json
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_simulation import protocol
from channel_competition.complex_repair import read,run
from channel_competition.fly_navigation import turning_relative_projection

ROOT=Path('channel_competition/results/body_motion_01')
PREVIOUS=Path('channel_competition/results/complex_repair_01')
FOCUS=['oncoming_6s2d_right','oncoming_6s2d_left','five_mixed_normal_left',
       'five_mixed_normal_right','five_mixed_phase_plus2_left','five_mixed_phase_plus2_right']
COMPARISON_LABELS=dict(ours_speed08='功能网络 v15',gru_latest='普通 GRU v2',
    astar_dynamic_mppi='A*＋动态 MPPI',astar_dwa='A*＋DWA',sea_nav='SEA-Nav')


def prepare_pair(folder):
    """One fresh paired seed, shared sensory fields, fixed short curriculum."""
    from common.go2.response import load_response
    from channel_competition.bio_navigation import BioParameters
    from channel_competition.bio_experiment import snapshot
    target=folder/'paired';target.mkdir(parents=True,exist_ok=False)
    shutil.copy2(folder/'short_cases.json',target/'training_cases.json')
    save_json(target/'response.json',load_response())
    save_json(target/'protocol.json',dict(seeds=[111721],methods=['bio','gru'],
        warmup=8,updates=24,batch=32,steps=400,probe_every=8,device='cuda',
        parameters=asdict(BioParameters(object_slots=8,forward_limit_mps=.9)),
        success_mode='obstacle_clearance',shared_body_motion=True,curriculum='short_avoidance',
        initial_motion_gain=24.,phase_span_s=.5,
        initialization='Fresh v17 functional network and GRU v2; identical initial shared sensory parameters. No trained navigation weights transferred. Motion-to-goal gain 24 is prior development initialization.',
        sensory='Shared directional, body/map extent, frontal motion context, normalized signed velocity and turning-body approach code. Both frontends learn independently.',
        reset_sampling='First four PPO updates: only one-wall tasks. Then 50% one-wall and 50% four short mixed tasks. Same indexed task/noise streams and body response.',
        exploration='Functional network retains renewal intention and upstream motor noise; ordinary GRU uses Gaussian motor noise. This remains a full-controller learning comparison.',
        stopping='One preselected seed; fixed final update 24. No best-checkpoint or best-seed selection.',
        physical='Both final controllers on the same six short tasks, object-axis heading cue and aligned start, deadline 60 s. Development only.',
        scope='Step 3 paired learning; no step-4 mechanism or generalization experiment.',currency_cost=None))
    snapshot(target)
    print('Prepared fresh paired learning:',target,flush=True)


def calibrate_mix(folder,workers):
    """One bounded scalar calibration after full-strength coupling regressed."""
    names=['oncoming_6s2d_right','five_mixed_normal_left',
           'five_mixed_phase_plus2_left','five_mixed_normal_right']
    values=(.01,.05,.10)
    save_json(folder/'mix_calibration.json',dict(parameter='sigmoid(raw_body_motion_mix)',
        values=values,cases=names,source='initial v15 tensors plus v17 sensory coupling',
        selection='Rank four-case safe completions, then fewer contacts and map violations; ties retain smaller new coupling. Check the remaining two mirrors before full retention.',
        scope='Development scalar calibration, not gradient learning or an independent ablation. No other parameter/reward/body changes.'))
    rows=[]
    for value in values:
        stage=f'mix_{round(value*100):02}'
        target=folder/stage;target.mkdir(exist_ok=True)
        payload=torch.load(folder/'adaptive.pt',map_location='cpu',weights_only=False)
        payload['model']['raw_body_motion_mix']=torch.logit(torch.tensor(value))
        payload['adaptation']=f'v15 tensors with turning-body sensory coupling {value}; zero new gradient updates.'
        checkpoint=target/'controller.pt';torch.save(payload,checkpoint)
        run(folder,stage,names,checkpoint,workers,heading_cue='object_axis')
        episodes=read(target/'episodes.json')
        rows.append(dict(stage=stage,mix=value,safe=sum(r['safe_completed'] for r in episodes),
            contacts=sum(r['collision_before_completion'] for r in episodes),
            boundary=sum(r['footprint_boundary_violation'] for r in episodes)))
        save_json(folder/'mix_results.json',rows)


def prepare_comparison(folder):
    """Freeze eight development tasks while the fresh GRU finishes learning."""
    from channel_competition.bio_experiment import snapshot
    from channel_competition.five_method_comparison import METHODS,SEA_MODEL,MODEL_ROOT
    target=folder/'comparison';resources=target/'resources'
    resources.mkdir(parents=True,exist_ok=False)
    for source,name in ((MODEL_ROOT/'response.json','response.json'),
                        (MODEL_ROOT/'dynamic_mppi_parameters.json','baseline_parameters.json')):
        shutil.copy2(source,resources/name)
    names=FOCUS+['long_5s3d_right','long_5s3d_left']
    tasks=read(folder/'cases.json')+read(folder/'retention_cases.json')
    save_json(target/'cases.json',[next(c for c in tasks if c['spec']['name']==name) for name in names])
    save_json(target/'protocol.json',dict(platform='Go2',deadline_s=110.,methods=METHODS,
        method_labels=COMPARISON_LABELS,evidence_name='body_motion_01_comparison',
        success_mode='obstacle_clearance',heading_cue='object_axis',align_start_after_warmup=True,
        expected_obstacle_episodes=40,sea_checkpoint=str(SEA_MODEL.resolve()),
        success='Obstacle-region passage without prior actual contact, map crossing or excessive tilt. Goal arrival and stopping do not count.',
        selection='Six focused dynamic cases plus both long 5-static/3-dynamic mirrors, fixed before this five-method batch.',
        neural='Freeze final selected repair and fixed-final fresh GRU before their physical runs; classical/SEA jobs can start independently.',
        checkpoint_sources={},pending_neural_resources=True,
        inputs='Four track-based controllers share causal object-axis heading/tracking. SEA retains native rays, its existing localization interface, lateral action and inline CBF. Equal seeds do not imply identical observations along different trajectories.',
        computation='Parallel workers; measured timings may contend. No computation delay is injected into physics. SEA runs at 50 Hz, others at 10 Hz.',
        comparison='Editable development capability comparison. Training histories and SEA information/action interfaces differ; no structure-only, generalization or SOTA claim.',
        video=dict(case='five_mixed_normal_right',selection='Fixed before results',playback_speed=1.,
            failure_tail='Full recorded episode, including contacts; hold finished panels at the common clock.'),
        scope='User steps 1-3 only; step 4 is not run.',currency_cost=None))
    snapshot(target)
    print('Prepared eight-case five-method comparison:',target,flush=True)


def evaluate_pair(folder,method,workers):
    from channel_competition.bio_experiment import execute
    checkpoint=folder/'paired'/f'{method}_s111721'/'controller.pt'
    return execute(folder/'paired'/f'{method}_physical',checkpoint,workers=workers,
        deadline=60.,cases_file=folder/'short_cases.json',heading_cue='object_axis',align_start=True)


def finalize(folder):
    """Retain negative candidates and separate training from reused evaluation."""
    from channel_competition.five_method_comparison import report
    from channel_competition.bio_experiment import snapshot
    comparison=report(folder/'comparison')
    paired={};published=Path('channel_competition/models/body_motion_01')
    published.mkdir(parents=True,exist_ok=True)
    def compact(row):
        result={key:row.get(key) for key in ('task','seed','safe_completed','collision_free_completed',
            'collision_before_completion','footprint_boundary_violation','tilt_violation','obstacle_passage_s','elapsed_s','source')}
        result['first_contact']=row['contact_events'][0] if row['contact_events'] else None
        return result
    for method in ('bio','gru'):
        target=folder/'paired'/f'{method}_s111721'
        rows=read(folder/'paired'/f'{method}_physical'/'episodes.json')
        groups={}
        for family in ('static','mixed'):
            group=[r for r in rows if r['spec']['family']==family]
            groups[family]=dict(episodes=len(group),safe=sum(r['safe_completed'] for r in group),
                collision_free=sum(r['collision_free_completed'] for r in group),contacts=sum(r['collision'] for r in group))
        paired[method]=dict(cost=read(target/'completion.json'),budget=read(target/'budget.json'),
            learning=read(target/'learning.json'),probes=read(target/'probes.json'),
            physical_groups=groups,physical_episodes=[compact(r) for r in rows])
        shutil.copy2(target/'controller.pt',published/f'{method}_s111721.pt')
    physical={}
    for path in folder.rglob('episodes.json'):
        for row in read(path):
            source=Path(row['source']).resolve()
            if source.is_relative_to(folder.resolve()):physical[str(source)]=row
    physical_cost=read(folder/'physical_ppo/completion.json')
    training=read(folder/'physical_training_tasks.json')
    counts={name:dict(successes=sum(r['safe'] for r in training if r['task']==name),
        episodes=sum(r['task']==name for r in training)) for name in sorted({r['task'] for r in training})}
    result=dict(date='2026-11-17',scope=read(folder/'scope.json'),
        selection=dict(checkpoint='channel_competition/models/complex_repair_candidate.pt',architecture='fly_circuit_v15',
            changed=False,reason='No new turning-body candidate improved the six focused tasks without regression. Retain v15; all negative candidates remain recorded.',
            previous_focus_safe=[3,6],previous_full_development_safe=[15,18],new_full_18_retest=False),
        diagnosis=read(folder/'diagnosis_summary.json'),repair_trials=read(folder/'repair_summary.json'),
        scalar_calibration=read(folder/'mix_calibration.json'),
        targeted_physical_learning=dict(cost=physical_cost,task_counts=counts,
            result='Full-strength v16: focused deterministic deployment 2/6 before and 3/6 after eight updates, still no improvement over v15. The four short mixed tasks already succeeded throughout collection; no demonstrated short-task learning gain.'),
        paired_protocol=read(folder/'paired/protocol.json'),paired=paired,
        training_interruption=read(folder/'paired/interruption.json'),
        progress_metric_fix=read(folder/'progress_metric_fix.json'),
        comparison=dict(protocol=comparison['protocol'],summary=comparison['summary'],
            episodes=[dict(comparison_method=r['comparison_method'],**compact(r)) for r in comparison['episodes']],
            costs=comparison['costs'],illustration=comparison['illustration']),
        fixes=['PPO preserves and masks a partial final gradient window; no discarded final rewards.',
            'Physical training accepts explicit object-axis heading and aligned starts.',
            'GRU v2 receives the same body/map and normalized motion sensory information as v17.',
            'Physical GRU exploration records sampled motor latents and recurrent state for exact likelihood replay.',
            'Barrier progress uses the same task-axis tail clearance as completion, without a stale extra 5 cm.',
            'SEA uses the same explicit initial alignment option; native ray/CBF/lateral interfaces remain.',
            'Comparison reporting separates reused episodes, real contact and map violation.'],
        verification=dict(targeted_unit_tests=24,old_snapshot_replays=9,old_snapshot_maximum_command_error=0.,
            physical_gru_replay=read(folder/'gru_motor_replay/replay.json')),
        costs=dict(new_physical_episodes=len(physical),reused_comparison_episodes=8,
            new_optimizer_steps=physical_cost['new_optimizer_steps']+sum(p['cost']['new_optimizer_steps'] for p in paired.values()),
            new_simulated_seconds=sum(r['simulated_seconds'] for r in physical.values()),
            new_worker_wall_seconds=sum(r['wall_seconds'] for r in physical.values()),
            per_method_proxy_learning_transitions={m:p['cost']['proxy_transitions'] for m,p in paired.items()},
            per_method_fixed_probe_transitions=4*32*400,
            per_method_failed_collection_and_probe_transitions=2*32*400,
            per_method_posthoc_progress_probe_transitions=32*400,
            render_wall_seconds=comparison['costs']['render_wall_seconds'],
            discarded_label_render_wall_seconds=sum(read(p)['render_wall_seconds'] for p in
                (folder/'comparison/video').glob('comparison_before_*.json')),
            currency_cost=None),
        interpretation='More accurate selected relative-motion predictions did not yield robust avoidance. New risk mainly increased neural inhibition; complete crossings remain unlearned in the fresh paired proxy runs. This is development evidence, not proof of one causal mechanism or a biological architecture advantage.',
        deferred='User step 4, additional seeds, exploration-time matching and formal mechanism/generalization tests were not run.')
    cases=dict(short=read(folder/'short_cases.json'),physical_training=read(folder/'training_cases.json'),
        comparison=read(folder/'comparison/cases.json'))
    save_json(Path('channel_competition/evidence/body_motion_01_cases.json'),cases)
    save_json(folder/'report.json',result)
    save_json(Path('channel_competition/evidence/body_motion_01.json'),result)
    save_json(published/'protocol.json',dict(protocol=result['paired_protocol'],
        costs={m:p['cost'] for m,p in paired.items()},physical={m:p['physical_groups'] for m,p in paired.items()},
        selection='Fixed final paired controllers, not replacements for mature v15; no architecture advantage established.'))
    snapshot(folder/'final_source')
    print('Completed steps 1-3:',result['costs'],flush=True)
    return result


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=False)
    for name in ('cases.json','retention_cases.json'):
        shutil.copy2(PREVIOUS/name,folder/name)
    source=Path('channel_competition/models/complex_repair_candidate.pt')
    shutil.copy2(source,folder/'initial.pt')
    payload=torch.load(source,map_location='cpu',weights_only=False)
    payload['architecture']='fly_circuit_v16'
    payload['adaptation']='Same v15 tensors; measured self-turning and body extent enter motion approach populations. No new gradient updates.'
    model_from_checkpoint(payload)
    torch.save(payload,folder/'turning.pt')
    plan=protocol('object_axis');plan.update(deadline_s=110.,align_start_after_warmup=True,
        bio_checkpoint=str((folder/'turning.pt').resolve()),sampling_mode='deployment')
    save_json(folder/'protocol.json',plan)
    save_json(folder/'scope.json',dict(source=str(source),focus_cases=FOCUS,
        user_scope='Execute steps 1, 2 and 3: repair, targeted learning, matched GRU input and five-controller comparison. No step-4 mechanism experiments.',
        comparison='Editable development cases; previous v15 results reused. No independent generalization or structure-only claim.',
        selected_changes='Short-horizon relative body motion, then fresh learning. No planner or neural action override.'))


@torch.no_grad()
def diagnose(folder):
    torch.set_num_threads(1)
    old=model_from_checkpoint(torch.load(folder/'initial.pt',weights_only=False)).eval()
    new=model_from_checkpoint(torch.load(folder/'turning.pt',weights_only=False)).eval()
    rows=read(PREVIOUS/'final/episodes.json');result=[]
    for row in rows:
        if row['safe_completed']:continue
        trace=read(row['controller']['trace']);event=row['contact_events'][0]
        stop=event['physics_time_s'];target=event['pair'][1]
        if target not in row['object_names']:target=event['pair'][0]
        with np.load(row['source']) as a:
            saved={k:a[k] for k in ('time','pose','object_centers')}
        snapshots=[]
        for offset in (2.,.6,.1):
            i=max(j for j,x in enumerate(trace) if x['time_s']<=stop-offset)
            point=trace[i];ego=torch.tensor([point['observation']]);objects=torch.tensor([point['objects']])
            state=tuple(torch.tensor([trace[i-1][k]]) for k in ('fast','adaptation','sustained','intent'))
            options=dict(with_value=False,intent=torch.tensor([point['intent']]))
            outputs={}
            for label,model in [('v15',old),('turning_body',new)]:
                mean,_,_,neural=model.policy(ego,objects,state,**options)
                outputs[label]=dict(command=model.motor_command(mean,neural)[0].tolist(),
                    brake=neural['anticipated_brake'][0].tolist(),
                    goal_degrees=float(torch.rad2deg(torch.atan2(neural['local_goal_direction'][0,1],neural['local_goal_direction'][0,0]))))
            error=float(np.max(abs(np.asarray(outputs['v15']['command'])-point['command'])))
            predictions=[]
            if target in point['object_identities']:
                j=point['object_identities'].index(target);item=objects[:,j:j+1]
                lag=ego.new_tensor([.2,.5,1.])
                center=item[...,:2]*4.+item[...,2:4]*1.2*item[...,5,None]*2.
                projected=center[:,:,None]+item[...,2:4,None].transpose(-1,-2)*1.2*lag[None,None,:,None]
                curved,_=turning_relative_projection(projected,ego[:,4]*.75,ego[:,5]*1.1,lag)
                linear=projected-torch.stack((ego[:,4]*.75,torch.zeros(1)),-1)[:,None,None]*lag[None,None,:,None]
                for k,delay in enumerate(lag.tolist()):
                    time=point['time_s']+delay
                    if time>=stop:continue
                    index=int(np.argmin(abs(saved['time']+.02-time)))
                    pose=saved['pose'][index];delta=saved['object_centers'][index,row['object_names'].index(target)]-pose[:2]
                    c,s=np.cos(pose[2]),np.sin(pose[2]);actual=np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]])
                    predictions.append(dict(horizon_s=delay,linear_error_m=float(np.linalg.norm(linear[0,0,k].numpy()-actual)),
                        turning_error_m=float(np.linalg.norm(curved[0,0,k].numpy()-actual))))
            snapshots.append(dict(time_s=point['time_s'],replay_error=error,outputs=outputs,relative_prediction=predictions))
        result.append(dict(task=row['task'],first_contact_s=stop,snapshots=snapshots))
    save_json(folder/'diagnosis.json',dict(episodes=result,new_physical_episodes=0,new_gradient_steps=0,
        scope='Measured current-twist forecast vs recorded future body-relative object centers strictly before first contact. Truth is offline evaluation only; small selected snapshots do not prove closed-loop repair.'))
    for row in result:
        points=[x for s in row['snapshots'] for x in s['relative_prediction']]
        print(row['task'],'forecast error linear/turning',*[round(np.mean([x[k] for x in points]),3) for k in ('linear_error_m','turning_error_m')],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','prepare-pair','prepare-comparison','evaluate-pair','finalize','calibrate-mix','diagnose','run'])
    p.add_argument('--output',type=Path,default=ROOT);p.add_argument('--stage',default='turning')
    p.add_argument('--checkpoint',type=Path);p.add_argument('--all',action='store_true');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--method',choices=['bio','gru'])
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output)
    elif a.action=='prepare-pair':prepare_pair(a.output)
    elif a.action=='prepare-comparison':prepare_comparison(a.output)
    elif a.action=='evaluate-pair':evaluate_pair(a.output,a.method,a.workers)
    elif a.action=='finalize':finalize(a.output)
    elif a.action=='calibrate-mix':calibrate_mix(a.output,a.workers)
    elif a.action=='diagnose':diagnose(a.output)
    else:
        names=[c['spec']['name'] for c in read(a.output/'cases.json')+read(a.output/'retention_cases.json')] if a.all else FOCUS
        checkpoint=a.checkpoint or a.output/'turning.pt'
        target=a.output/a.stage;target.mkdir(exist_ok=True)
        if checkpoint.resolve()!=(target/'controller.pt').resolve():shutil.copy2(checkpoint,target/'controller.pt')
        run(a.output,a.stage,names,checkpoint,a.workers,heading_cue='object_axis')


if __name__=='__main__':main()
