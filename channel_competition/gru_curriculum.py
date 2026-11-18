"""Bounded paired follow-up: deadline diagnosis and one-wall conflict learning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from common.experiment import save_json
from common.go2.geometry import footprint_boundary_clearance
from common.go2.response import load_response
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_training import sample_world
from channel_competition.gru_comparison import physical_job
from channel_competition.mixed_training import MixedSequenceWorlds
from channel_competition.spatial_training import collect, ppo_update, random_streams


WARMUP_MODELS = Path('channel_competition/models/gru_curriculum_01')
SEED = 97121


def short_cases():
    """Authored development curriculum; one continuous crossing and one wall."""
    cases = []
    for side in (1, -1):
        name = 'right' if side == 1 else 'left'
        wall = dict(name='wall_1', center=[2.9, side*.65], half_size=[.16, .65])
        actor = dict(name='crossing', center=[1.4, side*2.4], half_size=[.22, .28],
            motion=dict(times=[0., 20.], offsets=[[0., 0.], [0., -side*6.]], repeat=False))
        for dynamic in (False, True):
            spec = dict(name=f'short_{"conflict" if dynamic else "static"}_{name}',
                family='mixed' if dynamic else 'static', pattern='short_conflict',
                start=[0., 0., 0.], goal=[4.8, 0., 0.], length=4.8,
                limits=[-1.5, 6.1, -2.8, 2.8], occlusion=True,
                objects=deepcopy([wall]+([actor] if dynamic else [])))
            cases.append(dict(seed=97200+(side < 0), spec=spec,
                evaluation_group='short_conflict', timing_shift_s=0.))
    return cases


class AvoidanceCurriculum(MixedSequenceWorlds):
    """No empty arrival resets: one wall first, then wall/crossing mixtures."""
    def sample(self,batch,generator,calibration,mixed_fraction=.5):
        world=sample_world(batch,self.device,generator,'motor',calibration)
        count=round(batch*mixed_fraction)
        indices=self.static[torch.randint(len(self.static),(batch,),device=self.device,generator=generator)]
        group=torch.zeros(batch,dtype=torch.long,device=self.device)
        if count:
            indices[-count:]=self.mixed[torch.randint(len(self.mixed),(count,),device=self.device,generator=generator)]
            group[-count:]=1
        world.update({k:v[indices].clone() for k,v in self.templates.items()})
        world['time_offset']=self.phase_span_s*torch.rand(batch,device=self.device,generator=generator)
        world['track_age']=torch.full(world['actors'].shape[:2],.14,device=self.device)
        world['subtask']=group;world['subtask_names']=('static_retention','mixed_full')
        world['success_mode']='obstacle_clearance'
        return world


def prepare_avoidance(folder,previous):
    """Continue both saved final controllers under the new user task definition."""
    folder=Path(folder);previous=Path(previous);folder.mkdir(parents=True,exist_ok=False)
    save_json(folder/'training_cases.json',short_cases())
    shutil.copyfile(previous/'response.json',folder/'response.json')
    plan=dict(seed=SEED,methods=['bio','gru'],updates=16,batch=32,steps=320,
        probe_every=4,device='cuda',phase_span_s=.5,success_mode='obstacle_clearance',
        previous=str(previous),initialization='Each method continues its own final 16-update short-conflict controller; optimizer reset equally, no old PPO samples reused.',
        curriculum='Updates 1-8: 32 single-wall starts. Updates 9-16: 16 single-wall and 16 mixed starts. Both mirrors sampled; no empty arrival resets.',
        task='Tail clears initial obstacle-region exit and every current object without proxy penetration or map crossing. Goal only supplies task direction/progress; no distance/speed/stop requirement.',
        changes='User changed the task definition. Completion reward/termination now use obstacle traversal; near-goal potential removed. One bounded curriculum adjustment, shared 32 s deadline, unchanged geometry/networks/exploration/body.',
        selection='Fixed final update 16, one paired seed. Existing 16-update negative results retained separately; not an isolated curriculum or structure claim.',
        physical='Final controllers on both short-conflict mirrors; closest-encounter actor speed recorded.',
        exploration_ablation='Deferred until both controllers learn complete obstacle traversal.',currency_cost=None)
    save_json(folder/'protocol.json',plan)
    source=folder/'source';source.mkdir()
    for name in ('gru_curriculum.py','gru_navigation.py','mixed_training.py','spatial_training.py','bio_training.py','bio_navigation.py','fly_navigation.py'):
        shutil.copyfile(Path('channel_competition')/name,source/name)
    shutil.copyfile(Path('common/go2/completion.py'),source/'completion.py')
    for method in plan['methods']:
        target=folder/method;target.mkdir()
        checkpoint=previous/method/'controller.pt'
        if not checkpoint.exists():checkpoint=previous/f'{method}_s{SEED}.pt'
        shutil.copyfile(checkpoint,target/'initial.pt')
    return plan


def prepare(folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    save_json(folder/'training_cases.json', short_cases())
    save_json(folder/'response.json', load_response())
    old = json.loads(Path('channel_competition/evidence/gru_comparison_01.json').read_text(encoding='utf-8'))['physical_episodes']
    selected = []
    for suffix, reason in (('right_late', 'Still approaching at the original deadline'),
                           ('right_early', 'Low terminal speed outside the goal marker')):
        row = next(r for r in old if r['comparison_method']=='bio' and
                   r['training_seed']==SEED and r['task']==f'gru_conflict_{suffix}')
        selected.append(dict(spec=row['spec'], seed=row['seed'],
            evaluation_group=row['evaluation_group'], timing_shift_s=row['timing_shift_s'],
            selection=reason, previous_source=row['source']))
    save_json(folder/'deadline_cases.json', selected)
    plan = dict(seed=SEED, methods=['bio', 'gru'], updates=16, batch=32, steps=640,
        probe_every=4, device='cuda', phase_span_s=.5,
        success_mode='goal_marker_overlap',status='Explicit historical experiment; not the current avoidance task.',
        initialization='Each structure reuses its own before_ppo.pt from gru_comparison_01: exactly 16 common motor warmup updates, no conflict PPO updates.',
        changes='Only short task geometry and common 64 s collection horizon; existing reward, network, motor/intention exploration, perception and legged Go2 response retained.',
        training='Same indexed task/environment/motor seeds, PPO hyperparameters and accepted-step accounting; valid samples differ after termination.',
        selection='Fixed final update 16. One paired seed is a direction-finding development trial, not a structure or sample-efficiency claim.',
        physical='Final checkpoints on both short mirrors; original final weights on two representative old cases at 80 s with separate 40 s metrics.',
        exploration_ablation='Deferred until both controllers learn complete short conflicts.', currency_cost=None)
    save_json(folder/'protocol.json', plan)
    sources = folder/'source'; sources.mkdir()
    for name in ('gru_curriculum.py', 'gru_navigation.py', 'gru_comparison.py', 'mixed_training.py',
                 'spatial_training.py', 'bio_training.py', 'bio_navigation.py', 'fly_navigation.py'):
        shutil.copyfile(Path('channel_competition')/name, sources/name)
    for method in plan['methods']:
        target = folder/method; target.mkdir()
        shutil.copyfile(WARMUP_MODELS/f'warmup_{method}_s{SEED}.pt', target/'initial.pt')
    return plan


def physical_cutoff(row, arrays, deadline):
    """Same 8 cm truth criterion and actual contact events, evaluated at a prefix."""
    mask = arrays['time']+.02 <= deadline+1e-9
    pose = arrays['pose'][mask]
    distance = np.linalg.norm(pose[:, :2]-np.asarray(row['spec']['goal'][:2]), axis=-1)
    collision = any(e['physics_time_s'] <= deadline for e in row['contact_events'])
    boundary = bool((footprint_boundary_clearance(pose, row['spec']['limits']) < 0).any())
    tilt = bool((arrays['tilt'][mask] > .35).any())
    arrived = bool(arrays['true_arrival'][mask].any())
    return dict(deadline_s=deadline, safe_completed=arrived and not(collision or boundary or tilt),
        actual_collision=collision, boundary=boundary, tilt=tilt, arrived=arrived,
        arrival_time_s=row['first_true_arrival_s'] if arrived else None,
        final_goal_distance_m=float(distance[-1]), minimum_goal_distance_m=float(distance.min()),
        terminal_2s_mean_speed_mps=float(arrays['true_speed_mps'][mask][-100:].mean()),
        last_10s_progress_m=float(distance[max(0, len(distance)-501)]-distance[-1]))


def deadline_job(job):
    target, case, plan, method, seed = job
    row = physical_job(job)
    with np.load(row['source']) as arrays:
        row['at_40s'] = physical_cutoff(row, arrays, 40.)
        row['at_80s'] = physical_cutoff(row, arrays, 80.)
        pose=arrays['pose'][-500:]; goal=np.asarray(row['spec']['goal'][:2]); delta=goal-pose[:,:2]
        direction=np.stack((np.cos(pose[:,2]),np.sin(pose[:,2])),axis=1)
        row['last_10s_control_diagnosis']=dict(
            mean_true_distance_m=float(np.linalg.norm(delta,axis=1).mean()),
            mean_observed_distance_m=float(np.linalg.norm(arrays['observed_pose'][-500:,:2]-goal,axis=1).mean()),
            mean_goal_forward_component_m=float((delta*direction).sum(1).mean()),
            mean_command=arrays['command'][-500:].mean(0).tolist(),
            mean_true_forward_velocity_mps=float(arrays['true_twist'][-500:,0].mean()),
            mean_pose_xy_error_m=float(np.linalg.norm(arrays['observed_pose'][-500:,:2]-pose[:,:2],axis=1).mean()))
        old_rows = json.loads(Path('channel_competition/evidence/gru_comparison_01.json').read_text(encoding='utf-8'))['physical_episodes']
        old = next(r for r in old_rows if r['comparison_method']==method and r['training_seed']==seed
                   and r['task']==case['spec']['name'])
        row['prefix_maximum_pose_difference'] = None
        if Path(old['source']).exists():
            with np.load(old['source']) as earlier:
                n = min(len(earlier['pose']), len(arrays['pose']), 2000)
                row['prefix_maximum_pose_difference'] = float(np.max(np.abs(earlier['pose'][:n]-arrays['pose'][:n])))
    row['selection'] = case['selection']
    save_json(Path(row['source']).with_suffix('.json'), row)
    return row


def diagnose(folder, workers=2):
    from channel_competition.bio_simulation import protocol
    folder = Path(folder)
    cases = json.loads((folder/'deadline_cases.json').read_text(encoding='utf-8'))
    jobs = []
    for method in ('bio', 'gru'):
        target = folder/f'deadline_{method}'; target.mkdir(exist_ok=False)
        plan = protocol(); plan.update(deadline_s=80., sampling_mode='deployment',success_mode='goal_marker_overlap',
            bio_checkpoint=str((Path('channel_competition/models/gru_comparison_01')/f'{method}_s{SEED}.pt').resolve()))
        jobs.extend((target, case, plan, method, SEED) for case in cases)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(deadline_job, jobs):
            rows.append(row); save_json(folder/'deadline_episodes.json', rows)
    return rows


def explicit_world(worlds, calibration, device, seed):
    """One complete reset per authored case, with common response perturbations."""
    count = len(worlds.cases)
    world = sample_world(count, device, torch.Generator(device=device).manual_seed(seed), 'motor', calibration)
    world.update({k:v.clone() for k,v in worlds.templates.items()})
    world['time_offset'] = torch.zeros(count, device=device)
    world['track_age'] = torch.full(world['actors'].shape[:2], .14, device=device)
    world['subtask'] = torch.zeros(count, dtype=torch.long, device=device)
    world['subtask_names'] = ('complete_cases',)
    return world


def proxy_deadline(folder):
    """A single 80 s rollout per case preserves the same prefix at all deadlines."""
    folder = Path(folder); device='cuda'; torch.set_num_threads(2)
    worlds = MixedSequenceWorlds(folder/'deadline_cases.json', None, device, 0.)
    calibration = load_response(folder/'response.json'); rows = []
    for method in ('bio', 'gru'):
        model = model_from_checkpoint(torch.load(Path('channel_competition/models/gru_comparison_01')/f'{method}_s{SEED}.pt',
            map_location=device, weights_only=False)).to(device)
        world = explicit_world(worlds, calibration, device, SEED+7100)
        world['success_mode']='goal_marker_overlap'
        began = time.perf_counter()
        data, metrics = collect(model, world, 800, torch.Generator(device=device).manual_seed(SEED+7200),
            stochastic=False, diagnostics=True, streams=random_streams(SEED+7300, device))
        trace = {k:v.cpu().numpy() for k,v in data['diagnostics'].items()
                 if k in ('pose', 'velocity', 'command', 'failed', 'passed', 'true_arrival')}
        np.savez_compressed(folder/f'proxy_deadline_{method}.npz', **trace)
        for j, case in enumerate(worlds.cases):
            checks = []
            reached=np.flatnonzero(trace['true_arrival'][:,j])
            failed=np.flatnonzero(trace['failed'][:,j])
            for steps in (320, 400, 640, 800):
                distance = np.linalg.norm(trace['pose'][:steps, j, :2]-np.asarray(case['spec']['goal'][:2]), axis=-1)
                checks.append(dict(deadline_s=steps*.1, arrived=bool(trace['true_arrival'][steps-1,j]),
                    proxy_failed=bool(trace['failed'][steps-1,j]), final_distance_m=float(distance[-1]),
                    minimum_distance_m=float(distance.min()),
                    terminal_2s_mean_abs_forward_mps=float(np.abs(trace['velocity'][max(0,steps-20):steps,j,0]).mean())))
            rows.append(dict(method=method, task=case['spec']['name'], deadlines=checks,
                first_proxy_arrival_s=float((reached[0]+1)*.1) if len(reached) else None,
                first_proxy_failure_s=float((failed[0]+1)*.1) if len(failed) else None,
                velocity_scope='Proxy state freezes after termination; terminal velocity is not a post-arrival physical motion measurement.'))
        save_json(folder/f'proxy_deadline_{method}.json', dict(metrics=metrics,
            wall_seconds=time.perf_counter()-began, capacity_transitions=1600,
            active_transitions=metrics['active_proxy_transitions']))
    save_json(folder/'proxy_deadline.json', rows)
    return rows


def train(folder, method):
    folder=Path(folder); target=folder/method
    plan=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    torch.set_num_threads(2); torch.manual_seed(SEED); device=plan['device']
    model=model_from_checkpoint(torch.load(target/'initial.pt', map_location=device, weights_only=False)).to(device)
    current=plan.get('success_mode')=='obstacle_clearance'
    worlds=(AvoidanceCurriculum if current else MixedSequenceWorlds)(folder/'training_cases.json', None, device, plan['phase_span_s'])
    calibration=load_response(folder/'response.json')
    optimizer=torch.optim.Adam([
        dict(params=[v for k,v in model.named_parameters() if not k.startswith('anticipation.')], lr=.0003),
        dict(params=model.anticipation.parameters(), lr=.003)])
    def gen(offset):return torch.Generator(device=device).manual_seed(SEED+offset)
    history=[]; probes=[]; began=time.perf_counter(); updates=0; active=0
    def probe(update):
        world=worlds.sample(32, gen(9000), calibration)
        world['success_mode']='obstacle_clearance' if current else 'goal_marker_overlap'
        _, metrics=collect(model, world, plan['steps'], gen(9100), stochastic=False,
            streams=random_streams(SEED+9200, device))
        probes.append(dict(ppo_update=update, **metrics))
        m=metrics['subtasks']['mixed_full']
        print(method, 'probe', update, 'full_success', round(m['proxy_success_fraction'],3),
            'full_failure', round(m['safety_failure_fraction'],3), 'distance', round(m['mean_final_distance_m'],3), flush=True)
    def save():
        costs=dict(new_optimizer_steps=updates, proxy_transitions=len(history)*plan['batch']*plan['steps'],
            active_proxy_transitions=active, wall_seconds=time.perf_counter()-began,
            reused_motor_warmup_updates=16, inherited_conflict_ppo_updates=16 if current else 0,
            new_warmup_updates=0, currency_cost=None)
        torch.save(dict(architecture=model.architecture, parameters=asdict(model.p),
            model=model.state_dict(), training=costs), target/'controller.pt')
        save_json(target/'learning.json', history); save_json(target/'probes.json', probes)
        save_json(target/'completion.json', costs)
    save_json(target/'budget.json', model.budget()); probe(0); save()
    for i in range(plan['updates']):
        options=dict(mixed_fraction=0. if i<8 else .5) if current else {}
        world=worlds.sample(plan['batch'], gen(3000+i), calibration,**options)
        world['success_mode']='obstacle_clearance' if current else 'goal_marker_overlap'
        data, metrics=collect(model, world, plan['steps'], gen(4000+i), intent_exploration='renewal',
            streams=random_streams(SEED+5000+i, device))
        learning=ppo_update(model, optimizer, data, gen(6000+i))
        updates+=learning['optimizer_steps']; active+=metrics['active_proxy_transitions']
        history.append(dict(update=i+1, **metrics, **learning))
        if (i+1)%plan['probe_every']==0:probe(i+1); save()
    save()


def evaluate(folder, workers=2):
    from channel_competition.bio_simulation import protocol
    folder=Path(folder); cases=json.loads((folder/'training_cases.json').read_text(encoding='utf-8'))
    experiment=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    jobs=[]
    for method in ('bio','gru'):
        target=folder/method/'physics'; target.mkdir(exist_ok=False)
        plan=protocol(); plan.update(deadline_s=experiment['steps']*.1, sampling_mode='deployment',
            success_mode=experiment.get('success_mode','goal_marker_overlap'),
            bio_checkpoint=str((folder/method/'controller.pt').resolve()))
        jobs.extend((target, case, plan, method, SEED) for case in cases if case['spec']['family']=='mixed')
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(physical_job, jobs):
            rows.append(row); save_json(folder/'physical_episodes.json', rows)
    return rows


def report(folder):
    folder=Path(folder); plan=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    if plan.get('success_mode')=='obstacle_clearance':return report_avoidance(folder,plan)
    runs=[]
    for method in plan['methods']:
        target=folder/method
        runs.append(dict(method=method, costs=json.loads((target/'completion.json').read_text(encoding='utf-8')),
            probes=json.loads((target/'probes.json').read_text(encoding='utf-8')),
            learning=json.loads((target/'learning.json').read_text(encoding='utf-8'))))
    physical=json.loads((folder/'physical_episodes.json').read_text(encoding='utf-8'))
    deadlines=json.loads((folder/'deadline_episodes.json').read_text(encoding='utf-8'))
    proxy_costs=[json.loads((folder/f'proxy_deadline_{method}.json').read_text(encoding='utf-8'))
                 for method in plan['methods']]
    result=dict(scope='Historical goal-arrival protocol, superseded during this session by avoidance-only success; no isolated structure or exploration attribution.',
        protocol=plan, runs=runs, physical_episodes=physical, deadline_episodes=deadlines,
        proxy_deadline=json.loads((folder/'proxy_deadline.json').read_text(encoding='utf-8')),
        costs=dict(new_optimizer_steps=sum(r['costs']['new_optimizer_steps'] for r in runs),
            allocated_training_transitions=sum(r['costs']['proxy_transitions'] for r in runs),
            active_training_transitions=sum(r['costs']['active_proxy_transitions'] for r in runs),
            summed_training_wall_seconds=sum(r['costs']['wall_seconds'] for r in runs),
            physical_episodes=len(physical)+len(deadlines),
            physical_simulated_seconds=sum(r['simulated_seconds'] for r in physical+deadlines),
            physical_worker_wall_seconds=sum(r['wall_seconds'] for r in physical+deadlines),
            fixed_probe_episodes=sum(len(r['probes'])*32 for r in runs),
            fixed_probe_capacity_transitions=sum(len(r['probes'])*32*plan['steps'] for r in runs),
            proxy_deadline_episodes=4, proxy_deadline_capacity_transitions=3200,
            proxy_deadline_active_transitions=sum(c['active_transitions'] for c in proxy_costs),
            proxy_deadline_summed_wall_seconds=sum(c['wall_seconds'] for c in proxy_costs),
            new_body_training_updates=0, new_body_calibration_trials=0, currency_cost=None))
    result['avoidance_relabel_32s']=relabel_physics(physical,32.)
    initial_probe=folder/'initial_failure_diagnosis.json'
    if initial_probe.exists():
        result['initial_failure_probe']=json.loads(initial_probe.read_text(encoding='utf-8'))
        result['costs']['initial_failure_probe_capacity_transitions']=result['initial_failure_probe']['capacity_transitions']
        result['costs']['initial_failure_probe_wall_seconds']=None
    save_json(folder/'comparison.json', result)
    save_json(Path('channel_competition/evidence')/f'{folder.name}.json', result)
    models=Path('channel_competition/models')/folder.name; models.mkdir(exist_ok=True)
    for method in plan['methods']:
        shutil.copyfile(folder/method/'controller.pt', models/f'{method}_s{SEED}.pt')
        shutil.copyfile(folder/method/'initial.pt', models/f'warmup_{method}_s{SEED}.pt')
    shutil.copyfile(folder/'response.json', models/'response.json')
    shutil.copyfile(Path(__file__), folder/'source'/'gru_curriculum.py')
    return result


def relabel_physics(rows,deadline):
    """Re-evaluate existing physics prefixes; preserve the original result files."""
    from types import SimpleNamespace
    from common.go2.world import DynamicCourse
    from channel_competition.evaluation import episode_metrics
    output=[]
    fields=('time','pose','object_centers','true_arrival','clearance','tilt','height',
            'true_speed_mps','heading_error','speed_error','latency_ms')
    for row in rows:
        with np.load(row['source']) as data:
            mask=data['time']+.02<=deadline+1e-9
            arrays={key:data[key][mask] for key in fields}
        contact=SimpleNamespace(collided=row['collision'],contact_events=row['contact_events'],
            contact_steps=round(row['collision_contact_seconds']*1000))
        metrics=episode_metrics(arrays,DynamicCourse(row['spec']),contact,row['reported_complete'],
            min(deadline,row['elapsed_s']),deadline,success_mode='obstacle_clearance')
        output.append(dict(method=row['comparison_method'],task=row['task'],source=row['source'],
            reevaluated_deadline_s=deadline,source_full_elapsed_s=row['elapsed_s'],
            scope='No new physics. Original whole-record contact duration retained; safe completion uses the first passage prefix.',
            **metrics))
    return output


def report_avoidance(folder,plan):
    """Keep the old task and the new avoidance curriculum as distinct stages."""
    runs=[];summaries=[]
    for method in plan['methods']:
        target=folder/method
        history=json.loads((target/'learning.json').read_text(encoding='utf-8'))
        runs.append(dict(method=method,costs=json.loads((target/'completion.json').read_text(encoding='utf-8')),
            budget=json.loads((target/'budget.json').read_text(encoding='utf-8')),
            probes=json.loads((target/'probes.json').read_text(encoding='utf-8')),learning=history,
            training_passage_counts={name:dict(starts=sum(r['subtasks'].get(name,{}).get('count',0) for r in history),
                safe_passages=sum(round(r['subtasks'][name]['count']*r['subtasks'][name]['proxy_success_fraction'])
                    for r in history if name in r['subtasks'])) for name in ('static_retention','mixed_full')}))
    physical=json.loads((folder/'physical_episodes.json').read_text(encoding='utf-8'))
    previous=Path(plan['previous'])
    legacy=json.loads((Path('channel_competition/evidence')/f'{previous.name}.json').read_text(encoding='utf-8'))
    baseline=legacy['avoidance_relabel_32s']
    legacy_passages=[]
    for run in legacy['runs']:
        legacy_passages.append(dict(method=run['method'],counts={name:dict(
            starts=sum(r['subtasks'][name]['count'] for r in run['learning']),
            safe_passage_lower_bound=sum(round(r['subtasks'][name]['count']*(r['subtasks'][name]['all_barriers_passed_fraction'] or 0.))
                for r in run['learning'])) for name in ('static_retention','mixed_full')},
            scope='Historical counters require an additional 5 cm tail passage margin. In these cases the static wall is beyond the fixed-x crossing actor, so passing that wall safely is a lower bound on new region-clear successes. No old PPO samples reused.'))
    for method in plan['methods']:
        selected=[r for r in physical if r['comparison_method']==method]
        safe=[r for r in selected if r['safe_completed']]
        summaries.append(dict(method=method,episodes=len(selected),safe_obstacle_clearance=len(safe),
            actual_contact_episodes=sum(r['collision'] for r in selected),
            mean_successful_passage_s=float(np.mean([r['completion_time_s'] for r in safe])) if safe else None,
            actor_moving_at_closest_episodes=sum(any(e['actor_speed_at_closest_mps']>.01 for e in r['encounters'].values()) for r in selected)))
    result=dict(scope='One paired development seed; goal arrival is not a success criterion. Task definition and curriculum changed together, so this is not an isolated structural or curriculum effect.',
        protocol=plan,runs=runs,physical_summary=summaries,physical_episodes=physical,
        before_training_physical_relabel=baseline,legacy_training_passage_lower_bounds=legacy_passages,
        historical_stage=dict(evidence=str(Path('channel_competition/evidence')/f'{previous.name}.json'),
            superseded_goal_protocol=True,costs=legacy['costs']),
        costs=dict(new_optimizer_steps=sum(r['costs']['new_optimizer_steps'] for r in runs),
            allocated_training_transitions=sum(r['costs']['proxy_transitions'] for r in runs),
            active_training_transitions=sum(r['costs']['active_proxy_transitions'] for r in runs),
            summed_training_wall_seconds=sum(r['costs']['wall_seconds'] for r in runs),
            physical_episodes=len(physical),physical_simulated_seconds=sum(r['simulated_seconds'] for r in physical),
            physical_worker_wall_seconds=sum(r['wall_seconds'] for r in physical),
            fixed_probe_episodes=sum(len(r['probes'])*32 for r in runs),
            fixed_probe_capacity_transitions=sum(len(r['probes'])*32*plan['steps'] for r in runs),
            relabel_physical_reexecutions=0,new_body_training_updates=0,new_body_calibration_trials=0,currency_cost=None))
    save_json(folder/'comparison.json',result)
    save_json(Path('channel_competition/evidence')/f'{folder.name}.json',result)
    models=Path('channel_competition/models')/folder.name;models.mkdir(exist_ok=True)
    for method in plan['methods']:
        shutil.copyfile(folder/method/'controller.pt',models/f'{method}_s{SEED}.pt')
        shutil.copyfile(folder/method/'initial.pt',models/f'initial_{method}_s{SEED}.pt')
    shutil.copyfile(folder/'response.json',models/'response.json')
    shutil.copyfile(Path(__file__),folder/'source'/'gru_curriculum.py')
    avoidance_figure(runs,folder/'learning.png')
    print(json.dumps(summaries),flush=True)
    return result


def avoidance_figure(runs,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    panels=(('static_retention','proxy_success_fraction','Safe single-wall traversal'),
            ('mixed_full','proxy_success_fraction','Safe mixed-conflict traversal'),
            ('mixed_full','safety_failure_fraction','Mixed proxy penetration / boundary failure'))
    for run in runs:
        colour='#168c94' if run['method']=='bio' else '#bd5a28'
        x=[p['ppo_update'] for p in run['probes']]
        for ax,(task,key,title) in zip(axes,panels):
            ax.plot(x,[p['subtasks'][task][key] for p in run['probes']],'o-',color=colour,label=run['method'])
            ax.set_title(title,fontsize=10);ax.set_xlabel('Additional PPO collection updates')
            ax.set_ylim(-.02,1.02);ax.axvline(8.,color='grey',linestyle=':');ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle('Avoidance-only task | one paired seed | 8 single-wall updates then 8 mixed curriculum updates')
    fig.savefig(output,dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare','prepare-avoidance','diagnose','proxy-deadline','train','evaluate','report'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=['bio','gru'])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--previous',type=Path,default=Path('channel_competition/models/gru_curriculum_01'))
    args=parser.parse_args()
    if args.phase=='prepare':prepare(args.output)
    elif args.phase=='prepare-avoidance':prepare_avoidance(args.output,args.previous)
    elif args.phase=='diagnose':diagnose(args.output,args.workers)
    elif args.phase=='proxy-deadline':proxy_deadline(args.output)
    elif args.phase=='train':train(args.output,args.method)
    elif args.phase=='evaluate':evaluate(args.output,args.workers)
    else:report(args.output)


if __name__=='__main__':main()
