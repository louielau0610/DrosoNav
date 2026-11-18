"""Focused development of the neural controller on recorded difficult encounters.

Extracted courses restart the body, sensors and neural state normally. They are
new short tasks with recorded geometry, not exact restorations of old failures.
Motion schedules belong exclusively to the environment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from common.experiment import save_json
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job


ROOT = Path('channel_competition/results/encounter_learning_01')
INITIAL = Path('channel_competition/models/complex_repair_candidate.pt')
PREVIOUS = Path('channel_competition/results/body_motion_01/comparison/episodes.json')
FAILURES = ('five_mixed_normal_left', 'five_mixed_phase_plus2_left', 'oncoming_6s2d_right')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def shift_motion(obj, seconds):
    """Exactly phase-shift an existing continuous periodic piecewise-linear actor."""
    result = deepcopy(obj)
    motion = obj['motion']
    assert motion['repeat']
    period = motion['times'][-1]
    phase = seconds % period
    offsets = np.asarray(motion['offsets'])
    knots = [(t-phase) % period for t in motion['times'][:-1]]
    times = [0.] + sorted(t for t in knots if 1e-8 < t < period-1e-8) + [period]
    def position(t):
        return np.asarray(obj['center']) + np.array([
            np.interp((t+phase) % period, motion['times'], offsets[:, k]) for k in range(2)])
    center = position(0.)
    result['center'] = center.tolist()
    result['motion'] = dict(times=times, offsets=[(position(t)-center).tolist() for t in times], repeat=True)
    return result


def mirror_case(case):
    result = deepcopy(case)
    spec = result['spec']
    spec['start'][1] *= -1
    spec['start'][2] *= -1
    spec['goal'][1] *= -1
    spec['goal'][2] *= -1
    spec['limits'][2:] = [-spec['limits'][3], -spec['limits'][2]]
    for obj in spec['objects']:
        obj['center'][1] *= -1
        obj['yaw'] = -obj.get('yaw', 0.)
        for offset in obj.get('motion', {}).get('offsets', []):
            offset[1] *= -1
    spec['name'] += '_mirror'
    result['seed'] += 1
    result['extraction']['mirrored'] = True
    return result


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    old = [r for r in read(PREVIOUS) if r['comparison_method'] == 'ours_speed08']
    short = []
    for index, name in enumerate(FAILURES):
        row = next(r for r in old if r['task'] == name)
        contact = row['contact_events'][0]['physics_time_s']
        with np.load(row['source']) as a:
            j = int(np.argmin(abs(a['time']+.02-(contact-6.))))
            stamp = float(a['time'][j]+.02)
            pose = a['pose'][j].tolist()
        keep = (('crossing_2', 'crossing_3', 'wall_1', 'wall_2') if 'five_mixed' in name
                else ('oncoming_2', 'wall_5', 'wall_6'))
        spec = deepcopy(row['spec'])
        spec.update(name='encounter_'+name, pattern='extracted_encounter', start=pose)
        spec['objects'] = [shift_motion(o, stamp) if 'motion' in o else deepcopy(o)
                           for o in spec['objects'] if o['name'] in keep]
        case = dict(seed=111801+index*10, spec=spec,
            extraction=dict(source_task=name, source_recording=row['source'], source_time_s=stamp,
                first_contact_s=contact, lead_s=contact-stamp, mirrored=False,
                reset='Normal standing body, fresh perception and neural state; not a saved-state replay.'))
        short.extend((case, mirror_case(case)))
    focus_names = [name for original in FAILURES for name in
                   (original, original[:-4]+'right' if original.endswith('left') else original[:-5]+'left')]
    focus = [dict(seed=r['seed'], spec=r['spec']) for r in old if r['task'] in focus_names]
    retention = [dict(seed=r['seed'], spec=r['spec']) for r in old if r['task'].startswith('long_5s3d')]
    all_cases = read('channel_competition/evidence/complex_repair_01_cases.json')
    save_json(folder/'short_cases.json', short)
    save_json(folder/'focus_cases.json', focus)
    save_json(folder/'retention_cases.json', [c for c in all_cases if '_5s3d_' in c['spec']['name']])
    save_json(folder/'training_cases.json', short+retention)
    shutil.copy2(INITIAL, folder/'initial.pt')
    save_json(folder/'protocol.json', dict(initial=str(INITIAL), platform='legged Go2',
        focus='Only our functional neural controller; no new baseline training or formal ablations.',
        extraction='Six-second pre-contact geometry/phase with normal resets, three cases and exact mirrors; two nearby crossers/two walls, or one oncoming actor/two walls.',
        training='First stage: four fresh physical PPO collections, eight episodes each; six difficult short encounters and two five-static/three-dynamic retention courses per collection.',
        authority='Direction populations, persistent intention, fast/sustained recurrence and neural motor command retained; no planner, teacher or action veto.',
        perception='Existing object_axis cue and aligned start; no new sensing or body calibration.',
        evaluation='Same short cases before/after, then six original focus cases. If improved, the six five-static/three-dynamic retention cases.',
        speed_limit_mps=.9, training_seed=111811, rate_scale=.2,
        decision='If targeted learning does not improve difficult encounters, try one separately recorded time-resolved sensory extension.',
        success='Actual contact-free obstacle traversal; map crossing and tilt separately recorded. Goal arrival irrelevant.',
        scope='Development, including tasks extracted from previously seen failures.', currency_cost=None))
    snapshot(folder)
    print('Prepared', len(short), 'short cases and', len(short+retention), 'training cases', flush=True)


def evaluate(folder, stage, checkpoint, cases='short', workers=4,resume=False):
    target = folder/stage
    target.mkdir(parents=True, exist_ok=resume)
    if resume:
        previous=read(target/'protocol.json');tasks=previous['cases'];plan=previous['plan']
        # A Windows path-length failure can leave completed per-episode rows
        # before the batch manifest is written. Reuse only complete records.
        rows=[]
        for path in target.glob('*/*.json'):
            if path.name.endswith('_neural.json'):continue
            row=read(path)
            if isinstance(row,dict) and 'source' in row and 'task' in row:rows.append(row)
    else:
        tasks = read(folder/f'{cases}_cases.json')
        shutil.copy2(checkpoint, target/'controller.pt')
        plan = protocol('object_axis')
        plan.update(bio_checkpoint=str((target/'controller.pt').resolve()), deadline_s=60. if cases in ('short','bridge','isolated') else 110.,
                    sampling_mode='deployment', align_start_after_warmup=True, stop_on_contact=True)
        save_json(target/'protocol.json', dict(plan=plan, cases=tasks, source_checkpoint=str(checkpoint)))
        rows = []
    completed={r['task'] for r in rows}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for index,case in enumerate(tasks):
            if case['spec']['name'] in completed:continue
            episode = target/f'episode_{index+1:02}'; episode.mkdir()
            jobs.append(pool.submit(run_job, (episode, case, plan, stage)))
        for future in as_completed(jobs):
            row = future.result(); rows.append(row)
            save_json(target/'episodes.json', rows)
            print(stage, row['task'], 'safe', row['safe_completed'], 'contact', row['collision'],
                  'time', row['elapsed_s'], flush=True)
    summary = dict(episodes=len(rows), safe=sum(r['safe_completed'] for r in rows),
        collision_free=sum(r['collision_free_completed'] for r in rows), contacts=sum(r['collision'] for r in rows),
        map_crossings=sum(r['footprint_boundary_violation'] for r in rows), tilts=sum(r['tilt_violation'] for r in rows),
        physical_seconds=sum(r['simulated_seconds'] for r in rows), worker_wall_seconds=sum(r['wall_seconds'] for r in rows))
    save_json(target/'summary.json', summary)
    print(summary, flush=True)
    return rows


def prepare_temporal(folder):
    """One temporal-routing candidate, inherited from the retained v15 weights."""
    import torch
    from channel_competition.bio_navigation import model_from_checkpoint
    from channel_competition.fly_navigation import FlyTemporalRiskNetwork
    payload=torch.load(folder/'initial.pt',map_location='cpu',weights_only=False)
    original=model_from_checkpoint(payload)
    model=FlyTemporalRiskNetwork(original.p)
    missing=model.load_state_dict(original.state_dict(),strict=False)
    assert missing.missing_keys==['raw_temporal_mix'] and not missing.unexpected_keys
    payload.update(architecture=model.architecture,model=model.state_dict(),
        training=dict(source=str(INITIAL),new_optimizer_steps=0,temporal_mix_initial=.5))
    torch.save(payload,folder/'temporal_initial.pt')
    long=[c for c in read(folder/'training_cases.json') if c['spec']['name'].startswith('long_5s3d')]
    save_json(folder/'temporal_training_cases.json',read(folder/'focus_cases.json')+long)
    save_json(folder/'temporal_protocol.json',dict(source=str(INITIAL),
        reason='Targeted v15 PPO improved extracted cases 2/6 to 3/6 but regressed original focus cases 3/6 to 1/6; starting again from retained v15.',
        change='Retain near/later anticipation populations; shared local direction competition feeds fast/advance and sustained drives respectively, mixed with inherited v15 at learned sigmoid gate initially 0.5.',
        retained='Original v15 forecast geometry, signed velocity, braking, neural states, intention, body, reward, speed and perception.',
        training='Fresh full focus encounters plus two long five-static/three-dynamic retention tasks; no old trajectories in PPO.',
        scope='Development candidate; initial no-gradient evaluation separates its immediate effect from subsequent learning. Not a formal mechanism ablation.'))
    print('Prepared temporal candidate from retained v15',flush=True)


def prepare_phase_bridge(folder):
    """A bounded timing bridge after both left-crossing tasks yielded no successes."""
    cases=[]
    for index,source in enumerate(read(folder/'short_cases.json')[:4]):
        if source['extraction']['mirrored']:continue
        for offset in (-1.5,1.5):
            case=deepcopy(source)
            case['spec']['name']+=('_phase_early' if offset>0 else '_phase_late')
            case['seed']=111901+index*10+int(offset>0)
            case['spec']['objects']=[shift_motion(o,offset) if 'motion' in o else deepcopy(o)
                                     for o in case['spec']['objects']]
            case['phase_offset_s']=offset
            cases.append(case)
    save_json(folder/'bridge_cases.json',cases)
    save_json(folder/'bridge_protocol.json',dict(
        reason='Both original left-crossing tasks had zero successes in the short v15 and full v18 collections.',
        changes='Only advance/delay the two still-moving actors by 1.5 s; original start pose, walls, sensing, body, v15 weights and 0.9 m/s limit retained.',
        stage='Four no-gradient cases first, to find whether a neighboring timing yields useful complete successful experience.',
        scope='Editable curriculum development; easier timing is not counted as fixing the original tasks.'))
    print('Prepared four neighboring timing cases',flush=True)


def prepare_isolated(folder):
    cases=[]
    for source in read(folder/'short_cases.json')[:4]:
        if source['extraction']['mirrored']:continue
        case=deepcopy(source);case['spec']['name']='single_'+source['extraction']['source_task']
        case['spec']['objects']=[o for o in case['spec']['objects'] if o['name']!='crossing_3']
        cases.append(case)
    save_json(folder/'isolated_cases.json',cases)
    save_json(folder/'isolated_protocol.json',dict(
        purpose='After neighboring phase probes also failed, remove only the second moving actor; retain both walls, start, goal and first actor schedule.',
        scope='Two easier development tasks, not a matched-observation intervention or repair of the original multi-actor cases.'))


def finalize(folder,selected_stage='reference_v15'):
    """Publish compact development evidence, retaining every evaluated candidate."""
    old=[r for r in read(PREVIOUS) if r['comparison_method']=='ours_speed08']
    focus_names={c['spec']['name'] for c in read(folder/'focus_cases.json')}
    def compact(row):
        return dict(task=row['task'],seed=row['seed'],safe_completed=row['safe_completed'],
            collision_free_completed=row['collision_free_completed'],collision=row['collision'],
            map_crossing=row['footprint_boundary_violation'],tilt=row['tilt_violation'],
            passage_s=row['obstacle_passage_s'],elapsed_s=row['elapsed_s'],source=row['source'],
            first_contact=row['contact_events'][0] if row['contact_events'] else None)
    stages={};all_rows=[]
    for path in sorted(folder.glob('*/episodes.json')):
        rows=read(path);all_rows.extend(rows)
        stages[path.parent.name]=dict(summary=read(path.parent/'summary.json'),episodes=[compact(r) for r in rows])
    training={}
    for name in ('physical_ppo','temporal_ppo'):
        target=folder/name
        training[name]=dict(costs=read(target/'completion.json'),learning=read(target/'learning.json'),
                            protocol=read(target/'protocol.json'))
        for path in sorted(target.glob('update_*/episodes.json')):all_rows.extend(read(path))
    unique={str(Path(r['source']).resolve()):r for r in all_rows}
    path_failure=read(folder/'path_failure.json')
    evidence=dict(protocol=read(folder/'protocol.json'),temporal_design=read(folder/'temporal_protocol.json'),
        reference_focus=[compact(r) for r in old if r['task'] in focus_names],stages=stages,training=training,
        training_exposure=read(folder/'learning_exposure.json'),training_by_task=read(folder/'training_by_task.json'),
        temporal_parameters=read(folder/'temporal_parameter_progress.json'),replay_fix=read(folder/'batch_replay_diagnosis.json'),
        curriculum_probes=dict(phase_bridge=read(folder/'bridge_protocol.json'),isolated=read(folder/'isolated_protocol.json')),
        storage_interruption=path_failure,
        selected_stage=selected_stage,
        tests=dict(targeted_unique_tests=13,scope='Motion phase/mirror, temporal ordering and gradients, inherited motor/brake contract, likelihood trace packing and existing anticipation tests.'),
        costs=dict(recorded_new_physical_episodes=len(unique),
            additional_attempts_without_complete_records=path_failure['discarded_attempts_without_complete_records'],
            total_attempted_physical_episodes=len(unique)+path_failure['discarded_attempts_without_complete_records'],
            new_optimizer_steps=sum(t['costs']['new_optimizer_steps'] for t in training.values()),
            physical_seconds=sum(r['simulated_seconds'] for r in unique.values()),
            worker_wall_seconds=sum(r['wall_seconds'] for r in unique.values()),
            physical_time_scope='Sum for complete records only; three interrupted record writes have incomplete duration/cost evidence.',
            baseline_training_updates=0,currency_cost=None),
        limits='Editable known-task development. Extracted resets are not original recurrent/body state restoration. No formal ablations or generalization claim.')
    if (folder/'video/comparison.json').exists():
        evidence['video']=read(folder/'video/comparison.json')
        evidence['video']['individual_renders']={name:read(folder/'video'/f'{name}.json') for name in ('old_v15','candidate','mppi')}
    if (folder/'selection.json').exists():evidence['selection']=read(folder/'selection.json')
    published=Path('channel_competition/models/encounter_learning_01');published.mkdir(exist_ok=True)
    for name,path in dict(v15_after_short=folder/'physical_ppo/controller.pt',
                         v18_initial=folder/'temporal_initial.pt',v18_update04=folder/'temporal_ppo/update_04.pt',
                         v18_final=folder/'temporal_ppo/controller.pt').items():
        shutil.copy2(path,published/(name+'.pt'))
    save_json(published/'protocol.json',dict(source=str(INITIAL),selected_stage=selected_stage,
        roles='Named development candidates, including regressions. The original reference is retained.',
        required_runtime=dict(heading_cue='object_axis',align_start=True,forward_limit_mps=.9)))
    save_json(Path('channel_competition/evidence/encounter_learning_01.json'),evidence)
    save_json(Path('channel_competition/evidence/encounter_learning_01_cases.json'),
        {name:read(folder/f'{name}_cases.json') for name in ('short','training','focus','retention','temporal_training','bridge','isolated')})
    save_json(folder/'summary.json',evidence)
    snapshot(folder/'final_source')
    print(json.dumps(evidence['costs']),flush=True)


def video(folder,stage):
    """Same-clock original difficult crossing; old/new network and existing MPPI."""
    from common.go2.clearance_audit import audit
    from common.go2.simulation_video import render
    from common.go2.comparison_video import compose
    task='five_mixed_normal_left'
    old=read(PREVIOUS)
    selected=[('old_v15','原功能网络 v15',next(r for r in old if r['comparison_method']=='ours_speed08' and r['task']==task)),
              ('candidate','时间分层候选 v18',next(r for r in read(folder/stage/'episodes.json') if r['task']==task)),
              ('mppi','已有动态 MPPI',next(r for r in old if r['comparison_method']=='astar_dynamic_mppi' and r['task']==task))]
    target=folder/'video';target.mkdir(exist_ok=True)
    manifest=[]
    for name,label,row in selected:
        prefix=target/name;gap=target/(name+'_audit.npz');movie=prefix.with_suffix('.mp4')
        source=Path(row['source'])
        if not gap.exists():audit(source,gap.with_suffix(''))
        if not movie.exists():render(source,movie,name,gap)
        manifest.append(dict(source=str(source),video=str(movie),audit=str(gap),label=label))
    save_json(target/'manifest.json',manifest)
    return compose(target/'manifest.json',target/'comparison.mp4',Path('C:/Windows/Fonts/msyh.ttc'),
        title='原失败横穿场景：功能网络定向学习与时间分层试验',
        subtitle='同场景／足式 Go2／1 倍仿真时间｜无碰撞通过障碍区，终点不计分',
        footer='已看开发任务；新候选首碰结束并保持末帧，旧记录完整保留。MPPI 复用已有结果，未重新训练或调参。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'evaluate', 'prepare-temporal','prepare-bridge','prepare-isolated','finalize','video'])
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--stage', default='initial_short')
    parser.add_argument('--checkpoint', type=Path, default=INITIAL)
    parser.add_argument('--cases', choices=['short', 'focus', 'retention','bridge','isolated'], default='short')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--selected-stage',default='reference_v15')
    parser.add_argument('--resume',action='store_true',help='Continue an interrupted evaluation using its frozen protocol and complete records.')
    args = parser.parse_args()
    if args.action=='prepare':prepare(args.output)
    elif args.action=='prepare-temporal':prepare_temporal(args.output)
    elif args.action=='prepare-bridge':prepare_phase_bridge(args.output)
    elif args.action=='prepare-isolated':prepare_isolated(args.output)
    elif args.action=='finalize':finalize(args.output,args.selected_stage)
    elif args.action=='video':video(args.output,args.stage)
    else:evaluate(args.output, args.stage, args.checkpoint, args.cases, args.workers,args.resume)


if __name__=='__main__':main()
