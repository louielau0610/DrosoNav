"""Goal steering and shared local decisions with moving obstacles.

Run mechanism, develop, freeze, validate, report in that order. Each physical
stage retains every episode. Validation parameters come only from frozen.json.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import numpy as np

from common.experiment import save_json
from common.go2w.base import Go2WBase
from common.go2w.navigation import DT, Localization, SensorConfig, LocalModule, sensor_reading, wrap
from common.go2w.landmark_sensing import LandmarkBearings
from common.go2w.completion import ObservedCompletion, CompletionParameters
from common.go2w.coordination_task import FOOTPRINT
from common.go2w.dynamic_sensing import ObstacleDetections, ObstacleTracks
from common.go2w.dynamic_navigation import DynamicCourse, MovingWorld, LocalNavigator, PlannerParameters
from transient_persistent.registered_mapping import RegisteredParameters, RegisteredHeading
from transient_persistent.motion_heading import MotionHeading, CourseParameters
from transient_persistent.goal_steering import GoalSteering, SteeringParameters
from channel_competition.fusion_experiment import episode_metrics
from channel_competition.mapping_experiment import mapping_summary
from channel_competition.joint_experiment import paired_safety_efficiency, episode_rate_intervals

HERE = Path(__file__).resolve().parent
DEFAULT = HERE/'results/dynamic_navigation_01'


def protocol():
    tasks = [dict(name=('dynamic' if dynamic else 'static')+('_occluded' if occlusion else '_visible'),
                  dynamic=dynamic, occlusion=occlusion, length=8., phase=0., mirror=1)
             for dynamic in (False, True) for occlusion in (False, True)]
    return dict(platform='Go2-W', tasks=tasks,
        methods=dict(single_map=dict(backend='ordinary', contexts=1, steering='ordinary'),
                     memory_bank=dict(backend='ordinary', contexts=2, steering='ordinary'),
                     bio_goal=dict(backend='plastic', contexts=2, steering='pfl')),
        estimator=asdict(RegisteredParameters(initial_heading_std=.08, mapping_walk=2e-4)),
        planner=asdict(PlannerParameters()), track_jerk_std=.35,
        development_seeds=[20201], validation_seeds=[20301, 20302, 20303], deadline_s=60.,
        primary='Physical true goal dwell and declared+true completion separately; collision and footprint violations; success-conditioned efficiency, wait and stop/start counts.',
        comparison='Every method shares candidate actions, position/velocity/acceleration obstacle tracks, predictor, planning objective, motion-heading constraint, stopping, PI, policy and observations. Goal steering and mapping backend are explicit method factors.',
        selection='One declared initial design. Changes after development must be recorded before freezing. No new low-level training or body calibration.',
        hypothesis='Persistent goal expression and the published PFL transformation can drive local wait/detour/resume decisions without loss of baseline navigation. An efficiency or biological advantage is a separate empirical question.',
        inputs='Delayed ego obstacle detections with identities/radii, delayed landmark identity/bearings, measured XY/gyro and past commands. Only static parking wall and goal are map inputs; actor trajectories and true visibility stay in the environment.',
        biology='Westeinde et al. 2024 abstract PFL2/PFL3 and DNa03/DNa02 computation on the repaired plastic mapping front end. Published hemibrain-inspired weight ratios, not measured MaleCNS wiring. Goal storage and expression gate are engineering additions.',
        validation='New seeds plus predeclared length/mirror/motion-phase changes; the four condition families were seen during development.')


def navigate(job):
    folder, label, item, spec, seed, plan, video = job
    started = time.perf_counter()
    course = DynamicCourse(spec)
    base = Go2WBase(obstacles=course.obstacles+course.actors)
    base.set_friction(.8); base.prepare(seed)
    initialization_seconds=float(base.data.time)
    world = MovingWorld(base, course)
    localization, cues = Localization(SensorConfig(), seed), LandmarkBearings(seed)
    detector = ObstacleDetections(seed)
    from common.go2w.planar_gyro import PlanarGyro
    planar_gyro=PlanarGyro(seed) if plan.get('tilt_compensated_gyro',False) else None
    tracks = ObstacleTracks(jerk_std=plan['track_jerk_std'],maximum_age_s=plan.get('track_maximum_age_s',1.2),
        retain_occluded_occupancy=plan.get('retain_occluded_occupancy',False))
    if item.get('navigator')=='passage':
        from common.go2w.dynamic_prediction import MotionTubeTracks, MotionParameters
        tracks=MotionTubeTracks(MotionParameters(**plan.get('motion_prediction',{})),
            workspace_limits=course.limits,jerk_std=plan['track_jerk_std'],maximum_age_s=plan.get('track_maximum_age_s',1.2))
    settings = dict(plan['estimator'], maximum_contexts=item['contexts'])
    estimator = RegisteredHeading(item['backend'], RegisteredParameters(**settings))
    motion = MotionHeading(CourseParameters(**plan.get('motion_heading',{})))
    from transient_persistent.bearing_rate_bias import BearingRateBias
    bias_observer=BearingRateBias() if plan.get('bearing_rate_bias',False) else None
    completion, pi = ObservedCompletion(CompletionParameters(**plan.get('completion',{}))), LocalModule('pi')
    # This map object contains no actor schedule or environment methods.
    nav_map = SimpleNamespace(goal=course.goal.copy(), limits=list(course.limits), obstacles=course.obstacles)
    if item.get('navigator')=='passage':
        from common.go2w.dynamic_passage import PassageNavigator, PassageParameters
        navigator=PassageNavigator(nav_map,item['steering'],PassageParameters(**plan.get('passage',{})))
    elif item.get('navigator') == 'continuation':
        from common.go2w.dynamic_continuation import ContinuationNavigator, ContinuationParameters
        navigator = ContinuationNavigator(nav_map,item['steering'],ContinuationParameters(**plan['continuation']))
    else:
        navigator = LocalNavigator(nav_map, item['steering'], PlannerParameters(**plan['planner']))
    intent_selector = None
    if item.get('intent'):
        from channel_competition.intent.adapter import IntentSelector
        intent_selector = IntentSelector(item['intent'], plan['intent_model_folder'], course.goal,
                                         intervention=item.get('intent_intervention'))
        navigator.intent_selector = intent_selector
    navigator.tracker.completion = completion.p
    navigator.tracker.terminal_parameters.update(plan.get('terminal',{}))
    rng = np.random.default_rng(seed+390031)
    keys = ('time', 'pose', 'true_twist', 'heading', 'measured', 'command', 'desired', 'clearance',
            'tilt', 'height', 'true_dwell_s', 'latency_ms', 'heading_error', 'speed_error',
            'heading_variance', 'observed_dwell_s', 'heading_bound_rad', 'visible', 'mode',
            'goal_heading', 'goal_error', 'expression', 'pfl', 'actor_centers', 'target',
            'predicted_clearance', 'feasible_candidates', 'planned_path', 'track_centers', 'track_age',
            'brake_clearance', 'route_changes', 'route_phase', 'departure_remaining')
    keys += ('observed_pose','completion_blocked','completion_distance_m','completion_speed_mps',
             'confirmation_only','terminal_mode','terminal_integral','pi_integral','goal_distance_m',
             'final_heading_error','near_clearance','backup_available','recovery','reserve_reused')
    keys += ('course_used','course_updates','backup_path')
    keys += ('object_status','object_clearance','object_rejections','object_tail_passed','passage_tail_clear_s')
    log = {key: [] for key in keys}
    sensor_log, obstacle_log, history = [], [], {}
    planner_audit=[]
    imu_log=[]
    video_qpos, video_time, video_mocap = [], [], []
    command = np.zeros(2); dwell = 0.; reported = False
    diagnostic_frames = []
    start_step = 0
    if plan.get('resume_checkpoint'):
        from common.go2w.checkpoint import restore
        start_step, state = restore(plan['resume_checkpoint'], base)
        course, world, localization, cues, detector = (state[k] for k in ('course','world','localization','cues','detector'))
        planar_gyro, tracks, estimator, motion, bias_observer = (state[k] for k in ('planar_gyro','tracks','estimator','motion','bias_observer'))
        completion, pi, navigator, intent_selector, rng, history = (state[k] for k in ('completion','pi','navigator','intent_selector','rng','history'))
        command, dwell, reported, log = (state[k] for k in ('command','dwell','reported','log'))
        sensor_log, obstacle_log, planner_audit, imu_log = (state[k] for k in ('sensor_log','obstacle_log','planner_audit','imu_log'))
        video_qpos, video_time, video_mocap, diagnostic_frames = (state[k] for k in ('video_qpos','video_time','video_mocap','diagnostic_frames'))
    navigator.branch_override = plan.get('branch_override')
    if item.get('navigator')=='continuation':
        navigator.p.reserve_clock=plan['continuation'].get('reserve_clock','legacy')
        navigator.p.recovery_curves=plan['continuation'].get('recovery_curves',False)
        navigator.p.prediction_model=plan['continuation'].get('prediction_model','history')
        navigator.p.recovery_origin=plan['continuation'].get('recovery_origin',False)
        navigator.p.absolute_reserve=plan['continuation'].get('absolute_reserve',False)
    if plan.get('branch_future'):
        course.spec=dict(course.spec,future_variant=plan['branch_future'])
    if not video:video_qpos,video_time,video_mocap=[],[],[]
    interaction_outcome=None
    for step in range(start_step, round(plan['deadline_s']/DT)):
        if step in plan.get('checkpoint_steps', []):
            from common.go2w.checkpoint import capture
            capture(folder/f'{label}_step{step}.pkl.gz', base, locals(), step)
        navigator.audit = any(lo <= step*DT <= hi for lo,hi in plan.get('audit_windows', []))
        t = step*DT
        pose, true_gyro = sensor_reading(base)
        centers = course.centers(t)
        localized = localization.update(pose, true_gyro, step)
        packets = cues.sample(pose, step, course.landmarks, course.visible(pose[:2], centers))
        detections = detector.sample(pose, centers, course.actors, course.obstacles, step)
        gyro_noise=.006+rng.normal(0.,.008)
        gyro = planar_gyro.sample(base,gyro_noise) if planar_gyro is not None else true_gyro+gyro_noise
        if planar_gyro is not None:
            imu_log.append([step,planar_gyro.last['roll'],planar_gyro.last['pitch'],
                            *planar_gyro.last['body_gyro'],gyro])
        tick = time.perf_counter()
        estimate = estimator.update(gyro, packets, step,
            position=localized['pose'][:2] if localized is not None else None,
            velocity=localization.velocity_world)
        motion.update(estimator, gyro, localized['pose'][:2] if localized is not None else None, command, step)
        observed = np.r_[localized['pose'][:2] if localized is not None else [0., 0.], estimator.heading]
        history[step] = (observed.copy(), float(estimator.covariance[0, 0])); history.pop(step-100, None)
        if bias_observer is not None:
            bias_observer.update(estimator,gyro,packets,history,step)
            observed[2]=estimator.heading
            history[step]=(observed.copy(),float(estimator.covariance[0,0]))
        tracks.update(detections, history)
        for frame in detections:
            for detection in frame['detections']:
                obstacle_log.append([step, frame['step'], ('crossing','occupying').index(detection['identity']),
                                     *detection['relative'], detection['radius']])
        frame = packets[-1] if packets else None
        bearings = {o['identity']:o['bearing'] for o in frame['observations']} if frame else {}
        sensor_log.append([step, gyro, frame['step'] if frame else -1,
            bearings.get('tag17', np.nan), bearings.get('tag42', np.nan),
            *(localized['pose'][:2] if localized is not None else [np.nan, np.nan]), *localization.velocity_world])
        if localized is None:
            base.step([0.,0.,0.], step_observer=world); continue
        yaw_rate = gyro-estimator.x[1]
        forward = np.array([np.cos(estimator.heading), np.sin(estimator.heading)])
        measured = np.array([localization.velocity_world@forward, yaw_rate])
        if intent_selector is not None:
            intent_selector.previous_command = command.copy()
        desired = navigator.command(observed, measured, estimator.covariance[0, 0], tracks, step)
        if navigator.audit and step%navigator.p.replan_steps == 0 and not navigator.terminal:
            from copy import deepcopy
            diagnostic_frames.append(dict(step=step, time_s=t, pose=pose.copy(), observed=observed.copy(),
                measured=measured.copy(), variance=float(estimator.covariance[0,0]),
                desired=desired.copy(), last=deepcopy(navigator.last),
                reserve_step=getattr(navigator,'reserve_step',None),
                reserve_commands=deepcopy(getattr(navigator,'reserve_commands',None)),
                tracked_state=deepcopy(tracks.tracks),motion_axes=deepcopy(getattr(navigator,'motion_axes',{})),
                executing_path=navigator.path.copy(),
                **deepcopy(navigator.diagnostics)))
        if item.get('navigator')=='passage' and step%navigator.p.replan_steps==0 and not navigator.terminal:
            planner_audit.append(dict(step=step,time_s=t,**navigator.diagnostics))
        settled = completion.update(observed, localization.velocity_world, yaw_rate,
                                    estimator.covariance[0, 0], course.goal, navigator.terminal)
        command = pi.update(desired, measured)
        latency = (time.perf_counter()-tick)*1000
        heading_error = float(wrap(estimator.heading-pose[2]))
        true_v = float((base.data.xmat[base.base_id].reshape(3,3).T@base.data.qvel[:3])[0])
        base.step([command[0], 0., command[1]], step_observer=world)
        if video and (step%2 == 0 or settled):
            video_qpos.append(base.data.qpos.copy()); video_time.append((step+1)*DT)
            video_mocap.append(base.data.mocap_pos.copy())
        truth = base.measure()
        actual = np.array([truth['x_m'],truth['y_m'],truth['yaw_rad']])
        good = (np.linalg.norm(actual[:2]-course.goal[:2]) < .05 and abs(wrap(actual[2]-course.goal[2])) < .1
                and truth['speed_mps'] < .04 and abs(truth['yaw_rate_rps']) < .08)
        dwell = dwell+DT if good else 0.
        steering = navigator.steering.last
        forecast = tracks.forecasts(step, [0.])
        track_lookup = {r['identity']:r for r in forecast}
        values = dict(time=t,pose=actual,true_twist=[truth['vx_mps'],truth['yaw_rate_rps']],
            heading=estimator.heading, measured=measured, command=command, desired=desired,
            clearance=course.clearance(actual,course.centers((step+1)*DT)),tilt=truth['tilt_rad'],height=truth['height_m'],
            true_dwell_s=dwell,latency_ms=latency,heading_error=heading_error,speed_error=measured[0]-true_v,
            heading_variance=estimator.covariance[0,0],**completion.last,
            visible=[identity in course.visible(pose[:2], centers) for identity in ('tag17','tag42')],
            mode=navigator.mode,goal_heading=steering.get('goal_heading',0.),goal_error=steering.get('goal_error',0.),
            expression=steering.get('expression',False),pfl=steering.get('populations',np.zeros((3,12))),
            actor_centers=course.centers((step+1)*DT),target=navigator.target.copy(),
            predicted_clearance=navigator.last['predicted_clearance'],feasible_candidates=navigator.last['feasible'],
            planned_path=navigator.path[np.linspace(0,len(navigator.path)-1,51).astype(int)].copy(),
            track_centers=[track_lookup[o['name']]['centers'][0] if o['name'] in track_lookup else [np.nan,np.nan] for o in course.actors],
            track_age=[(step-tracks.tracks[o['name']]['step'])*DT if o['name'] in tracks.tracks else np.nan for o in course.actors],
            brake_clearance=navigator.last.get('brake_clearance',np.nan),
            route_changes=navigator.last.get('route_changes',0),route_phase=navigator.last.get('phase',0),
            departure_remaining=max(0.,(navigator.last.get('departure_step',step)-step)*DT),
            observed_pose=observed.copy(),
            terminal_mode=navigator.tracker.mode if navigator.terminal else 'navigation',
            terminal_integral=[navigator.tracker.pose_integral,navigator.tracker.yaw_integral],
            pi_integral=pi.integral.copy(),goal_distance_m=float(np.linalg.norm(observed[:2]-course.goal[:2])),
            final_heading_error=float(wrap(course.goal[2]-observed[2])),
            near_clearance=navigator.last.get('near_clearance',navigator.last['predicted_clearance']),
            backup_available=navigator.last.get('backup_available',False),
            recovery=navigator.last.get('recovery',False) if not navigator.terminal else False,
            reserve_reused=navigator.last.get('reserve_reused',False) if not navigator.terminal else False)
        backup=getattr(navigator,'reserve_path',navigator.path)
        values.update(course_used=motion.last['course_used'],course_updates=motion.accepted,
            backup_path=backup[np.linspace(0,len(backup)-1,51).astype(int)].copy())
        object_status=getattr(navigator,'object_status',{})
        values.update(object_status=[track_lookup.get(o['name'],{}).get('status','unseen') for o in course.actors],
            object_clearance=[object_status.get(o['name'],{}).get('selected_clearance_m',np.nan) if not navigator.terminal else np.nan for o in course.actors],
            object_rejections=[object_status.get(o['name'],{}).get('rejected_candidates',0) if not navigator.terminal else 0 for o in course.actors],
            object_tail_passed=[object_status.get(o['name'],{}).get('tail_passed_s') or np.nan for o in course.actors],
            passage_tail_clear_s=navigator.last.get('tail_clear_s',np.nan) if not navigator.terminal else np.nan)
        for key in keys: log[key].append(values[key])
        if plan.get('interaction_branch'):
            begin_s=plan['interaction_branch']['start_step']*DT
            contacts=[e for e in world.contact_events if e['physics_time_s']>=begin_s-1e-9]
            rear=actual[0]-FOOTPRINT[0]*abs(np.cos(actual[2]))-FOOTPRINT[1]*abs(np.sin(actual[2]))
            clear_tail=all(rear>c[0]+obj['half_size'][0]+.12
                for c,obj in zip(course.centers((step+1)*DT),course.actors))
            if contacts:
                interaction_outcome=dict(status='contact',time_s=contacts[0]['physics_time_s'],contact=contacts[0]);break
            if clear_tail and navigator.last.get('feasible',0)>0:
                interaction_outcome=dict(status='complete',time_s=(step+1)*DT);break
        if truth['height_m'] < .22 or truth['tilt_rad'] > .7: break
        if settled: reported=True; break
    a = {key:np.asarray(value) for key,value in log.items()}
    source = folder/f'{label}_{spec["name"]}_s{seed}.npz'
    np.savez_compressed(source,**a,sensor_replay=np.asarray(sensor_log),obstacle_replay=np.asarray(obstacle_log),imu_replay=np.asarray(imu_log),
        video_qpos=np.asarray(video_qpos),video_time=np.asarray(video_time),video_mocap=np.asarray(video_mocap),
        **estimator.snapshot())
    arrived = np.flatnonzero(a['true_dwell_s'] >= .6-1e-9)
    wait = (a['mode']==0)&(np.linalg.norm(a['pose'][:,:2]-course.goal[:2],axis=1)>.5)
    bouts = np.flatnonzero(np.diff(np.r_[False,wait].astype(int))==1)
    region=np.flatnonzero(np.linalg.norm(a['pose'][:,:2]-course.goal[:2],axis=1)<.35)
    row = dict(method=label,task=spec['name'],spec=spec,seed=seed,platform='Go2-W',source=str(source),
        navigator=item.get('navigator','sampled'),
        **episode_metrics(a,course,world,reported,(step+1)*DT),physically_arrived=bool(len(arrived)),
        first_true_arrival_s=float(a['time'][arrived[0]]+DT) if len(arrived) else None,
        first_goal_region_s=float(a['time'][region[0]]+DT) if len(region) else None,
        confirmation_delay_s=float((step+1)*DT-a['time'][arrived[0]]-DT) if reported and len(arrived) else None,
        terminal_mode_seconds={str(mode):float((a['terminal_mode']==mode).sum()*DT) for mode in np.unique(a['terminal_mode']) if mode!='navigation'},
        confirmation_only_s=float(((a['mode']==4)&a['confirmation_only']).sum()*DT),
        completion_block_seconds={name:float(((a['mode']==4)&((a['completion_blocked']&bit)!=0)).sum()*DT)
            for bit,name in ((2,'position'),(4,'heading'),(8,'heading_confidence'),(16,'speed'),(32,'yaw_rate'),(64,'dwell'))},
        wait_seconds=float(wait.sum()*DT),wait_bouts=len(bouts),decision_switches=navigator.switches,
            mode_seconds={name:float((a['mode']==mode).sum()*DT) for mode,name in enumerate(('wait','advance','left_detour','right_detour','dock','retreat'))},
        no_feasible_plans=navigator.no_feasible,landmark_hidden_fraction=float((~a['visible']).mean()),
        simulated_seconds=float(base.data.time),wall_seconds=time.perf_counter()-started,
        estimator_budget=estimator.budget(),planner_budget=navigator.budget(),track_budget=tracks.budget(),motion_budget=motion.budget(),
        video_frames=len(video_qpos),gradient_updates=0)
    row['penalized_time_s'] = row['elapsed_s'] if row['completed'] else plan['deadline_s']
    row['contact_events'] = world.contact_events
    row['contact_pair_seconds'] = [{'pair':[base.model.geom(g).name for g in pair],
        'seconds':count*base.model.opt.timestep} for pair,count in world.pair_steps.items()]
    row['resumed_from'] = plan.get('resume_checkpoint')
    row['executed_task_seconds']=(step+1-start_step)*DT
    row['initialization_seconds']=initialization_seconds
    row['recording_interval_s']=[float(video_time[0]),float(video_time[-1])] if video_time else None
    row['branch_future'] = plan.get('branch_future')
    if plan.get('interaction_branch'):
        row['interaction_outcome']=interaction_outcome or dict(status='censored',time_s=(step+1)*DT)
        row['interaction_outcome']['duration_s']=row['interaction_outcome']['time_s']-plan['interaction_branch']['start_step']*DT
        branch=a['time']>=plan['interaction_branch']['start_step']*DT-1e-9
        minimum=float(a['clearance'][branch].min())
        row['interaction_outcome']['minimum_footprint_clearance_m']=minimum
        if row['interaction_outcome']['status']!='contact' and (minimum<.05 or (a['tilt'][branch]>.35).any()):
            row['interaction_outcome']['status']='safety_violation'
        row['scope']='interaction branch; not a complete navigation acceptance episode'
    if diagnostic_frames:
        from common.go2w.checkpoint import save_trace
        trace_path=source.with_name(source.stem+'_diagnostic.pkl.gz')
        save_trace(trace_path,diagnostic_frames)
        row['diagnostic_trace']=str(trace_path)
    if intent_selector is not None:
        intent_path = source.with_name(source.stem+'_intent.json')
        intent_selector.save(intent_path)
        records = intent_selector.records
        row['intent'] = dict(method=item['intent'], trace=str(intent_path),
            plans=len(records), changed_candidates=sum(r['changed_candidate'] for r in records),
            overrides={reason:sum(r['override']==reason for r in records)
                       for reason in sorted({r['override'] for r in records})},
            intervention_applied=intent_selector.intervened)
    if planner_audit:
        audit_path=source.with_name(source.stem+'_planner.json')
        save_json(audit_path,planner_audit)
        row.update(planner_diagnostics=str(audit_path),object_passage_times=getattr(navigator,'passage_times',{}))
    row['gyro_interface']=dict(tilt_compensated=planar_gyro is not None,
        tilt_std_rad=planar_gyro.tilt_std if planar_gyro is not None else None,
        absolute_imu_yaw_supplied=False,hardware_validated=False)
    row['bearing_rate_bias']=bias_observer.budget() if bias_observer is not None else None
    rear=a['pose'][:,0]-FOOTPRINT[0]*abs(np.cos(a['pose'][:,2]))-FOOTPRINT[1]*abs(np.sin(a['pose'][:,2]))
    row['true_object_passages']={}
    for j,obj in enumerate(course.actors):
        passed=rear>a['actor_centers'][:,j,0]+obj['half_size'][0]
        first=np.flatnonzero(passed)
        row['true_object_passages'][obj['name']]=dict(first_tail_clear_s=float(a['time'][first[0]]+DT) if len(first) else None,
            reentries=int((np.diff(passed.astype(int))<0).sum()))
    save_json(source.with_suffix('.json'),row)
    print(label,spec['name'],seed,'safe',row['safe_completed'],'collision',row['collision'],
          'time',row['elapsed_s'],'wait',round(row['wait_seconds'],2),'switches',row['decision_switches'],flush=True)
    return row


def mechanism(root):
    folder=root/'mechanism'; folder.mkdir(parents=True,exist_ok=False)
    error=np.linspace(-np.pi,np.pi,721)
    full=GoalSteering('pfl'); ordinary=GoalSteering('ordinary')
    reduced=GoalSteering('pfl',SteeringParameters(pfl2_weight=0.))
    turns=np.stack([controller.predict(np.zeros_like(error),error) for controller in (full,reduced,ordinary)])
    np.savez_compressed(folder/'steering.npz',error=error,turns=turns)
    row=dict(angles=len(error),methods=['pfl','without_pfl2_rematched_slope','ordinary'],
        description='Declared angular sweep before any physical episode; PFL2-off has the same small-error gain, and is a computational intervention, not anatomical evidence.',
        small_error_gain=2.,budget=full.budget(),
        maximum_command_rad_s=float(abs(turns).max()),
        source='https://pmc.ncbi.nlm.nih.gov/articles/PMC10881397/',
        author_code='https://github.com/wilson-lab/WesteindeWilson_AnalysisCode',
        physical_episodes=0)
    save_json(folder/'summary.json',row); save_json(root/'development_protocol.json',protocol())
    print('Implemented PFL and ordinary goal readouts; angular sweep saved.',flush=True)


def physics(root,stage,workers):
    plan=json.loads((root/('frozen.json' if stage=='validate' else 'development_protocol.json')).read_text(encoding='utf8'))
    folder=root/stage;folder.mkdir(parents=True,exist_ok=False)
    seeds=plan['validation_seeds'] if stage=='validate' else plan['development_seeds']
    jobs=[]
    for seed in seeds:
        for original in plan['tasks']:
            spec=dict(original)
            if stage=='validate':
                index=seeds.index(seed)
                spec.update(length=[7.6,8.4,8.][index%3],mirror=-1 if index%2==0 else 1,phase=[.7,-.4,1.1][index%3])
            for label,item in plan['methods'].items():
                jobs.append((folder,label,item,spec,seed,plan,seed==seeds[0]))
    save_json(folder/'protocol.json',dict(plan=plan,seeds=seeds,episodes=len(jobs),stage=stage))
    with ProcessPoolExecutor(max_workers=workers) as pool: rows=list(pool.map(navigate,jobs))
    save_json(folder/'episodes.json',rows)


def freeze(root):
    plan=json.loads((root/'development_protocol.json').read_text(encoding='utf8'))
    path=root/'frozen.json'
    if path.exists(): raise FileExistsError(path)
    save_json(path,plan)
    folder=root/'frozen_code';folder.mkdir()
    for name in ('transient_persistent/goal_steering.py','transient_persistent/registered_mapping.py',
                 'common/go2w/dynamic_navigation.py','common/go2w/dynamic_sensing.py','common/go2w/base.py',
                 'channel_competition/dynamic_experiment.py'):
        shutil.copy2(HERE.parent/name,folder/Path(name).name)
    print('Frozen',path,flush=True)


def dynamic_summary(rows, deadline):
    summaries=mapping_summary(rows)
    for entry in summaries:
        group=[r for r in rows if r['method']==entry['method']]
        safe=[r for r in group if r['safe_completed']]
        entry['safe_penalized_time_s']=float(np.mean([r['elapsed_s'] if r['safe_completed'] else deadline for r in group]))
        entry['safe_arrival_mean_s']=float(np.mean([r['elapsed_s'] for r in safe])) if safe else None
        entry['physical_arrivals']=sum(r['physically_arrived'] for r in group)
        entry['safe_physical_arrivals']=sum(r['physically_arrived'] and not r['collision'] and not r['safety_violation'] for r in group)
    return summaries


def decision_diagnostics(row):
    with np.load(row['source']) as a:
        moving=(a['mode']!=0)&(a['mode']!=4)
        speed=np.r_[0.,np.linalg.norm(np.diff(a['pose'][:,:2],axis=0),axis=1)/DT]
        stopped=(speed<.05)&(a['mode']!=4)
        changes=np.diff(np.r_[False,stopped,False].astype(int))
        starts,ends=np.flatnonzero(changes==1),np.flatnonzero(changes==-1)
        long_stops=(ends-starts)*DT>=.3
        violations=np.flatnonzero(a['clearance']<.05)
        nearest=None; no_candidate_fraction=None; violation_heading=None
        if len(violations):
            from common.go2w.coordination_task import rectangle, FOOTPRINT, polygon_clearance
            i=int(violations[0]);course=DynamicCourse(row['spec'])
            body=rectangle(a['pose'][i,:2],FOOTPRINT,a['pose'][i,2])
            obstacles=[(o['name'],o['center'],o['half_size']) for o in course.obstacles]
            obstacles += [(o['name'],center,o['half_size']) for o,center in zip(course.actors,a['actor_centers'][i])]
            nearest=min(obstacles,key=lambda o:polygon_clearance(body,rectangle(o[1],o[2],0.)))[0]
            no_candidate_fraction=float((a['feasible_candidates'][max(0,i-50):i+1]==0).mean())
            violation_heading=float(a['heading_error'][i])
        return dict(method=row['method'],task=row['task'],seed=row['seed'],
            physical_stop_bouts_03s=int(long_stops.sum()),physical_stopped_seconds=float(((ends-starts)[long_stops]*DT).sum()),
            moving_turn_saturated_fraction=float((abs(a['desired'][moving,1])>=.949).mean()) if moving.any() else None,
            moving_goal_error_median_rad=float(np.median(abs(a['goal_error'][moving]))) if moving.any() else None,
            moving_antigoal_fraction=float((abs(a['goal_error'][moving])>3*np.pi/4).mean()) if moving.any() else None,
            first_clearance_violation_s=float(a['time'][violations[0]]) if len(violations) else None,
            nearest_obstacle_at_first_violation=nearest,
            no_candidate_fraction_previous_second=no_candidate_fraction,
            heading_error_at_first_violation=violation_heading,
            last_true_dwell_s=float(a['true_dwell_s'][-1]),
            scope='Post-processing of actual physical trajectories; stop and saturation counts are descriptive, not labels of unnecessary waiting or independent frame samples.')


def report(root):
    stages={p.parent.name:json.loads(p.read_text(encoding='utf8')) for p in root.glob('*/episodes.json')}
    rows=[r for group in stages.values() for r in group]
    validation=stages.get('validate',[])
    frozen=json.loads((root/'frozen.json').read_text(encoding='utf8')) if (root/'frozen.json').exists() else None
    mechanism_result=json.loads((root/'mechanism/summary.json').read_text(encoding='utf8')) if (root/'mechanism/summary.json').exists() else {}
    deadline=frozen['deadline_s'] if frozen else 60.
    same_input=[]
    lookup={(r['method'],r['task'],r['seed']):r for r in validation}
    for row in validation:
        if row['method']!='single_map': continue
        other=lookup['memory_bank',row['task'],row['seed']]
        with np.load(row['source']) as a,np.load(other['source']) as b:
            same_input.append(dict(task=row['task'],seed=row['seed'],
                heading_equal=bool(np.array_equal(a['heading'],b['heading'])),
                command_equal=bool(np.array_equal(a['command'],b['command'])),
                poses_equal=bool(np.array_equal(a['pose'],b['pose']))))
    results=dict(stages=stages,frozen_protocol=frozen,
        validation=dynamic_summary(validation,deadline) if validation else [],
        by_condition={task:dynamic_summary([r for r in validation if r['task']==task],deadline) for task in sorted({r['task'] for r in validation})},
        failures=[r for r in rows if not r['safe_completed']],
        costs=dict(physical_episodes=len(rows),development_episodes=len(rows)-len(validation)-len(stages.get('regression',[]))-len(stages.get('video_reproduction',[])),
            regression_episodes=len(stages.get('regression',[])),validation_episodes=len(validation),
            video_reproduction_episodes=len(stages.get('video_reproduction',[])),
            simulated_seconds=sum(r['simulated_seconds'] for r in rows),episode_wall_seconds=sum(r['wall_seconds'] for r in rows),
            control_samples=sum(r['control_samples'] for r in rows),new_training=0,new_body_calibration=0,
            pretrained_policy_parameters=195984,pretraining_cost=None,monetary_cost=None,
            mechanism_angles=mechanism_result.get('angles',0),mechanism_variants=len(mechanism_result.get('methods',[])),
            diagnostic_replay_frames=(frozen or {}).get('offline_diagnostic_replay',{}).get('frames',0)),
        decisions={label:dict(episodes=len(group),physical_arrivals=sum(r['physically_arrived'] for r in group),
            wait_mean_s=float(np.mean([r['wait_seconds'] for r in group])),
            wait_bouts_mean=float(np.mean([r['wait_bouts'] for r in group])),
            switches_mean=float(np.mean([r['decision_switches'] for r in group])))
            for label in sorted({r['method'] for r in validation}) if (group:=[r for r in validation if r['method']==label])},
        paired={label:paired_safety_efficiency(validation,label,'memory_bank') for label in ('single_map','bio_goal')} if validation else {},
        single_versus_bank_exact=same_input,
        video_reproduction=json.loads((root/'video_reproduction/comparison.json').read_text(encoding='utf8')) if (root/'video_reproduction/comparison.json').exists() else None,
        decision_diagnostics=[decision_diagnostics(r) for r in validation],
        episode_intervals=episode_rate_intervals(validation) if validation else [],
        videos=[json.loads(p.read_text(encoding='utf8')) for p in (root/'videos').glob('*.json')])
    target=HERE/'dynamic_navigation_results.json' if root.resolve()==DEFAULT.resolve() else root/'report.json'
    save_json(target,results); print(json.dumps(results['validation'],indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('mechanism','develop','refine','freeze','validate','report'))
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--stage-name',help='Separate directory for a recorded development revision.')
    args=parser.parse_args()
    if args.stage in ('develop','refine','validate'): physics(args.root,args.stage_name or args.stage,args.workers)
    else: globals()[args.stage](args.root)


if __name__=='__main__': main()
