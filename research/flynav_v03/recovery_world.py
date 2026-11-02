"""Complete causal recovery snapshots and unchanged-physics student rollouts."""
import copy
from time import perf_counter
import numpy as np
from research.flynav_v03.features import Frontend
from research.flynav_v03.world import World,ACTIONS
from research.flynav_v03.dagger_collect import world_snapshot,policy_action,KEYS
from research.flynav_v03.recovery_data import TYPES,classify,geometry


def capture(env,front,history,states,prefix,source,kind):
    physical=world_snapshot(env)
    physical.update(velocities=env.velocities.copy(),radii=env.radii.copy(),goal=env.goal.copy(),
        initial_distance=float(env.initial_distance),rng_state=copy.deepcopy(env.rng.bit_generator.state),
        previous_image=env.previous_image.copy() if env.previous_image is not None else None)
    return dict(scene=env.scene,condition=env.condition,world=physical,
        encoder_previous=front.encoder.previous.copy(),encoder_previous_mask=front.encoder.previous_mask.copy(),
        local_states=copy.deepcopy(front.local.states),history=[{k:r[k].copy() for k in KEYS} for r in history],
        physical_history=copy.deepcopy(states[:-1]),prefix=copy.deepcopy(prefix),
        source=source,recovery_type=TYPES[kind],remaining_steps=env.cfg['policy_steps']-env.steps)


def restore(snapshot,world):
    state=snapshot['world'];env=World(snapshot['scene'],world,snapshot['condition']);front=Frontend()
    for key in ['position','motion','pending','obstacles','velocities','radii','goal']:setattr(env,key,np.array(state[key],float).copy())
    for key in ['heading','time','steps','path','initial_distance']:setattr(env,key,state[key])
    env.rng.bit_generator.state=copy.deepcopy(state['rng_state'])
    env.previous_image=state['previous_image'].copy() if state['previous_image'] is not None else None
    front.encoder.previous=snapshot['encoder_previous'].copy();front.encoder.previous_mask=snapshot['encoder_previous_mask'].copy()
    front.local.states=copy.deepcopy(snapshot['local_states'])
    return env,front,copy.deepcopy(snapshot['history']),copy.deepcopy(snapshot['physical_history'])


def observe(env,front,history):
    started=perf_counter();image,mask=env.render();render_ms=(perf_counter()-started)*1000
    tick=perf_counter();rec=front.step(image,env.cfg['dt'],mask);encoder_ms=(perf_counter()-tick)*1000
    if rec is not None:
        rec['context']=env.context()
        if len(history)==16:history.clear()
        history.append(rec)
    return rec,render_ms,encoder_ms,started


def find_snapshot(scene,world,cfg,target,models):
    attempts=[]
    for source in ['historical_Bio_41','historical_Small_43','fixed_prefix']:
        env=World(scene,world);front=Frontend();history=[];states=[];prefix=[]
        for _ in range(world['policy_steps']):
            before=world_snapshot(env);states.append(before);kind=classify(scene,world,states,cfg)
            if kind==target and front.encoder.previous is not None:
                snapshot=capture(env,front,history,states,prefix,source,kind)
                return snapshot,attempts
            rec,_,_,_=observe(env,front,history)
            if rec is None:action=7
            elif source!='fixed_prefix':action=policy_action(models[source],history)
            elif target==2:action=0 if env.steps<10 else 7
            elif target==3:action=0 if env.steps<10 else 3
            else:action=0
            result=env.step(action);prefix.append(dict(step=before['steps'],before=before,queued_action=action,
                executed=result['executed'],after=world_snapshot(env),success=bool(result['success']),collision=bool(result['collision'])))
            if result['success'] or result['collision']:break
        attempts.append(dict(source=source,steps=env.steps,success=int(result['success']),collision=int(result['collision']),target_found=False))
    return None,attempts


def rollout(model,scene,world,cfg,*,snapshot=None,condition='clean',reference=False):
    if snapshot is None:
        env=World(scene,world,condition);front=Frontend();history=[];states=[]
    else:env,front,history,states=restore(snapshot,world)
    begin_steps=env.steps;begin_time=env.time;begin_path=env.path;initial_distance=float(np.linalg.norm(env.goal-env.position))
    trace=[];speeds=[];cover=[];first_recovery=None;normal_streak=0;again=False;progress2=None;near_turn=False;queries=0
    wall=perf_counter();has_recovery=False
    for _ in range(world['policy_steps']-begin_steps):
        before=world_snapshot(env);states.append(before);kind=classify(scene,world,states,cfg)
        distance,bearing,gap=geometry(scene,world,before);policy_ms=0.;render_ms=0.;encoder_ms=0.;coverage=0.
        if reference:
            started=perf_counter();ready=bool(env.steps>0 or snapshot is not None)
            if ready:action=env.teacher();queries+=1
            else:action=7
        else:
            rec,render_ms,encoder_ms,started=observe(env,front,history);ready=rec is not None
            if ready:
                tick=perf_counter();action=policy_action(model,history);policy_ms=(perf_counter()-tick)*1000;coverage=float(rec['valid'].mean())
            else:action=7
        latency=(perf_counter()-started)*1000
        result=env.step(action);after=world_snapshot(env);speed=float(env.motion[0]);speeds.append(speed);cover.append(coverage)
        if gap<.6 and abs(env.motion[1])>.2 and distance>1.:near_turn=True
        elapsed=env.time-begin_time
        has_recovery|=kind!=0
        if has_recovery and kind==0 and abs(bearing)<=np.deg2rad(cfg['misaligned_degrees']) and speed>.25:normal_streak+=1
        else:normal_streak=0
        if first_recovery is None and normal_streak>=5:first_recovery=elapsed
        if first_recovery is not None and kind!=0:again=True
        if progress2 is None and elapsed>=2.-1e-8:progress2=initial_distance-float(np.linalg.norm(env.goal-env.position))
        executed=int(np.argmin(np.linalg.norm(ACTIONS-np.array(result['executed']),axis=1)))
        trace.append(dict(step=before['steps'],relative_step=before['steps']-begin_steps,observation_time=before['time'],
            ready=ready,recovery_type=TYPES[kind],student_action=None if reference else action,queued_action=action,
            executed_action=executed,requested_v=result['requested'][0],requested_w=result['requested'][1],
            executed_v=result['executed'][0],executed_w=result['executed'][1],measured_v=speed,measured_w=float(env.motion[1]),
            before=before,after=after,gap_m=gap,goal_bearing=bearing,goal_distance=distance,
            success=bool(result['success']),collision=bool(result['collision']),teacher_takeover=False,
            latency_ms=latency,render_ms=render_ms,encoder_ms=encoder_ms,policy_ms=policy_ms,flow_coverage=coverage))
        if result['success'] or result['collision']:break
    terminal_distance=float(np.linalg.norm(env.goal-env.position))
    if progress2 is None:progress2=initial_distance-terminal_distance
    metric=dict(success=int(result['success']),collision=int(result['collision']),timeout=int(not result['success'] and not result['collision']),
        environment_steps=env.steps-begin_steps,duration_s=env.time-begin_time,remaining_budget_steps=world['policy_steps']-begin_steps,
        stationary_s=float(np.sum(np.abs(speeds)<.05)*world['dt']),mean_speed=float(np.mean(speeds)),
        path_m=env.path-begin_path,terminal_goal_distance=terminal_distance,goal_progress=initial_distance-terminal_distance,
        goal_region_path_efficiency_lower_bound=max(0.,initial_distance-world['goal_tolerance'])/max(env.path-begin_path,max(0.,initial_distance-world['goal_tolerance'])) if result['success'] else 0.,
        progress_first_2s=progress2,first_effective_recovery_s=first_recovery,recovered_direction=int(first_recovery is not None),
        recurrence_after_recovery=int(again),near_turn_before_goal=int(near_turn),flow_coverage=float(np.mean(cover)),
        teacher_queries=queries,teacher_takeovers=0,wall_seconds=perf_counter()-wall)
    return metric,trace


def offline_agreement(scene,world,trace,condition='clean'):
    # Called after the trajectory is complete; never feeds the student.
    total=0;correct=0;by={k:[0,0] for k in TYPES[1:]};annotations=[]
    env=World(scene,world,condition)
    for i,r in enumerate(trace):
        if not r['ready'] or r['recovery_type']=='normal' or not (i==0 or i%8==0):continue
        state=r['before']
        for k in ['position','motion','pending','obstacles']:setattr(env,k,np.array(state[k],float))
        for k in ['heading','time','steps','path']:setattr(env,k,state[k])
        label=env.teacher();right=int(label==r['student_action']);total+=1;correct+=right
        by[r['recovery_type']][0]+=right;by[r['recovery_type']][1]+=1
        annotations.append(dict(step=r['step'],recovery_type=r['recovery_type'],expert_action=label,student_action=r['student_action'],correct=right))
    return dict(offline_recovery_labels=total,offline_recovery_correct=correct),annotations
