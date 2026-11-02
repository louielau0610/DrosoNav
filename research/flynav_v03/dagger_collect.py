"""Causal student rollouts, explicit expert labels, delayed command logging."""
import copy
from time import perf_counter
import numpy as np
import torch
from research.flynav_v03.features import Frontend,stack_records
from research.flynav_v03.experiment import FEATURE_KEYS
from research.flynav_v03.world import World,ACTIONS

KEYS=FEATURE_KEYS+['context']


def pack(records,labels):
    bank=stack_records(records);answer={}
    for key in KEYS:
        blocks=[]
        for start in range(0,len(records),16):
            a=bank[key][start:start+16];blocks.append(np.concatenate([a,np.repeat(a[-1:],16-len(a),0)]))
        answer[key]=np.array(blocks,dtype=np.float32)
    y=np.asarray(labels,np.int64);target=[];valid=[];startup=[]
    for start in range(0,len(y),16):
        a=y[start:start+16];target.append(np.r_[a,np.repeat(a[-1],16-len(a))])
        valid.append(np.arange(16)<len(a));first=np.zeros(16,bool)
        if start==0:first[0]=True
        startup.append(first)
    answer.update(action=np.array(target),loss_valid=np.array(valid),startup=np.array(startup))
    return answer


def combine(banks):
    return {k:np.concatenate([b[k] for b in banks],0) for k in KEYS+['action','loss_valid','startup']}


def policy_action(model,history):
    x={k:torch.from_numpy(np.stack([r[k] for r in history])[None]) for k in KEYS}
    with torch.no_grad():return int(model(x)['action'][0,-1].argmax())


def world_snapshot(env):
    return dict(position=env.position.tolist(),heading=float(env.heading),motion=env.motion.tolist(),
        pending=env.pending.tolist(),obstacles=env.obstacles.tolist(),time=float(env.time),
        steps=int(env.steps),path=float(env.path))


def restore_world(scene,world,state,condition='clean'):
    env=World(scene,world,condition)
    for key in ['position','motion','pending','obstacles']:setattr(env,key,np.array(state[key],float))
    for key in ['heading','time','steps','path']:setattr(env,key,state[key])
    return env


def expert_recovery(env):
    probe=copy.copy(env)
    for key in ['position','motion','pending','obstacles']:setattr(probe,key,getattr(env,key).copy())
    calls=0
    for _ in range(env.cfg['policy_steps']):
        result=probe.step(probe.teacher());calls+=1
        if result['collision'] or result['success']:break
    return dict(success=int(result['success']),collision=int(result['collision']),
                timeout=int(not result['success'] and not result['collision']),teacher_queries=calls)


def collect_episode(model,scene,world,*,beta=0.,query_expert=True,expert_only=False,
                    pose=None,rng_seed=41,query_limit=None,probe_step=None,condition='clean',identity=None):
    env=World(scene,world,condition)
    if pose is not None:
        env.position=np.array([0.,pose[0]]);env.heading=float(pose[1]);env.initial_distance=float(np.linalg.norm(env.goal-env.position))
    front=Frontend();history=[];records=[];labels=[];queries=[];trace=[];probe=None
    rng=np.random.default_rng(rng_seed);start=perf_counter();times=[];cover=[];speeds=[]
    hazard_start=None;response=None;near_turn=False;recovered=False;recovery_count=0;turn_sum=0.;stationary_turn=0.
    agreement={k:[0,0] for k in ['startup','approach','recovery','cruise']}
    truncated=False
    for step in range(world['policy_steps']):
        image,mask=env.render();tick=perf_counter();rec=front.step(image,world['dt'],mask)
        encoder_ms=(perf_counter()-tick)*1000;policy_ms=0.;expert_ms=0.
        before=world_snapshot(env);expert=None;takeover=False;student=7;phase='warmup';validity=0.
        gap=float(np.min(np.linalg.norm(env.obstacles-env.position,axis=1)-env.radii-world['robot_radius']))
        bearing=float(np.arctan2(np.sin(np.arctan2(*(env.goal-env.position)[::-1])-env.heading),
                                  np.cos(np.arctan2(*(env.goal-env.position)[::-1])-env.heading)))
        if rec is not None:
            rec['context']=env.context();validity=float(rec['valid'].mean());cover.append(validity)
            if len(history)==16:history=[]
            history.append(rec);pstart=perf_counter();student=policy_action(model,history);policy_ms=(perf_counter()-pstart)*1000
            # Teacher is called only AFTER the student's proposal and never enters its input.
            if query_expert:
                pstart=perf_counter();expert=env.teacher();expert_ms=(perf_counter()-pstart)*1000
            takeover=bool(expert_only or (query_expert and rng.random()<beta))
            requested=int(expert if takeover else student)
            phase='startup' if env.path<.15 else ('approach' if gap<.6 else ('recovery' if abs(bearing)>.6 or near_turn else 'cruise'))
            if query_expert:
                records.append({k:rec[k] for k in KEYS});labels.append(expert)
                agreement[phase][0]+=int(student==expert);agreement[phase][1]+=1
        else:requested=7
        elapsed=(perf_counter()-tick)*1000;times.append(elapsed)
        if probe_step is not None and step==probe_step:probe=expert_recovery(env)
        tc,_=env.collision_horizon(1.)
        if hazard_start is None and np.isfinite(tc):hazard_start=env.time
        result=env.step(requested);after=world_snapshot(env);speeds.append(float(env.motion[0]))
        if hazard_start is not None and response is None and (abs(env.motion[1])>.2 or env.motion[0]<.2):response=env.time-hazard_start
        if gap<.45 and abs(env.motion[1])>.2 and not near_turn:near_turn=True;recovery_count+=1
        if near_turn and gap>.65 and abs(bearing)<.35 and env.motion[0]>.25:recovered+=1;near_turn=False
        turn_sum+=abs(env.motion[1])*world['dt']
        if abs(env.motion[0])<.05 and abs(env.motion[1])>.2:stationary_turn+=world['dt']
        row=dict(step=step,observation_time=before['time'],ready=rec is not None,
            student_action=student,expert_action=expert,queued_action=requested,
            executed_action=int(np.argmin(np.linalg.norm(ACTIONS-np.array(result['executed']),axis=1))),
            requested_v=result['requested'][0],requested_w=result['requested'][1],
            executed_v=result['executed'][0],executed_w=result['executed'][1],
            measured_v=float(env.motion[0]),measured_w=float(env.motion[1]),teacher_takeover=takeover,
            beta=beta,phase=phase,flow_coverage=validity,gap_m=gap,goal_bearing=bearing,
            success=bool(result['success']),collision=result['collision'],
            immediate_unavoidable=bool(result['collision']),latency_ms=elapsed,before=before,after=after)
        row.update(encoder_ms=encoder_ms,policy_ms=policy_ms,expert_ms=expert_ms)
        trace.append(row)
        if rec is not None and query_expert:
            queries.append(dict(identity or {},time=before['time'],observation_time=before['time'],
                expert_action=expert,student_action=student,queued_action=requested,executed_action=row['executed_action'],
                teacher_takeover=int(takeover),beta=beta,phase=phase,flow_coverage=validity,
                x=before['position'][0],y=before['position'][1],heading=before['heading'],
                measured_v_before=before['motion'][0],measured_w_before=before['motion'][1],
                next_x=after['position'][0],next_y=after['position'][1],
                next_measured_v=after['motion'][0],next_measured_w=after['motion'][1],
                contact_next_step=int(result['collision'])))
        if result['success'] or result['collision']:break
        if query_limit is not None and len(labels)>=query_limit:truncated=True;break
    metric=dict(success=int(result['success']),collision=int(result['collision']),
        timeout=int(not result['success'] and not result['collision'] and not truncated),budget_truncated=int(truncated),
        environment_steps=env.steps,teacher_queries=len(queries),teacher_takeovers=sum(q['teacher_takeover'] for q in queries),
        takeover_fraction=sum(q['teacher_takeover'] for q in queries)/max(1,len(queries)),
        duration_s=env.time,stationary_s=float(np.sum(np.abs(speeds)<.05)*world['dt']),mean_speed=float(np.mean(speeds)),
        path_m=env.path,path_efficiency_lower_bound=float(env.initial_distance/max(env.initial_distance,env.path)) if result['success'] else 0.,
        terminal_goal_distance=float(np.linalg.norm(env.goal-env.position)),flow_coverage=float(np.mean(cover)) if cover else 0.,
        unknown_fraction=float(np.mean(np.array(cover)==0)) if cover else 1.,
        recovery_events=recovery_count,recovered_events=int(recovered),recovery_rate=int(recovered)/max(1,recovery_count),
        response_latency_s=response,turn_radians=turn_sum,stationary_turn_s=stationary_turn,
        full_rotation=int(turn_sum>=2*np.pi),latency_p50_ms=float(np.median(times[1:])),
        latency_p95_ms=float(np.quantile(times[1:],.95)),wall_seconds=perf_counter()-start,
        diagnostic_teacher_queries=0 if probe is None else probe['teacher_queries'])
    for name,(right,total) in agreement.items():
        metric[name+'_agreement_count']=right;metric[name+'_label_count']=total
    bank=pack(records,labels) if records else None
    return metric,trace,queries,bank,probe
