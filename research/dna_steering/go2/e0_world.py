"""E0 causal event tasks and unchanged Go2 physics/control interface."""
import copy
import time
from dataclasses import asdict
import numpy as np
import mujoco
from .control import Go2Plant, Settings, ReferencePolicy, SIDE

FAMILIES = ('speed_switch', 'turn_start', 'reversal', 'turn_stop', 'combined')
DURATION = 6.4


class TrainingReference(ReferencePolicy):
    """Training-only tuning of the existing reference gains, same S/P decomposition."""
    def __init__(self,gains=None):
        super().__init__()
        self.gains=np.asarray(gains if gains is not None else [1.8,.3,1.2,.046,.3],float)

    def __call__(self,obs):
        g=obs[0][0];demand=.5*g[5];error=.5*g[6]
        heading,damping,limit,feedforward,speed_gain=self.gains
        yaw=np.clip(heading*g[0]-damping*g[4],-limit,limit)
        foot_speed=np.clip(demand+feedforward*np.tanh(demand/.05)+speed_gain*error-SIDE*.16*yaw,0.,.65)
        amplitude=np.clip(foot_speed*self.c.duty/(2*self.c.frequency*self.c.scale),0.,.07)
        self.activity=np.stack([np.clip(1-amplitude/.03,0.,1.),np.clip((amplitude-.03)/.04,0.,1.)],-1)[None]
        return self.activity


def worlds(seed, count, training=True):
    rng = np.random.default_rng(seed)
    result = []
    for j in range(count):
        family = FAMILIES[j % 5]
        sign = 1 if j % 2 else -1
        first, second = float(rng.uniform(1.65, 2.15)), float(rng.uniform(3.55, 4.05))
        angle = float(rng.uniform(.45, .65)) * sign
        initial_speed = .12 if family in ('speed_switch', 'combined') else .18
        if family == 'turn_start' and (j//5) % 2 == 0: initial_speed = 0.
        events = []
        if family == 'speed_switch':
            events = [dict(time=first, speed=.28), dict(time=second, speed=.18)]
        elif family == 'turn_start': events = [dict(time=first, heading=angle)]
        elif family == 'reversal':
            events = [dict(time=first, heading=angle), dict(time=second, heading=-.8*angle)]
        elif family == 'turn_stop':
            second=first+float(rng.uniform(.55,.85))
            events = [dict(time=first, heading=angle), dict(time=second, hold_heading=True)]
        else:
            events = [dict(time=first, heading=angle, speed=.28),
                      dict(time=second, heading=-.8*angle, speed=.16)]
        setting = dict(motor_tau=float(rng.uniform(.006, .012)) if training else .008,
                       friction=float(rng.uniform(.65, .95)) if training else .8)
        case = dict(id=f'e0_{seed}_{j:03d}', base_id=f'e0_{seed}_{j:03d}', family=family,
                    phase0=float(rng.uniform(0., 1.)), initial_speed=initial_speed,
                    events=events, settings=setting, changes=[])
        if training and j % 4 == 1:
            case['changes'] = [dict(time=float(rng.uniform(2.45, 2.9)),
                leg=int(rng.integers(4)), foot_friction=.12, end=4.65)]
        elif training and j % 4 == 2:
            case['changes'] = [dict(time=float(rng.uniform(2.45, 2.9)), motor_tau=.014)]
        result.append(case)
    return result


def confirmation_worlds():
    # Generated only after training/selection is frozen.
    bases = worlds(743301, 10, training=False)
    result = []
    for j, base in enumerate(bases):
        for mirror in (0, 1):
            for phase in (0, 1):
                for condition in ('nominal', 'motor', 'traction', 'combined'):
                    case = copy.deepcopy(base)
                    case.update(id=f'{base["id"]}_m{mirror}_p{phase}_{condition}',
                                mirror=mirror, phase_pair=phase, condition=condition)
                    case['phase0'] = (base['phase0'] + .5*phase + .5*mirror) % 1
                    if mirror:
                        for event in case['events']:
                            if 'heading' in event: event['heading'] *= -1
                    leg = (j % 2) + 2*mirror
                    onset = 2.45 + .06*(j % 3)
                    if condition in ('motor', 'combined'):
                        case['changes'].append(dict(time=onset+.10, motor_tau=.022 if j % 2 else .026))
                    if condition in ('traction', 'combined'):
                        case['changes'].append(dict(time=onset, leg=leg, foot_friction=.05, end=4.75))
                    result.append(case)
    return result


class NumpyPolicy:
    """Frozen CPU inference for ES; same equations and state semantics as Torch."""
    def __init__(self, kind, weights):
        self.kind = kind
        self.w = {k: np.asarray(v)[0].astype(np.float32, copy=True) for k,v in weights.items()}
        self.reset()

    def reset(self):
        self.state = np.tile([1., 0.], (4,1)).astype(np.float32)
        self.hidden = np.zeros((4,3), np.float32)

    def __call__(self, obs):
        g, local = obs[0][0], obs[1][0]
        if self.kind == 'gru':
            x = np.column_stack([np.tile(g, (4,1)), local, SIDE]).astype(np.float32)
            gi = x @ self.w['wi'].T + self.w['bi']
            gh = self.hidden @ self.w['wh'].T + self.w['bh']
            ir, iz, inn = np.split(gi, 3, axis=-1)
            hr, hz, hn = np.split(gh, 3, axis=-1)
            reset = 1/(1+np.exp(-(ir+hr))); update = 1/(1+np.exp(-(iz+hz)))
            candidate = np.tanh(inn+reset*hn)
            self.hidden = (1-update)*candidate+update*self.hidden
            raw = 1/(1+np.exp(-(self.hidden @ self.w['wo'].T+self.w['bo'])))
        else:
            shape = (4,2)
            side = np.broadcast_to(SIDE[:,None], shape).astype(np.float32)
            role = np.broadcast_to(np.array([-1.,1.], np.float32)[None], shape)
            aligned = self.kind.startswith('functional')
            direction = -side*role if aligned else 1.
            expand = lambda value: np.full(shape, value, np.float32)
            loc = np.broadcast_to(local[:,None], (4,2,5))
            features = [expand(g[0])*direction, expand(g[4])*direction,
                expand(g[6])*(role if aligned else 1.), expand(g[1]), loc[...,1], loc[...,2],
                loc[...,3], loc[...,4], side, role, loc[...,0], expand(g[2]), expand(g[5]), expand(g[3])]
            if self.kind.endswith('memory'): features += [self.state, self.state[:,::-1]]
            x = np.stack(features, -1)
            hidden = np.tanh(x @ self.w['w1'].T+self.w['b1'])
            raw = (1/(1+np.exp(-(hidden @ self.w['w2'].T+self.w['b2']))))[...,0]
        self.state = raw.astype(np.float32)
        return self.state.copy()


def task_metrics(trace, case, actual_seconds, wall_seconds, physical_steps):
    t = trace['time']; error = np.abs(trace['error']); speed = np.abs(trace['speed_error'])
    valid = trace['valid'].astype(bool); dt = .02
    common = valid & (t >= .8)
    count = max(1, common.sum())
    fall = actual_seconds < DURATION-1e-6 or bool(trace['fall'].any())
    result = dict(fall=fall, simulated_seconds=actual_seconds, wall_seconds=wall_seconds,
        physical_steps=physical_steps, speed_mae=float(speed[common].sum()/count),
        heading_mae=float(error[common].sum()/count), height_min=float(trace['body'][valid,2].min()),
        roll_pitch_max=float(np.abs(trace['body'][valid,3:5]).max()),
        mechanical_work=float(trace['positive_work'].sum()),
        activity_change=float(np.square(np.diff(trace['raw_activity'][valid],axis=0)).mean()),
        mean_S=float(trace['raw_activity'][common if common.any() else valid,:,0].mean()),
        mean_P=float(trace['raw_activity'][common if common.any() else valid,:,1].mean()),
        P_below_02=float((trace['raw_activity'][common if common.any() else valid,:,1]<.02).mean()))
    early_h=[];early_v=[];late_h=[];late_v=[];delays=[];yaw05=[];yaw15=[];missing=[]
    penalty_h=[[],[]];penalty_v=[[],[]]
    events=trace['resolved_events']+[dict(e,unobserved=True) for e in case['events'][len(trace['resolved_events']):]]
    for event in events:
        te = event['time']; observed=[]
        offsets=np.arange(len(t))-int(round(te/dt))
        for wi,(left,right,hs,vs) in enumerate(((0.,.5,early_h,early_v),(.5,1.5,late_h,late_v))):
            window=(offsets>=round(left/dt))&(offsets<round(right/dt))
            hs.append(float((error[window&valid]*dt).sum()))
            vs.append(float((speed[window&valid]*dt).sum()))
            observed.append(float((window&valid).sum()*dt))
            lost=max(0.,right-left-observed[-1])
            penalty_h[wi].append(hs[-1]+np.pi*lost);penalty_v[wi].append(vs[-1]+.5*lost)
        missing.append(max(0.,1.5-sum(observed)))
        if event.get('heading_change',0.) or event.get('hold_heading') or 'heading' in event:
            if event.get('unobserved'):
                delays.append(1.5);yaw05.append(np.nan);yaw15.append(np.nan)
                continue
            at=min(int(round(te/dt)),len(t)-1)
            direction=np.sign(event.get('heading_change',0.))
            if event.get('hold_heading'):
                direction=-np.sign(trace['body_before'][at,11])
            target=max(abs(event.get('heading_change',0.))*.1,.025)
            yaw=trace['body'][:,5]
            origin=trace['body_before'][at,5]
            displacement=np.unwrap(yaw)-origin
            sample_time=trace['sample_time']
            window=(t>=te)&(sample_time<=te+1.5+1e-9)&valid
            if event.get('hold_heading'):
                reached=window & (np.abs(trace['body'][:,11]) <= .15)
            else: reached=window & (direction*displacement >= target)
            delay=float(sample_time[np.flatnonzero(reached)[0]]-te) if reached.any() else 1.5
            if event.get('hold_heading') and abs(trace['body_before'][at,11])<=.15:delay=0.
            delays.append(max(0.,delay))
            for h,store in ((.5,yaw05),(1.5,yaw15)):
                index=min(max(0,int(round((te+h)/dt))-1),len(t)-1)
                store.append(float(direction*displacement[index]) if valid[index] else np.nan)
    result.update(early_heading_iae=float(np.mean(early_h)),early_speed_iae=float(np.mean(early_v)),
        late_heading_iae=float(np.mean(late_h)),late_speed_iae=float(np.mean(late_v)),
        response_delay=float(np.mean(delays)) if delays else np.nan,
        response_censored=float(np.mean(np.asarray(delays)>=1.5)) if delays else np.nan,
        directed_yaw_05=float(np.mean(yaw05)) if yaw05 else np.nan,
        directed_yaw_15=float(np.mean(yaw15)) if yaw15 else np.nan,
        missing_event_seconds=float(np.mean(missing)))
    result.update(penalized_early_heading_iae=float(np.mean(penalty_h[0])),
        penalized_late_heading_iae=float(np.mean(penalty_h[1])),
        penalized_early_speed_iae=float(np.mean(penalty_v[0])),penalized_late_speed_iae=float(np.mean(penalty_v[1])))
    for left,right,prefix in ((0.,.5,'change_early'),(.5,1.5,'change_late')):
        hs=[];vs=[]
        for change in case['changes']:
            onset=np.ceil(change['time']/.01-1e-9)*.01
            offsets=np.arange(len(t))-int(np.ceil(onset/dt-1e-9))
            mask=(offsets>=round(left/dt))&(offsets<round(right/dt))&valid
            hs.append(float((error[mask]*dt).sum()));vs.append(float((speed[mask]*dt).sum()))
        result[prefix+'_heading_iae']=float(np.mean(hs)) if hs else np.nan
        result[prefix+'_speed_iae']=float(np.mean(vs)) if vs else np.nan
    # Missing data after a fall carry explicit conservative tracking penalties.
    event_cost=.5*(result['penalized_early_heading_iae']/.1+result['penalized_early_speed_iae']/.04)
    event_cost+=.3*(result['penalized_late_heading_iae']/.2+result['penalized_late_speed_iae']/.08)
    whole=(result['heading_mae']/.2+result['speed_mae']/.08)
    posture=float(np.abs(trace['body'][common,3:5]).mean()) if common.any() else .9
    height=float(np.maximum(0.,.27-trace['body'][common,2]).mean()) if common.any() else .27
    result['task_cost']=float(event_cost+.2*whole+.1*posture/.2+.2*height/.05
        +.02*result['mechanical_work']/(149.17*.2*DURATION)+.03*result['activity_change']/.05**2
        +20*fall+10*(1-actual_seconds/DURATION))
    result['joint_pass']=bool(not fall and result['early_heading_iae']<.10 and result['late_heading_iae']<.20
                              and result['early_speed_iae']<.04 and result['late_speed_iae']<.08)
    result['tracking_samples']=int(common.sum())
    if not common.any():result['heading_mae']=result['speed_mae']=np.nan
    return result


def rollout(actor, case, plant=None, collect=True, video=None):
    start=time.perf_counter()
    plant=plant or Go2Plant(visual=video is not None)
    plant.c.motor_tau=case['settings']['motor_tau'];plant.c.friction=case['settings']['friction']
    plant.reset(case['phase0']);c=plant.c
    neutral=np.tile([1.,0.],(4,1));activity=neutral.copy();physical_steps=0
    for _ in range(100):
        tau,_,_=plant.low_level(activity,0.,standing=True)
        for _ in range(5):plant.step(tau);physical_steps+=1
    if isinstance(actor,ReferencePolicy):actor.reset(1)
    else:actor.reset()
    heading=0.;speed=case['initial_speed'];event_index=0;resolved=[];records=[]
    teacher=TrainingReference(case['teacher_gains']) if 'teacher_gains' in case else ReferencePolicy()
    previous_raw=neutral.copy();teacher_previous=neutral.copy()
    frames=[]
    renderer=mujoco.Renderer(plant.model,height=368,width=640) if video else None
    camera=mujoco.MjvCamera();camera.distance=1.6;camera.azimuth=130.;camera.elevation=-22.
    for i in range(640):
        t=i*.01
        while i%2==0 and event_index<len(case['events']) and t+1e-9>=case['events'][event_index]['time']:
            event=copy.deepcopy(case['events'][event_index]);old=heading
            if event.get('hold_heading'):heading=float(plant.body_state()[1][2])
            heading=event.get('heading',heading);speed=event.get('speed',speed)
            event.update(time=t,heading_change=float(np.arctan2(np.sin(heading-old),np.cos(heading-old))))
            resolved.append(event);event_index+=1
        for change in case['changes']:
            if 'motor_tau' in change:
                plant.c.motor_tau=change['motor_tau'] if t>=change['time'] else case['settings']['motor_tau']
            if 'leg' in change:
                plant.model.geom_friction[plant.geoms[change['leg']],0]=change['foot_friction'] if change['time']<=t<change['end'] else c.friction
        if i%2==0:
            obs=plant.observe(heading,speed,t);filtered_before=plant.filtered_activity.copy()
            _,before_angles,before_v,before_w=plant.body_state()
            body_before=np.r_[plant.data.qpos[:3],before_angles,before_v,before_w]
            if isinstance(actor,ReferencePolicy):actor(obs);raw=actor.activity[0].copy()
            else:raw=actor(obs).copy()
            if collect and isinstance(actor,ReferencePolicy):label=raw.copy()
            elif collect:
                teacher(obs);label=teacher.activity[0].copy()
            else:label=raw.copy()
            ramp=min(t/.8,1.);activity=(1-ramp)*neutral+ramp*raw
            _,_,next_cos,_=plant.gait(t+.01)
            record=dict(time=t,sample_time=t+.02,body_before=body_before,
                global_obs=obs[0][0].copy(),local_obs=obs[1][0].copy(),
                teacher=label,teacher_history=teacher_previous.copy(),behavior_history=previous_raw.copy(),
                raw_activity=raw,applied_activity=activity.copy(),filtered_before=filtered_before,
                cosine_pair=np.stack([obs[1][0,:,4],next_cos]),ramp=ramp,positive_work=0.)
            previous_raw=raw.copy();teacher_previous=label.copy()
        tau,feet,stance=plant.low_level(activity,t)
        for _ in range(5):
            plant.step(tau);physical_steps+=1
            record['positive_work']+=float(np.maximum(plant.torque[plant.act]*plant.data.qvel[plant.vadr],0.).sum())*c.dt
        if i%2==1:
            rotation,angles,velocity,omega=plant.body_state()
            fall=bool(plant.data.qpos[2]<.17 or abs(angles[:2]).max()>.9)
            force=np.zeros(4);wrench=np.empty(6)
            if collect:
                for k,con in enumerate(plant.data.contact):
                    if con.efc_address<0:continue
                    mujoco.mj_contactForce(plant.model,plant.data,k,wrench)
                    for leg,geom in enumerate(plant.geoms):
                        if geom in (con.geom1,con.geom2):force[leg]+=max(0.,wrench[0])
            record.update(body=np.r_[plant.data.qpos[:3],angles,velocity,omega],
                error=float(np.arctan2(np.sin(heading-angles[2]),np.cos(heading-angles[2]))),
                speed_error=float(velocity[0]-speed),target_heading=heading,target_speed=speed,
                valid=1.,fall=fall,filtered_after=plant.filtered_activity.copy(),
                joints=plant.data.qpos[plant.qadr].copy(),joint_velocity=plant.data.qvel[plant.vadr].copy(),
                torque=plant.torque[plant.act].copy(),qref=plant.last_qref.copy(),
                contact=plant.contact(),normal_force=force,foot_actual=plant.feet())
            records.append(record)
            if renderer and i%4==3:
                camera.lookat[:]=plant.data.qpos[:3];renderer.update_scene(plant.data,camera=camera);frames.append(renderer.render())
            if fall:break
    actual_seconds=(i+1)*.01
    trace={k:np.asarray([row[k] for row in records]) for k in records[0]}
    if len(records)<320:
        n=320-len(records)
        for key,value in list(trace.items()):
            pad=np.repeat(value[-1:],n,axis=0)
            if key in ('valid','positive_work'):pad[:]=0
            trace[key]=np.concatenate([value,pad])
        trace['time']=np.arange(320)*.02
    trace['resolved_events']=resolved
    metric=task_metrics(trace,case,actual_seconds,time.perf_counter()-start,physical_steps)
    metric['teacher_queries']=int(trace['valid'].sum()) if collect or isinstance(actor,ReferencePolicy) else 0
    if video:
        import imageio.v2 as imageio
        imageio.mimwrite(video,frames,fps=25);renderer.close()
    return metric,trace
