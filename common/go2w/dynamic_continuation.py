"""Continuous bypass/rejoin policies with an explicit stopping continuation."""
from dataclasses import asdict, dataclass
import numpy as np
from common.go2w.navigation import DT, wrap
from common.go2w.dynamic_navigation import LocalNavigator, PlannerParameters
from common.go2w.coordination_task import FOOTPRINT


@dataclass
class ContinuationParameters(PlannerParameters):
    horizon_s: float = 4.8
    stopping_s: float = 1.2
    pursuit_m: float = .8
    route_retention_m: float = .25
    turn_speed_power: float = 2.
    comfort_clearance_m: float = .6
    proximity_cost: float = 2.
    trusted_s: float = 1.2
    waiting_cost: float = 1.
    # The corrected experimental contract is opt-in until its physical
    # regression is resolved. Keep existing accepted experiment defaults.
    reserve_clock: str = 'legacy'
    recovery_curves: bool = False
    prediction_model: str = 'history'
    recovery_origin: bool = False
    absolute_reserve: bool = False


class ContinuationNavigator(LocalNavigator):
    """Store a route, its departure time and progress, independently of steering.

    A retained route competes with new bypass/rejoin routes on every replan.
    Retention applies only to feasible routes; it never locks an unsafe turn.
    All routes include a predicted brake/hold suffix before acceptance.
    """
    def __init__(self, course, steering='ordinary', parameters=None):
        super().__init__(course, steering, parameters or ContinuationParameters())
        self.route = np.c_[np.linspace(0.,course.goal[0],5),np.zeros(5)]
        self.depart_step = 0
        self.route_changes = 0
        self.max_candidates = 0
        self.phase = 0
        self.certified = False
        self.motion_axes = {}
        self.recovery = False
        self.reserve_path = np.zeros((1, 3))
        self.reserve_commands = None
        self.reserve_step = 0
        self.audit = False
        self.diagnostics = {}
        self.intent_selector = None

    def crossing_axes(self, tracks, step=0):
        """Remember an observed motion axis, including through a reversal."""
        for identity,track in tracks.tracks.items():
            item=self.motion_axes.setdefault(identity,dict(step=-1,history=[],axis=None,last_motion=-1))
            if item['step']==track['step']: continue
            item['step']=track['step']
            item['history'].append((track['step'],track['x'][:2].copy()))
            item['history']=[sample for sample in item['history'] if sample[0]>=track['step']-100]
            velocity=track['x'][2:4]
            displacement=track['x'][:2]-item['history'][0][1]
            length=np.linalg.norm(displacement)
            if track['step']-item['history'][0][0]>=75 and length>.6 and displacement@velocity>.7*length*np.linalg.norm(velocity):
                item['axis']=displacement/length
                item['last_motion']=track['step']
        return [(tracks.tracks[name],item['axis']) for name,item in self.motion_axes.items()
                if item['axis'] is not None and tracks.tracks[name]['step']-item['last_motion']<=150
                and (step-tracks.tracks[name]['step'])*DT<=tracks.maximum_age_s]

    def legacy_stopping_place(self, poses, axes, step=0):
        """Exclude the finite reachable sweep over the next trusted interval."""
        clear=np.ones(len(poses),dtype=bool)
        direction=np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
        for track,axis in axes:
            normal=np.array([-axis[1],axis[0]])
            lateral=np.c_[-direction[:,1],direction[:,0]]
            width=FOOTPRINT[0]*abs(direction@normal)+FOOTPRINT[1]*abs(lateral@normal)+track['radius']+self.p.margin_m
            age=max(0.,(step-track['step'])*DT)
            times=np.linspace(age,age+self.p.trusted_s,12)
            travel=times*(track['x'][2:4]@axis)+.5*times**2*(track['x'][4:]@axis)
            length=FOOTPRINT[0]*abs(direction@axis)+FOOTPRINT[1]*abs(lateral@axis)+track['radius']+self.p.margin_m
            delta=poses[:,:2]-track['x'][:2]
            along=delta@axis
            clear &= (abs(delta@normal)>width)|(along<travel.min()-length)|(along>travel.max()+length)
        return clear

    def stopping_place(self, poses, tracks, step, *, arrival_s, hold_s, variance=0.):
        """Finite occupancy certificate on [arrival, arrival + hold], from now.

        Uses exactly the path predictor and uncertainty interface. A successful
        check expires at the returned absolute time; it is not an indefinite
        safe haven. Receding-horizon use must recheck before that expiry.
        """
        self.crossing_axes(tracks,step)
        times=np.linspace(arrival_s,arrival_s+hold_s,
            int(np.ceil(hold_s/self.p.prediction_step_s))+1)
        forecasts=self.forecasts(tracks,step,times)
        minimum=np.full(len(poses),np.inf)
        first_conflict=np.full(len(poses),np.nan)
        for k,t in enumerate(times):
            clear=self.margins(poses,forecasts,k,variance)
            first_conflict[(clear<self.p.margin_m)&np.isnan(first_conflict)]=step*DT+t
            minimum=np.minimum(minimum,clear)
        return dict(safe=minimum>=self.p.margin_m,clearance=minimum,
            arrival_time_s=step*DT+arrival_s,valid_until_s=step*DT+arrival_s+hold_s,
            first_conflict_time_s=first_conflict)

    def forecasts(self, tracks, step, times):
        """Use the measured history to regularize long-horizon acceleration."""
        if self.p.prediction_model=='damped':return tracks.damped_forecasts(step,times)
        result=tracks.forecasts(step,times)
        for forecast in result:
            track=tracks.tracks[forecast['identity']]
            memory=self.motion_axes[forecast['identity']]
            samples=memory['history']
            if len(samples)<8: continue
            t=np.array([(sample[0]-step)*DT for sample in samples])
            positions=np.array([sample[1] for sample in samples])
            coefficients=np.linalg.lstsq(np.c_[np.ones(len(t)),t,.5*t*t],positions,rcond=None)[0]
            velocity,acceleration=coefficients[1],coefficients[2]
            axis=memory['axis']
            if axis is None and np.linalg.norm(positions[-1]-positions[0])<.3:
                velocity,acceleration=np.zeros(2),np.zeros(2)
                recent=positions[max(0,len(positions)-5)]
                if np.linalg.norm(positions[-1]-recent)>.10 and np.linalg.norm(track['x'][2:4])>.2:
                    velocity=track['x'][2:4].copy()
            elif axis is not None:
                velocity=axis*(velocity@axis);acceleration=axis*(acceleration@axis)
            elapsed=np.asarray(times)+(step-track['step'])*DT
            # Acceleration persists for one second, then decays; no event model.
            centers=track['x'][:2]+elapsed[:,None]*velocity+(elapsed-1+np.exp(-elapsed))[:,None]*acceleration
            blend=np.clip((np.asarray(times)-.6)/.6,0.,1.)[:,None]
            forecast['centers']=(1-blend)*forecast['centers']+blend*centers
        return result

    def pursuit(self, poses, routes):
        """Project onto a polyline and select a point ahead by arc length."""
        start, delta = routes[:, :-1], np.diff(routes, axis=1)
        length = np.linalg.norm(delta, axis=2)
        projection = np.clip(np.sum((poses[:, None, :2]-start)*delta,axis=2)/
                             np.maximum(length**2, 1e-9),0.,1.)
        nearest = start+projection[..., None]*delta
        segment = np.argmin(np.linalg.norm(nearest-poses[:,None,:2],axis=2),axis=1)
        rows = np.arange(len(poses)); prefix = np.c_[np.zeros(len(poses)),np.cumsum(length,axis=1)]
        progress = prefix[rows,segment]+projection[rows,segment]*length[rows,segment]
        lookahead=np.minimum(self.p.pursuit_m,np.maximum(.18,.5*np.linalg.norm(poses[:,:2]-self.course.goal[:2],axis=1)))
        ahead = np.minimum(prefix[:,-1],progress+lookahead)
        index = np.minimum((ahead[:,None] >= prefix[:,1:]).sum(axis=1),length.shape[1]-1)
        fraction = (ahead-prefix[rows,index])/np.maximum(length[rows,index],1e-9)
        return start[rows,index]+fraction[:,None]*delta[rows,index], progress, prefix[:,-1]

    def desired(self, poses, routes, speeds, waiting):
        target, progress, total = self.pursuit(poses,routes)
        endpoint_distance=np.linalg.norm(routes[:,-1]-poses[:,:2],axis=1)
        reached=endpoint_distance<.05
        target[reached]=poses[reached,:2]+np.array([1.,0.])
        delta = target-poses[:,:2]
        angle = np.arctan2(delta[:,1],delta[:,0])
        angle=wrap(angle+np.where(speeds<0,np.pi,0.))
        goal_delta=self.course.goal[:2]-poses[:,:2]
        goal_distance=np.linalg.norm(goal_delta,axis=1)
        angle[reached]=0.
        error = wrap(angle-poses[:,2])
        remaining=np.maximum(total-progress,endpoint_distance)
        limit=np.minimum(abs(speeds),np.maximum(.08,.6*goal_distance))
        velocity = np.sign(speeds)*np.minimum(limit,remaining)*np.maximum(0.,np.cos(error))**self.p.turn_speed_power
        holding=waiting|reached|(speeds==0)
        anchor=np.where(reached[:,None],routes[:,-1],routes[:,0])
        forward=np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
        velocity[holding]=np.clip(1.2*np.sum((anchor-poses[:,:2])*forward,axis=1),-.12,.12)[holding]
        turn = self.steering.predict(poses[:,2],angle)
        return velocity,turn,poses[:,:2]+np.c_[np.cos(angle),np.sin(angle)]

    def candidates(self, pose, tracks, step):
        goal = self.course.goal[:2]
        observed = tracks.forecasts(step,[0.])
        rear=pose[0]-FOOTPRINT[0]*abs(np.cos(pose[2]))-FOOTPRINT[1]*abs(np.sin(pose[2]))
        ahead = [o for o in observed if rear-self.p.margin_m-o['physical_radius'] < o['centers'][0,0] < goal[0]-.8
                 and abs(o['centers'][0,1]) < 1.2+o['physical_radius']]
        blocker = min(ahead,key=lambda o:o['centers'][0,0]) if ahead else None
        routes, speeds, departure = [], [], []
        moving=any(item['axis'] is not None and tracks.tracks[name]['step']-item['last_motion']<=150
                   for name,item in self.motion_axes.items())
        for offset in (-1.8,-1.2,0.,1.2,1.8):
            if blocker is not None:
                x = blocker['centers'][0,0]
                entry = max(pose[0]+.4,x-1.2)
                last_x=max(o['centers'][0,0] for o in ahead)
                exit_x = min(goal[0]-.9,max(entry+.4,last_x+FOOTPRINT[0]+max(o['physical_radius'] for o in ahead)+self.p.margin_m))
                join = min(goal[0]-.7,exit_x+1.4)
                points = [pose[:2],[entry,offset],[exit_x,offset],[join,0.],goal]
            else:
                if pose[0]<goal[0]-.9:
                    points=[pose[:2],[max(pose[0]+.3,goal[0]-1.2),pose[1]*.5],
                            [goal[0]-.7,0.],[goal[0]-.35,0.],goal]
                else:
                    points = [pose[:2],pose[:2]+.25*(goal-pose[:2]),
                              pose[:2]+.5*(goal-pose[:2]),pose[:2]+.75*(goal-pose[:2]),goal]
            for speed in (.3,self.p.cruise_mps):
                for delay in ((0.,.8,1.6) if moving else (0.,)):
                    routes.append(points);speeds.append(speed);departure.append(step+round(delay/DT))
            if blocker is None: break
        if blocker is not None and pose[0]<blocker['centers'][0,0]-1.05:
            # Reach a waiting position before the transverse sweep, then align.
            for y in (-1.8,-1.2,0.,1.2,1.8):
                end=np.array([blocker['centers'][0,0]-1.4,y])
                points=pose[:2]+np.linspace(0.,1.,5)[:,None]*(end-pose[:2])
                routes.append(points);speeds.append(self.p.cruise_mps);departure.append(step)
        # A forward merge competes every time. The swept-footprint check decides
        # whether the tail has really cleared, rather than a sticky detour mode.
        join_x=min(goal[0]-.7,max(pose[0]+.8,pose[0]+1.5*abs(pose[1])))
        if join_x>pose[0]+.2:
            join=np.array([join_x,0.])
            routes.append([pose[:2],.5*(pose[:2]+join),join,.5*(join+goal),goal])
            speeds.append(self.p.cruise_mps);departure.append(step)
        for lateral in (-.35,0.,.35):
            end=pose[:2]+[-.8,lateral]
            routes.append(pose[:2]+np.linspace(0.,1.,5)[:,None]*(end-pose[:2]))
            speeds.append(-.25);departure.append(step)
        # Retain the original world path and absolute departure, not a renewed wait.
        stop=self.route[0] if self.plans and self.speed==0 else pose[:2]
        routes += [self.route.copy(),np.tile(stop,(5,1))]
        speeds += [self.speed,0.];departure += [self.depart_step,step]
        return np.asarray(routes),np.asarray(speeds),np.asarray(departure)

    def continuations(self, first_pose, first_v, first_w, first_clear, forecasts, variance, axes, step, tracks=None):
        """After one control commitment, check brake and two short rolling exits.

        Each exit ends in braking, and must finish below the physical stop speed.
        Only past detections and the response model are used in this certificate.
        """
        p=self.p;n=len(first_v)
        poses=np.repeat(first_pose,3,axis=0);v=np.repeat(first_v,3);w=np.repeat(first_w,3)
        minimum=np.repeat(first_clear,3)
        paths=[poses.copy()]
        dt=p.prediction_step_s;blend=1-np.exp(-dt/p.response_s)
        escape=np.tile([0.,-.25,.30],n)
        for k in range(1,round(p.trusted_s/dt)):
            dv=escape if (k+1)*dt<=p.trusted_s/2 else np.zeros(3*n)
            v+=blend*(dv-v);w+=blend*(-w)
            poses[:,2]=wrap(poses[:,2]+w*dt)
            poses[:,:2]+=v[:,None]*dt*np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
            minimum=np.minimum(minimum,self.margins(poses,forecasts,k,variance))
            paths.append(poses.copy())
        stopping=self.legacy_stopping_place(poses,axes,step)
        if p.reserve_clock != 'legacy':
            proof=self.stopping_place(poses,tracks,step,arrival_s=p.trusted_s,hold_s=p.stopping_s,variance=variance)
            stopping=proof['safe']
            minimum=np.minimum(minimum,proof['clearance'])
            if self.audit:self.diagnostics['hold_certificate']=proof
        safe=(minimum>=p.margin_m)&(abs(v)<.04)&(abs(w)<.08)&stopping
        if self.audit:
            self.diagnostics['backup'] = dict(paths=np.asarray(paths), safe=safe.copy(),
                stopped=(abs(v)<.04)&(abs(w)<.08),
                stopping_place=stopping)
        scores=np.where(safe,minimum,-np.inf).reshape(n,3)
        choice=np.argmax(scores,axis=1)
        best=np.arange(n)*3+choice
        return safe.reshape(n,3).any(axis=1),minimum[best],np.asarray(paths)[:,best],choice

    def remaining_reserve(self, pose, twist, forecasts, variance, axes, step, tracks=None):
        dt=self.p.prediction_step_s
        if self.p.reserve_clock != 'legacy' or self.p.absolute_reserve:
            elapsed=(step-self.reserve_step)*DT
            ends=np.arange(1,len(self.reserve_commands)+1)*dt
            active=ends>elapsed+1e-9
            if not active.any():
                self.reserve_rejection='expired'
                return False,-np.inf,pose[None].copy(),np.zeros((1,2))
            commands=self.reserve_commands[active]
            times=ends[active]-elapsed
            durations=np.diff(np.r_[0.,times])
            forecasts=self.forecasts(tracks,step,times)
            predicted=pose.copy();velocity=twist.copy();path=[predicted.copy()];clear=np.inf
            for k,(desired,duration) in enumerate(zip(commands,durations)):
                velocity+=(1-np.exp(-duration/self.p.response_s))*(desired-velocity)
                predicted[2]=wrap(predicted[2]+duration*velocity[1])
                predicted[:2]+=duration*velocity[0]*np.array([np.cos(predicted[2]),np.sin(predicted[2])])
                clear=min(clear,self.margins(predicted[None],forecasts,k,variance)[0])
                path.append(predicted.copy())
            if self.p.reserve_clock=='legacy':
                hold=dict(safe=self.legacy_stopping_place(predicted[None],axes,step),clearance=np.array([np.inf]))
            else:
                hold=self.stopping_place(predicted[None],tracks,step,arrival_s=times[-1],
                    hold_s=self.p.stopping_s,variance=variance)
            stopped=abs(velocity[0])<.04 and abs(velocity[1])<.08
            safe=bool(clear>=self.p.margin_m and stopped and hold['safe'][0])
            self.reserve_rejection=('none' if safe else 'path' if clear<self.p.margin_m
                                    else 'not_stopped' if not stopped else
                                    'legacy_parking_window' if self.p.reserve_clock=='legacy' else 'arrival_hold')
            return safe,float(min(clear,hold['clearance'][0])),np.asarray(path),commands
        age=int(np.ceil((step-self.reserve_step)*DT/dt))
        indices=np.minimum(age+np.arange(len(self.reserve_commands)),len(self.reserve_commands)-1)
        commands=self.reserve_commands[indices]
        predicted=pose.copy();velocity=twist.copy();path=[predicted.copy()];clear=np.inf
        for k,desired in enumerate(commands):
            velocity+=(1-np.exp(-dt/self.p.response_s))*(desired-velocity)
            predicted[2]=wrap(predicted[2]+dt*velocity[1])
            predicted[:2]+=dt*velocity[0]*np.array([np.cos(predicted[2]),np.sin(predicted[2])])
            clear=min(clear,self.margins(predicted[None],forecasts,k,variance)[0])
            path.append(predicted.copy())
        safe=(clear>=self.p.margin_m and abs(velocity[0])<.04 and abs(velocity[1])<.08
              and self.legacy_stopping_place(predicted[None],axes,step)[0])
        return safe,float(clear),np.asarray(path),commands

    def emergency(self, pose, twist, forecasts, variance, tracks=None, step=0, curve_actions=None):
        """When confidence rejects every route, do not chase a distant escape.

        Compare immediate braking and straight rolling retreats with a stop
        suffix. This is explicitly uncertified when inflated bounds fail.
        """
        p=self.p;dt=p.prediction_step_s
        actions=np.array([[0.,0.],[-.25,0.],[.30,0.]])
        if p.reserve_clock!='legacy' and p.recovery_curves and curve_actions is not None:
            # Reuse dynamically predicted turns already in the public route
            # set. The old fallback silently discarded these curved retreats.
            actions=np.unique(np.round(curve_actions,8),axis=0)
            actions=np.vstack([[[0.,0.],[-.25,0.],[.30,0.]],actions[abs(actions[:,1])>.02]])
        count=len(actions)
        poses=np.tile(pose,(count,1));velocity=np.tile(twist,(count,1));paths=[poses.copy()]
        nominal=np.full(count,np.inf);bounded=np.full(count,np.inf)
        if p.recovery_origin:
            # Every competing rollout starts NOW. Omitting this common point
            # rewards retreat merely for gaining clearance in the first .12 s,
            # even when stopping and retreat have identical subsequent minima.
            initial=self.forecasts(tracks,step,np.array([0.]))
            nominal=self.margins(poses,initial,0,variance,uncertainty=False)
            bounded=self.margins(poses,initial,0,variance)
        for k in range(round(p.trusted_s/dt)):
            desired=actions if (k+1)*dt<=p.trusted_s/2 else np.zeros((count,2))
            velocity+=(1-np.exp(-dt/p.response_s))*(desired-velocity)
            poses[:,2]=wrap(poses[:,2]+dt*velocity[:,1])
            poses[:,:2]+=dt*velocity[:,0,None]*np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
            nominal=np.minimum(nominal,self.margins(poses,forecasts,k,variance,uncertainty=False))
            bounded=np.minimum(bounded,self.margins(poses,forecasts,k,variance))
            paths.append(poses.copy())
        safe=bounded>=p.margin_m
        if p.reserve_clock != 'legacy':
            proof=self.stopping_place(poses,tracks,step,arrival_s=p.trusted_s,hold_s=p.stopping_s,variance=variance)
            safe &= (abs(velocity[:,0])<.04)&(abs(velocity[:,1])<.08)&proof['safe']
        if self.audit:self.diagnostics['emergency']=dict(actions=actions.copy(),paths=np.asarray(paths),
            nominal=nominal.copy(),bounded=bounded.copy(),safe=safe.copy())
        selected=int(np.argmax(np.where(safe,nominal,-np.inf))) if safe.any() else int(np.argmax(nominal))
        override=getattr(self,'branch_override',None)
        if override is not None and step==override['step'] and 'recovery_action' in override:
            selected=int(override['recovery_action'])
        return actions[selected],np.asarray(paths)[:,selected],float(bounded[selected]),bool(safe[selected])

    def plan(self, pose, twist, variance, tracks, step):
        p = self.p
        if self.audit:self.diagnostics={}
        axes=self.crossing_axes(tracks,step)
        routes,speeds,departure = self.candidates(pose,tracks,step)
        n = len(speeds);retained=n-2
        self.max_candidates=max(self.max_candidates,n)
        poses = np.tile(pose,(n,1));v=np.full(n,twist[0]);w=np.full(n,twist[1])
        travel_steps=round(p.horizon_s/p.prediction_step_s)
        steps=travel_steps+round(p.stopping_s/p.prediction_step_s)
        times=np.arange(1,steps+1)*p.prediction_step_s
        forecasts=self.forecasts(tracks,step,times)
        nominal=np.full(n,np.inf);uncertain=np.full(n,np.inf);braking=np.full(n,np.inf)
        paths=[poses.copy()];distance=np.zeros(n);turning=np.zeros(n);proximity=np.zeros(n)
        near=np.full(n,np.inf);near_nominal=np.full(n,np.inf);future_risk=np.zeros(n);waiting=np.zeros(n)
        progress_time=np.zeros(n); planned_commands=[]
        for k,t in enumerate(times):
            if k < travel_steps:
                dv,dw,_=self.desired(poses,routes,speeds,step+(t-p.prediction_step_s)/DT < departure)
            else:
                dv,dw=np.zeros(n),np.zeros(n)
            if self.audit:planned_commands.append(np.c_[dv,dw])
            blend=1-np.exp(-p.prediction_step_s/p.response_s)
            v+=blend*(dv-v);w+=blend*(dw-w)
            poses[:,2]=wrap(poses[:,2]+w*p.prediction_step_s)
            poses[:,:2]+=v[:,None]*p.prediction_step_s*np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
            clear=self.margins(poses,forecasts,k,variance,uncertainty=False)
            nominal=np.minimum(nominal,clear)
            if t<=p.trusted_s+1e-9:
                bounded=self.margins(poses,forecasts,k,variance)
                near=np.minimum(near,bounded)
                near_nominal=np.minimum(near_nominal,clear)
                if k==0:
                    backup_safe,backup_clear,backup_paths,backup_kind=self.continuations(
                        poses,v,w,bounded,forecasts,variance,axes,step,tracks)
                    first_command=np.c_[dv,dw]
            else:
                future_risk+=np.maximum(0.,p.margin_m-clear)**2*p.prediction_step_s*np.exp(-(t-p.trusted_s)/p.trusted_s)
            if k<travel_steps:
                far=np.linalg.norm(poses[:,:2]-self.course.goal[:2],axis=1)>.35
                waiting+=((abs(v)<.04)&far)*p.prediction_step_s
                progress_time+=np.linalg.norm(poses[:,:2]-self.course.goal[:2],axis=1)*p.prediction_step_s/max(.6,np.linalg.norm(pose[:2]-self.course.goal[:2]))
            forward=np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
            lateral=np.c_[-forward[:,1],forward[:,0]]
            for forecast in forecasts:
                offset=forecast['centers'][k]-poses[:,:2]
                local=np.c_[np.sum(offset*forward,axis=1),np.sum(offset*lateral,axis=1)]
                object_clearance=np.linalg.norm(np.maximum(abs(local)-FOOTPRINT,0.),axis=1)-forecast['physical_radius']
                proximity+=np.maximum(0.,p.comfort_clearance_m-object_clearance)**2*p.prediction_step_s
            if k >= travel_steps: braking=np.minimum(braking,clear)
            if k < round(1.2/p.prediction_step_s):
                uncertain=np.minimum(uncertain,self.margins(poses,forecasts,k,variance))
            distance+=abs(v)*p.prediction_step_s;turning+=w**2*p.prediction_step_s
            paths.append(poses.copy())
        field,origin,resolution=self.route_field(tracks,step)
        grid=np.rint((poses[:,:2]-origin)/resolution).astype(int)
        cost=np.full(n,np.inf)
        for di in (-1,0,1):
            for dj in (-1,0,1):
                cell=grid+[di,dj]
                cell[:,0]=np.clip(cell[:,0],0,field.shape[1]-1);cell[:,1]=np.clip(cell[:,1],0,field.shape[0]-1)
                cost=np.minimum(cost,field[cell[:,1],cell[:,0]]+np.linalg.norm(poses[:,:2]-origin-resolution*cell,axis=1))
        cost/=p.cruise_mps
        cost+=.12*distance+p.lateral_cost*poses[:,1]**2+.02*turning+progress_time
        cost+=p.proximity_cost*proximity
        cost+=p.uncertainty_cost*np.maximum(0.,p.margin_m-uncertain)**2
        cost+=.15*np.maximum(0.,(departure-step)*DT)
        cost+=p.waiting_cost*waiting+p.proximity_cost*future_risk
        feasible=(near >= p.margin_m)&np.isfinite(cost)&backup_safe
        if self.audit:
            self.diagnostics.update(paths=np.asarray(paths), forecasts=forecasts, times=times,
                routes=routes.copy(), speeds=speeds.copy(), departure=departure.copy(),
                near=near.copy(), cost=cost.copy(), feasible=feasible.copy(),
                backup_safe=backup_safe.copy(), backup_kind=backup_kind.copy(),
                near_nominal=near_nominal.copy(), backup_clear=backup_clear.copy(),
                planned_commands=np.asarray(planned_commands))
        was_recovery=self.recovery
        self.recovery=False
        if feasible.any():
            selected=int(np.argmin(np.where(feasible,cost,np.inf)))
            if self.certified and speeds[retained]>0 and departure[retained]<=step and feasible[retained] and cost[retained] <= cost[selected]+p.route_retention_m:
                selected=retained
            self.certified=True
        else:
            # Prefer a checked short continuation over a long predicted route.
            # If even these are unavailable, report an uncertified emergency.
            selected=int(np.argmax(np.where(backup_safe,backup_clear,-np.inf))) if backup_safe.any() else int(np.argmax(near))
            self.no_feasible+=1;self.certified=False;self.recovery=True
        if self.intent_selector is not None:
            rejection_details=[]
            for forecast in forecasts:
                for uncertain_check,condition in ((False,'nominal'),(True,'uncertainty')):
                    first_failure=np.zeros(n,dtype=bool)
                    for k,t in enumerate(times):
                        if t>p.trusted_s+1e-9:break
                        clear=self.margins(paths[k+1],[forecast],k,variance,
                                           uncertainty=uncertain_check,include_map=False)
                        rejected=(clear<p.margin_m)&(~first_failure)&(~feasible)
                        for candidate in np.flatnonzero(rejected):
                            rejection_details.append(dict(candidate=int(candidate),condition=condition,
                                obstacle=str(forecast['identity']),prediction_time_s=float(t)))
                        first_failure|=rejected
            selected = self.intent_selector.choose(
                pose=pose, twist=twist, variance=variance, tracks=tracks, step=step,
                routes=routes, speeds=speeds, departure=departure, cost=cost,
                feasible=feasible, near=near, near_nominal=near_nominal,
                backup_safe=backup_safe, default=selected, margin=p.margin_m,
                rejection_details=rejection_details, preference_budget=p.route_retention_m,
                trusted_s=p.trusted_s,
                action_context=dict(backup_clear=backup_clear,paths=np.asarray(paths),times=times,forecasts=forecasts),
                retain_default=bool(selected == retained and speeds[retained] > 0
                                    and departure[retained] <= step and feasible[retained]))
        override = getattr(self, 'branch_override', None)
        if override is not None and step == override['step'] and 'candidate' in override:
            requested = int(override['candidate'])
            if not feasible[requested]:
                raise ValueError('Branch action must belong to the shared feasible set')
            if self.audit:self.diagnostics['unmodified_selected']=selected
            selected=requested
        self.recovery_command=first_command[selected].copy()
        if self.audit:self.diagnostics['selected']=selected
        self.reserve_path=np.vstack([pose,backup_paths[:,selected]])
        reused=False
        if self.recovery and self.reserve_commands is not None:
            safe,reserve_clear,reserve_path,commands=self.remaining_reserve(pose,twist,forecasts,variance,axes,step,tracks)
            if safe:
                reused=True
                self.recovery_command=commands[0].copy()
                self.reserve_path=reserve_path
                backup_safe[selected]=True;backup_clear[selected]=reserve_clear
        if not reused:
            count=round(p.trusted_s/p.prediction_step_s)
            self.reserve_commands=np.zeros((count,2))
            self.reserve_commands[0]=first_command[selected]
            self.reserve_commands[1:count//2,0]=(0.,-.25,.30)[backup_kind[selected]]
            self.reserve_step=step
        if self.recovery and not reused and not backup_safe[selected]:
            action,emergency_path,emergency_clear,emergency_safe=self.emergency(
                pose,twist,forecasts,variance,tracks,step,first_command[speeds<0])
            self.recovery_command=action;self.reserve_path=emergency_path
            self.reserve_commands[:count//2]=action
            backup_clear[selected]=emergency_clear;backup_safe[selected]=emergency_safe
        if selected != retained and speeds[selected] != 0:
            self.route_changes+=1
        self.route=routes[selected].copy();self.speed=float(speeds[selected]);self.depart_step=int(departure[selected])
        old_mode=self.mode
        velocity,turn,target=self.desired(pose[None],self.route[None],np.array([self.speed]),np.array([step < self.depart_step]))
        self.target=target[0]
        _,progress,_=self.pursuit(pose[None],self.route[None])
        exit_distance=np.linalg.norm(np.diff(self.route[:3],axis=0),axis=1).sum()
        holding=self.speed==0 or step<self.depart_step or np.linalg.norm(pose[:2]-self.route[-1])<.12
        self.phase=0 if holding else 2 if progress[0]>=exit_distance else 1
        self.mode=0 if holding else 5 if self.speed<0 else 1 if abs(self.target[1])<.2 else 2 if self.target[1]>0 else 3
        if self.recovery:
            self.mode=0 if abs(self.recovery_command[0])<.01 else 5 if self.recovery_command[0]<0 else 1
        self.switches+=int(self.plans>0 and self.mode!=old_mode);self.plans+=1
        self.path=self.reserve_path.copy() if self.recovery else np.asarray(paths)[:,selected]
        self.last=dict(mode=self.mode,feasible=int(feasible.sum()),predicted_clearance=float(uncertain[selected]),
            nominal_clearance=float(nominal[selected]),brake_clearance=float(backup_clear[selected]),
            candidate_count=n,plans=self.plans,no_feasible=self.no_feasible,switches=self.switches,
            route_changes=self.route_changes,phase=self.phase,departure_step=self.depart_step,
            recovery=self.recovery,backup_kind=int(backup_kind[selected]),backup_available=bool(backup_safe[selected]),
            near_clearance=float(near[selected]),future_risk=float(future_risk[selected]),reserve_reused=reused)
        self.last.update(reserve_origin_s=self.reserve_step*DT,
            reserve_end_s=self.reserve_step*DT+len(self.reserve_commands)*p.prediction_step_s,
            hold_valid_until_s=self.reserve_step*DT+p.trusted_s+p.stopping_s
                if backup_safe[selected] and p.reserve_clock!='legacy' else None,
            recovery_trigger='all_routes_unavailable' if self.recovery and not was_recovery else None,
            recovery_end='feasible_route' if was_recovery and not self.recovery else None,
            recovery_target=self.reserve_path[-1].tolist(),
            reserve_replacement=getattr(self,'reserve_rejection','new') if self.recovery and not reused else None,
            recovery_certification=('arrival_hold_checked' if p.reserve_clock!='legacy' else 'prefix_only')
                if backup_safe[selected] else 'uncertified')
        return dict(endpoint=poses,nominal=nominal,cost=cost,
                    routes=routes,speeds=speeds,departure=departure,axes=axes)

    def command(self, pose, twist, variance, tracks, step):
        if self.terminal or self.terminal_ready(pose,twist):
            command=self.terminal_command(pose,twist,variance,tracks,step)
            if command is not None:return command
        if step%self.p.replan_steps==0 or not self.last:
            self.plan(pose,twist,variance,tracks,step)
        if self.recovery:
            if self.p.reserve_clock != 'legacy' or self.p.absolute_reserve:
                index=int(np.floor(((step-self.reserve_step)*DT+1e-9)/self.p.prediction_step_s))
                self.recovery_command=(self.reserve_commands[index].copy() if index<len(self.reserve_commands) else np.zeros(2))
            self.steering.last=dict(goal_heading=float(pose[2]),goal_error=0.,expression=False,
                populations=np.zeros((3,self.steering.p.units)))
            self.last['planned_speed_mps']=float(self.recovery_command[0])
            return self.recovery_command.copy()
        velocity,_,target=self.desired(pose[None],self.route[None],np.array([self.speed]),np.array([step < self.depart_step]))
        self.target=target[0]
        turn=self.steering.command(pose,self.target,True)
        self.last.update(planned_speed_mps=float(velocity[0]))
        return np.array([velocity[0],turn])

    def budget(self):
        return dict(parameters=asdict(self.p),candidates=self.last.get('candidate_count',0),
            peak_candidates=self.max_candidates,
            prediction_steps=round((self.p.horizon_s+self.p.stopping_s)/self.p.prediction_step_s),
            route_scalars=10,departure_scalars=1,motion_axis_history_samples=sum(len(x['history']) for x in self.motion_axes.values()),
            steering=self.steering.budget(),plans=self.plans)
