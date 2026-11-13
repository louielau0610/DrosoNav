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

    def crossing_axes(self, tracks):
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
                if item['axis'] is not None and tracks.tracks[name]['step']-item['last_motion']<=150]

    def stopping_place(self, poses, axes):
        """A stationary robot must be outside an observed transverse sweep."""
        clear=np.ones(len(poses),dtype=bool)
        direction=np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
        for track,axis in axes:
            normal=np.array([-axis[1],axis[0]])
            lateral=np.c_[-direction[:,1],direction[:,0]]
            width=FOOTPRINT[0]*abs(direction@normal)+FOOTPRINT[1]*abs(lateral@normal)+track['radius']+self.p.margin_m
            clear &= abs((poses[:,:2]-track['x'][:2])@normal)>width
        return clear

    def forecasts(self, tracks, step, times):
        """Use the measured history to regularize long-horizon acceleration."""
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
        ahead = np.minimum(prefix[:,-1],progress+self.p.pursuit_m)
        index = np.minimum((ahead[:,None] >= prefix[:,1:]).sum(axis=1),length.shape[1]-1)
        fraction = (ahead-prefix[rows,index])/np.maximum(length[rows,index],1e-9)
        return start[rows,index]+fraction[:,None]*delta[rows,index], progress, prefix[:,-1]

    def desired(self, poses, routes, speeds, waiting):
        target, progress, total = self.pursuit(poses,routes)
        reached=total-progress<.12
        target[reached]=poses[reached,:2]+np.array([1.,0.])
        delta = target-poses[:,:2]
        angle = np.arctan2(delta[:,1],delta[:,0])
        angle=wrap(angle+np.where(speeds<0,np.pi,0.))
        angle[reached]=0.
        error = wrap(angle-poses[:,2])
        velocity = np.sign(speeds)*np.minimum(abs(speeds),total-progress)*np.maximum(0.,np.cos(error))**self.p.turn_speed_power
        holding=waiting|reached|(speeds==0)
        anchor=np.where(reached[:,None],routes[:,-1],routes[:,0])
        forward=np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
        velocity[holding]=np.clip(1.2*np.sum((anchor-poses[:,:2])*forward,axis=1),-.12,.12)[holding]
        turn = self.steering.predict(poses[:,2],angle)
        return velocity,turn,poses[:,:2]+np.c_[np.cos(angle),np.sin(angle)]

    def candidates(self, pose, tracks, step):
        goal = self.course.goal[:2]-np.array([.20,0.])
        observed = tracks.forecasts(step,[0.])
        ahead = [o for o in observed if pose[0]-.4 < o['centers'][0,0] < goal[0]-.8]
        blocker = min(ahead,key=lambda o:o['centers'][0,0]) if ahead else None
        routes, speeds, departure = [], [], []
        moving=any(item['axis'] is not None and tracks.tracks[name]['step']-item['last_motion']<=150
                   for name,item in self.motion_axes.items())
        for offset in (-1.8,-1.2,0.,1.2,1.8):
            if blocker is not None:
                x = blocker['centers'][0,0]
                entry = max(pose[0]+.4,x-1.2)
                last_x=max(o['centers'][0,0] for o in ahead)
                exit_x = min(goal[0]-.2,max(entry+.4,last_x+1.0))
                join = min(goal[0],exit_x+1.4)
                points = [pose[:2],[entry,offset],[exit_x,offset],[join,0.],goal]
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
        for lateral in (-.35,0.,.35):
            end=pose[:2]+[-.8,lateral]
            routes.append(pose[:2]+np.linspace(0.,1.,5)[:,None]*(end-pose[:2]))
            speeds.append(-.25);departure.append(step)
        # Retain the original world path and absolute departure, not a renewed wait.
        stop=self.route[0] if self.plans and self.speed==0 else pose[:2]
        routes += [self.route.copy(),np.tile(stop,(5,1))]
        speeds += [self.speed,0.];departure += [self.depart_step,step]
        return np.asarray(routes),np.asarray(speeds),np.asarray(departure)

    def plan(self, pose, twist, variance, tracks, step):
        p = self.p
        axes=self.crossing_axes(tracks)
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
        for k,t in enumerate(times):
            if k < travel_steps:
                dv,dw,_=self.desired(poses,routes,speeds,step+t/DT < departure)
            else:
                dv,dw=np.zeros(n),np.zeros(n)
            blend=1-np.exp(-p.prediction_step_s/p.response_s)
            v+=blend*(dv-v);w+=blend*(dw-w)
            poses[:,2]=wrap(poses[:,2]+w*p.prediction_step_s)
            poses[:,:2]+=v[:,None]*p.prediction_step_s*np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
            clear=self.margins(poses,forecasts,k,variance,uncertainty=False)
            nominal=np.minimum(nominal,clear)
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
        cost+=.12*distance+p.lateral_cost*poses[:,1]**2+.02*turning
        cost+=p.proximity_cost*proximity
        cost+=p.uncertainty_cost*np.maximum(0.,p.margin_m-uncertain)**2
        cost+=.15*np.maximum(0.,(departure-step)*DT)
        feasible=(nominal >= p.margin_m)&np.isfinite(cost)&self.stopping_place(poses,axes)
        if feasible.any():
            selected=int(np.argmin(np.where(feasible,cost,np.inf)))
            if self.certified and feasible[retained] and cost[retained] <= cost[selected]+p.route_retention_m:
                selected=retained
            self.certified=True
        else:
            # Keep an explicit recovery choice when the full constraints fail.
            # This is logged as infeasible, including when escape beats stopping.
            selected=int(np.argmax(nominal));self.no_feasible+=1;self.certified=False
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
        self.switches+=int(self.plans>0 and self.mode!=old_mode);self.plans+=1
        self.path=np.asarray(paths)[:,selected]
        self.last=dict(mode=self.mode,feasible=int(feasible.sum()),predicted_clearance=float(uncertain[selected]),
            nominal_clearance=float(nominal[selected]),brake_clearance=float(braking[selected]),
            candidate_count=n,plans=self.plans,no_feasible=self.no_feasible,switches=self.switches,
            route_changes=self.route_changes,phase=self.phase,departure_step=self.depart_step)
        return dict(endpoint=poses,nominal=nominal,cost=cost,stopping_place=self.stopping_place(poses,axes),
                    routes=routes,speeds=speeds,departure=departure,axes=axes)

    def command(self, pose, twist, variance, tracks, step):
        self.terminal |= np.linalg.norm(pose[:2]-self.course.goal[:2]) < .35
        if self.terminal:
            self.mode=4
            command=self.tracker.command(pose,self.course.goal,np.zeros(2),twist)
            self.last.update(mode=4,planned_speed_mps=float(command[0]))
            return command
        if step%self.p.replan_steps==0 or not self.last:
            self.plan(pose,twist,variance,tracks,step)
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
