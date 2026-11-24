"""Independent APF, DWA and bounded MPPI development baselines.

All inputs are causal estimates. These controllers never run inside the neural
policy. Implementations adapt the cited method families to the Go2 command
interface; they are not the authors' software or a complete navigation stack.
"""
from dataclasses import asdict, dataclass
import heapq
import json
from pathlib import Path
import time
import numpy as np

from common.go2.geometry import FOOTPRINT, footprint_boundary_clearance
from common.go2.localization import wrap


def load_response(path):
    """Fitted legged Go2 velocity response used by the rollout model."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


REFERENCES = {
    'apf': 'https://cs.stanford.edu/groups/manips/publications/pdfs/Khatib_1986_IJRR.pdf',
    'dwa': 'https://publications.ri.cmu.edu/the-dynamic-window-approach-to-collision-avoidance',
    'mppi': 'https://arxiv.org/abs/1707.02342',
    'astar': 'https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf',
}


@dataclass
class BaselineParameters:
    step_s: float = .1
    forward_limit_mps: float = .9
    reverse_limit_mps: float = .25
    turn_limit_rps: float = 1.1
    object_slots: int = 8
    margin_m: float = .04
    cruise_mps: float = .75
    linear_acceleration: float = 1.5
    angular_acceleration: float = 3.
    apf_range_m: float = 1.2
    apf_repulsion: float = .16
    dwa_horizon_steps: int = 24
    dwa_speed_samples: int = 11
    dwa_turn_samples: int = 31
    mppi_horizon_steps: int = 40
    mppi_samples: int = 384
    mppi_iterations: int = 2
    mppi_temperature: float = .8
    mppi_forward_std: float = .35
    mppi_turn_std: float = .75
    mppi_knot_steps: int = 4
    mppi_predict_motion: bool = True
    mppi_goal_weight: float = 1.
    mppi_obstacle_weight: float = 1.
    route_guidance: bool = False
    route_resolution_m: float = .15
    route_replan_s: float = .5


def tracked_boxes(tracks, pose, slots=8, step=None):
    """Causal nearest-eight [x,y,hx,hy,yaw,vx,vy,age] at observation time."""
    selected=sorted(tracks.tracks.items(),key=lambda item:np.linalg.norm(item[1]['x'][:2]-pose[:2]))[:slots]
    boxes=np.array([[*v['x'][:2],*v['half_size'],v['yaw'],*v['x'][2:4],
        max(0.,(step-v['step'])*.02) if step is not None else 0.] for _,v in selected]).reshape(-1,8)
    return boxes,[name for name,_ in selected]


def forecast_boxes(boxes, future_s):
    """Constant-velocity positions at decision time + future_s; yaw stays measured."""
    predicted=boxes.copy()
    predicted[:,:2]+=boxes[:,5:7]*(boxes[:,7:8]+future_s)
    predicted[:,7]=0.
    return predicted


def rectangle_gaps(poses, boxes, limits):
    """SAT separating distance (a conservative lower bound outside rectangles)."""
    poses=np.asarray(poses)
    c,s=np.cos(poses[:,2]),np.sin(poses[:,2])
    gaps=[footprint_boundary_clearance(poses,limits)[:,None]]
    if len(boxes):
        delta=boxes[None,:,:2]-poses[:,None,:2]
        local=np.stack((delta[:,:,0]*c[:,None]+delta[:,:,1]*s[:,None],
                        -delta[:,:,0]*s[:,None]+delta[:,:,1]*c[:,None]),-1)
        angle=boxes[None,:,4]-poses[:,None,2]
        ca,sa=abs(np.cos(angle)),abs(np.sin(angle))
        hx,hy=boxes[:,2],boxes[:,3]
        obj_extent=np.stack((hx*ca+hy*sa,hx*sa+hy*ca),-1)
        robot_axes=abs(local)-FOOTPRINT-obj_extent
        co,so=np.cos(boxes[:,4]),np.sin(boxes[:,4])
        object_local=np.stack((delta[:,:,0]*co+delta[:,:,1]*so,-delta[:,:,0]*so+delta[:,:,1]*co),-1)
        body_extent=np.stack((FOOTPRINT[0]*ca+FOOTPRINT[1]*sa,FOOTPRINT[0]*sa+FOOTPRINT[1]*ca),-1)
        object_axes=abs(object_local)-boxes[None,:,2:4]-body_extent
        gaps.append(np.concatenate((robot_axes,object_axes),-1).max(-1))
    return np.concatenate(gaps,-1).min(-1)


def observed_route(start, goal, boxes, limits, resolution=.15, margin=.04):
    """Eight-connected A* on currently observed boxes; unknown cells are free.

    A circular enclosing footprint is used only for baseline route construction.
    The local controllers retain oriented-rectangle rollout collision checks.
    """
    radius=float(np.linalg.norm(FOOTPRINT))+margin
    lx,hx,ly,hy=limits
    xs=np.arange(lx+radius,hx-radius,resolution);ys=np.arange(ly+radius,hy-radius,resolution)
    xx,yy=np.meshgrid(xs,ys,indexing='ij');points=np.stack((xx,yy),-1)
    occupied=np.zeros(xx.shape,dtype=bool)
    for box in boxes:
        c,s=np.cos(box[4]),np.sin(box[4]);delta=points-box[:2]
        local=np.stack((delta[:,:,0]*c+delta[:,:,1]*s,-delta[:,:,0]*s+delta[:,:,1]*c),-1)
        gap=np.maximum(abs(local)-box[2:4],0.)
        occupied|=np.linalg.norm(gap,axis=-1)<radius
    free=np.argwhere(~occupied)
    def cell(point):
        return tuple(free[np.argmin(np.sum((points[~occupied]-point)**2,axis=1))])
    source,target=cell(start),cell(goal)
    cost={source:0.};parent={};frontier=[(0.,source)];closed=set()
    moves=[(dx,dy,float(np.hypot(dx,dy))) for dx in (-1,0,1) for dy in (-1,0,1) if dx or dy]
    while frontier:
        _,current=heapq.heappop(frontier)
        if current in closed:continue
        if current==target:
            route=[current]
            while route[-1]!=source:route.append(parent[route[-1]])
            cells=np.array(route[::-1]);path=points[cells[:,0],cells[:,1]]
            path=np.vstack((start,path,goal))
            return path[np.r_[True,np.linalg.norm(np.diff(path,axis=0),axis=1)>1e-6]]
        closed.add(current)
        for dx,dy,length in moves:
            nxt=(current[0]+dx,current[1]+dy)
            if not (0<=nxt[0]<len(xs) and 0<=nxt[1]<len(ys)) or occupied[nxt]:continue
            if dx and dy and (occupied[current[0]+dx,current[1]] or occupied[current[0],current[1]+dy]):continue
            proposed=cost[current]+length
            if proposed<cost.get(nxt,np.inf):
                cost[nxt]=proposed;parent[nxt]=current
                heuristic=float(np.hypot(nxt[0]-target[0],nxt[1]-target[1]))
                heapq.heappush(frontier,(proposed+heuristic,nxt))
    return None


class ClassicalNavigator:
    """A standalone baseline with the existing navigator command interface."""
    def __init__(self, course, method, seed=0, parameters=None, calibration=None):
        self.course,self.method=course,method
        self.p=BaselineParameters(**(parameters or {}))
        path=Path(calibration) if calibration else Path(__file__).with_name('models')/'response.json'
        self.response=np.asarray(load_response(path)['body_response'])
        self.calibration=str(path)
        self.rng=np.random.default_rng(seed+300007)
        self.lower=np.array([-self.p.reverse_limit_mps,-self.p.turn_limit_rps])
        self.upper=np.array([self.p.forward_limit_mps,self.p.turn_limit_rps])
        self.sequence=np.zeros((self.p.mppi_horizon_steps,2))
        self.previous=np.zeros(2)
        self.last_step=None;self.mode=0;self.switches=0;self.updates=0;self.trace=[]
        self.route=None;self.last_replan=None;self.route_updates=0

    def route_distance(self, positions):
        """Remaining path length plus cross-track distance, with continuous projection."""
        path=self.route
        segments=np.diff(path,axis=0);length=np.linalg.norm(segments,axis=1)
        arc=np.r_[0.,np.cumsum(length)]
        # Rollouts cover at most four seconds, so only nearby forward segments
        # are needed for projection. This bounds cost without scene information.
        keep=arc[:-1]<6.
        origin=path[:-1][keep];segment=segments[keep];span=length[keep]
        shape=positions.shape[:-1];query=positions.reshape(-1,2)
        delta=query[:,None]-origin
        phase=np.clip(np.sum(delta*segment,axis=-1)/span**2,0.,1.)
        distances=np.linalg.norm(delta-phase[:,:,None]*segment,axis=-1)
        index=distances.argmin(1);row=np.arange(len(query))
        cross=distances[row,index]
        remaining=arc[-1]-(arc[:-1][keep][index]+phase[row,index]*span[index])
        return remaining.reshape(shape),cross.reshape(shape)

    def response_step(self, velocity, command):
        curved=np.tanh(command[:,:1]/.1)
        features=np.concatenate((velocity,command,curved,
            (command[:,0]*command[:,1])[:,None],np.ones((len(command),1))),-1)
        if self.response.shape[1]==9:features=np.concatenate((features,curved**2),-1)
        return features@self.response.T

    def rollout(self, pose, twist, commands, boxes, predict_motion=False):
        count,horizon,_=commands.shape
        positions=np.empty((count,horizon,3));velocities=np.empty_like(positions)
        gaps=np.empty((count,horizon))
        current=np.broadcast_to(pose,(count,3)).copy()
        velocity=np.broadcast_to([twist[0],twist[1],0.],(count,3)).copy()
        for t in range(horizon):
            velocity=self.response_step(velocity,commands[:,t])
            mid=current[:,2]+.5*self.p.step_s*velocity[:,1]
            c,s=np.cos(mid),np.sin(mid)
            current[:,0]+=self.p.step_s*(velocity[:,0]*c-velocity[:,2]*s)
            current[:,1]+=self.p.step_s*(velocity[:,0]*s+velocity[:,2]*c)
            current[:,2]+=self.p.step_s*velocity[:,1]
            positions[:,t]=current;velocities[:,t]=velocity
            future_boxes=forecast_boxes(boxes,(t+1)*self.p.step_s) if predict_motion else boxes
            gaps[:,t]=rectangle_gaps(current,future_boxes,self.course.limits)
        return positions,velocities,gaps

    def apf(self, pose, twist, boxes):
        goal=self.course.goal[:2]-pose[:2];distance=np.linalg.norm(goal)
        force=goal/max(1.,distance)
        normals=[];distances=[]
        for box in boxes:
            c,s=np.cos(box[4]),np.sin(box[4]);rotation=np.array([[c,-s],[s,c]])
            local=(pose[:2]-box[:2])@rotation
            delta=local-np.clip(local,-box[2:4],box[2:4])
            length=np.linalg.norm(delta)
            if length>1e-6:
                normal=rotation@delta/length
                theta=np.arctan2(normal[1],normal[0])-pose[2]
                support=FOOTPRINT@[abs(np.cos(theta)),abs(np.sin(theta))]
                normals.append(normal);distances.append(length-support)
        c,s=abs(np.cos(pose[2])),abs(np.sin(pose[2]))
        ex,ey=FOOTPRINT@[c,s],FOOTPRINT@[s,c]
        lx,hx,ly,hy=self.course.limits
        normals.extend(([1.,0.],[-1.,0.],[0.,1.],[0.,-1.]))
        distances.extend((pose[0]-ex-lx,hx-pose[0]-ex,pose[1]-ey-ly,hy-pose[1]-ey))
        for normal,gap in zip(normals,distances):
            gap=max(.03,gap-self.p.margin_m)
            if gap<self.p.apf_range_m:
                force+=self.p.apf_repulsion*(1./gap-1./self.p.apf_range_m)/gap**2*np.asarray(normal)
        magnitude=np.linalg.norm(force)
        error=wrap(np.arctan2(force[1],force[0])-pose[2])
        command=np.array([min(self.p.cruise_mps,self.p.cruise_mps*magnitude)*max(0.,np.cos(error)),2.*error])
        return np.clip(command,self.lower,self.upper),dict(force=force.tolist())

    def dwa(self, pose, twist, boxes):
        acceleration=np.array([self.p.linear_acceleration,self.p.angular_acceleration])
        low=np.clip(twist-acceleration*self.p.step_s,self.lower,self.upper)
        high=np.clip(twist+acceleration*self.p.step_s,self.lower,self.upper)
        v=np.linspace(low[0],high[0],self.p.dwa_speed_samples)
        w=np.linspace(low[1],high[1],self.p.dwa_turn_samples)
        vv,ww=np.meshgrid(v,w,indexing='ij');choices=np.stack((vv.ravel(),ww.ravel()),-1)
        commands=np.repeat(choices[:,None],self.p.dwa_horizon_steps,1)
        positions,velocities,gaps=self.rollout(pose,twist,commands,boxes)
        # In addition to the sampled arc, check a decelerating stop trajectory.
        stop=choices.copy();stop_commands=[]
        for _ in range(10):
            stop=np.sign(stop)*np.maximum(0.,abs(stop)-acceleration*self.p.step_s)
            stop_commands.append(stop.copy())
        _,_,stop_gap=self.rollout(pose,twist,np.stack(stop_commands,1),boxes)
        admissible=(gaps.min(1)>self.p.margin_m)&(stop_gap.min(1)>self.p.margin_m)
        goal=self.course.goal[:2]
        distance=np.linalg.norm(positions[:,:,:2]-goal,axis=-1)
        delta=goal-positions[:,-1,:2]
        heading=abs(wrap(np.arctan2(delta[:,1],delta[:,0])-positions[:,-1,2]))
        start_distance=np.linalg.norm(goal-pose[:2]);far=np.tanh(start_distance)
        score=4.*distance[:,-1]+.8*heading*far+.3*np.mean(np.exp(-gaps/.25),1)
        score+=.4*(choices[:,0]-self.p.cruise_mps*far)**2
        score+=.1*np.sum((choices-self.previous)**2,1)
        if self.route is not None:
            remaining,cross=self.route_distance(positions[:,-1,:2])
            score=4.*remaining+8.*cross+.3*np.mean(np.exp(-gaps/.25),1)
            score+=.4*(choices[:,0]-self.p.cruise_mps*far)**2+.1*np.sum((choices-self.previous)**2,1)
        score=np.where(admissible,score,np.inf)
        if admissible.any():
            chosen=int(score.argmin());command=choices[chosen]
        else:
            chosen=None
            command=np.sign(twist)*np.maximum(0.,abs(twist)-acceleration*self.p.step_s)
        return np.clip(command,self.lower,self.upper),dict(admissible=int(admissible.sum()),candidates=len(choices),selected=chosen)

    def trajectory_cost(self, pose, commands, positions, velocities, gaps):
        distance=np.linalg.norm(positions[:,:,:2]-self.course.goal[:2],axis=-1)
        start_distance=np.linalg.norm(pose[:2]-self.course.goal[:2])
        margin=self.p.margin_m
        obstacle=8.*np.exp(-np.maximum(gaps-margin,-.1)/.18)
        obstacle+=1000.*(gaps<margin)+200.*np.maximum(margin-gaps,0.)
        delta=np.diff(np.concatenate((np.broadcast_to(self.previous,(len(commands),1,2)),commands),1),axis=1)
        progress=2.*(distance-start_distance)
        running=self.p.mppi_obstacle_weight*obstacle+.15*np.sum(delta**2,-1)
        # Near the target, predicted translation must fall rather than orbit.
        running+=2.*np.exp(-distance/.4)*(velocities[:,:,0]**2+velocities[:,:,2]**2)
        terminal=10.*(distance[:,-1]-start_distance)
        if self.route is not None:
            remaining,cross=self.route_distance(positions[:,:,:2])
            start_remaining,_=self.route_distance(pose[None,:2])
            progress=2.*(remaining-start_remaining)+8.*cross**2
            terminal=10.*(remaining[:,-1]-start_remaining)+8.*cross[:,-1]**2
        return self.p.step_s*(running+self.p.mppi_goal_weight*progress).sum(1)+self.p.mppi_goal_weight*terminal

    def mppi(self, pose, twist, boxes):
        p=self.p;steps=p.mppi_horizon_steps;knots=(steps+p.mppi_knot_steps-1)//p.mppi_knot_steps
        std=np.array([p.mppi_forward_std,p.mppi_turn_std])
        for _ in range(p.mppi_iterations):
            noise=self.rng.normal(size=(p.mppi_samples,knots,2))*std
            noise=np.repeat(noise,p.mppi_knot_steps,axis=1)[:,:steps]
            noise[0]=0.
            controls=np.clip(self.sequence[None]+noise,self.lower,self.upper)
            positions,velocities,gaps=self.rollout(pose,twist,controls,boxes,p.mppi_predict_motion)
            costs=self.trajectory_cost(pose,controls,positions,velocities,gaps)
            # Importance term for the Gaussian knot controls; bounded rollout
            # commands are the actuator adaptation, not a separate safety veto.
            nominal=self.sequence[::p.mppi_knot_steps]
            costs+=.05*p.mppi_temperature*np.sum(nominal[None]*noise[:,::p.mppi_knot_steps]/std**2,axis=(1,2))
            weights=np.exp(-(costs-costs.min())/p.mppi_temperature)
            weights/=weights.sum()
            self.sequence=np.clip(self.sequence+np.einsum('k,kta->ta',weights,noise),self.lower,self.upper)
        command=self.sequence[0].copy()
        _,_,selected_gaps=self.rollout(pose,twist,self.sequence[None],boxes,p.mppi_predict_motion)
        self.sequence[:-1]=self.sequence[1:];self.sequence[-1]=self.sequence[-2]
        return command,dict(sampled_sequences=p.mppi_samples*p.mppi_iterations,
            effective_samples=float(1./np.sum(weights**2)),best_sample_cost=float(costs.min()),
            prediction_horizon_s=steps*p.step_s,constant_velocity_prediction=p.mppi_predict_motion,
            selected_predicted_envelope_gap_m=float(selected_gaps.min()))

    def command(self, pose, twist, variance, tracks, step):
        if self.last_step is None or (step-self.last_step)*.02>=self.p.step_s-1e-8:
            started=time.perf_counter()
            boxes,identities=tracked_boxes(tracks,pose,self.p.object_slots,step)
            observed_boxes=boxes.copy()
            if self.method=='mppi':boxes=forecast_boxes(boxes,0.)
            if self.p.route_guidance and self.method!='apf' and (self.last_replan is None or
                    (step-self.last_replan)*.02>=self.p.route_replan_s-1e-8):
                self.route=observed_route(pose[:2],self.course.goal[:2],boxes,self.course.limits,
                                          self.p.route_resolution_m,self.p.margin_m)
                self.last_replan=step;self.route_updates+=1
            self.previous,diagnostics=getattr(self,self.method)(pose,twist,boxes)
            self.last_step=step;self.updates+=1
            self.trace.append(dict(time_s=step*.02,observed_pose=pose.tolist(),measured_twist=twist.tolist(),
                heading_variance=float(variance),object_identities=identities,boxes=boxes.tolist(),
                observed_boxes=observed_boxes.tolist(),box_columns=['x','y','half_x','half_y','yaw','vx','vy','age_s'],
                route=self.route.tolist() if self.route is not None else None,
                command=self.previous.tolist(),decision_ms=(time.perf_counter()-started)*1000,**diagnostics))
        old_mode=self.mode;v,w=self.previous
        self.mode=(4 if np.linalg.norm(pose[:2]-self.course.goal[:2])<.35 else
                   5 if v<-.04 else 0 if abs(v)<.04 else 2 if w>.1 else 3 if w<-.1 else 1)
        self.switches+=int(self.mode!=old_mode)
        return self.previous.copy()

    def budget(self):
        guided=self.p.route_guidance and self.method!='apf'
        dynamic=self.method=='mppi' and self.p.mppi_predict_motion
        return dict(architecture=('Online A* + ' if guided else '')+('Dynamic MPPI' if dynamic else self.method.upper()),
            parameters=asdict(self.p),controller_updates=self.updates,route_updates=self.route_updates,
            trainable_parameters=0,new_optimizer_steps=0,calibration=self.calibration,reference=REFERENCES[self.method],
            authority='Independent hand-designed baseline; no neural policy or scene-truth input',
            obstacle_model=('Causal position/velocity/size tracks; age compensated to now, then constant velocity at each matching future robot time; measured yaw held fixed'
                if dynamic else 'Tracked rectangles held stationary within each prediction horizon; MPPI compensates observation age to now'),
            implementation='Project adaptation; not the original authors software or a full navigation stack')
