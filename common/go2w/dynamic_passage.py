"""Plan entry, tail clearance and a stopping location as one interaction.

Passing intent stores a side and exit, while feedback updates the trajectory.
A short collision-free brake inside a recurring crossing is not a continuation.
"""
from dataclasses import dataclass, asdict
from types import SimpleNamespace
import numpy as np
from common.go2w.navigation import DT, wrap
from common.go2w.coordination_task import FOOTPRINT
from common.go2w.dynamic_continuation import ContinuationNavigator, ContinuationParameters


@dataclass
class PassageParameters(ContinuationParameters):
    horizon_s: float = 8.
    maximum_interaction_s: float = 14.
    response_margin_m: float = .06
    intent_cost_s: float = .5
    observation_range_m: float = 5.


class PassageNavigator(ContinuationNavigator):
    def __init__(self, course, steering='ordinary', parameters=None):
        super().__init__(course,steering,parameters or PassageParameters())
        self.intent=0
        self.object_status={}
        self.rejections=[]
        self.passage_times={}
        self.heading_inflation=0.
        self.interaction_horizon=self.p.horizon_s

    def forecasts(self, tracks, step, times):
        return tracks.forecasts(step,times)

    def route_field(self, tracks, step):
        current=tracks.forecasts(step,[0.])
        heuristic=[]
        for forecast in current:
            entry=dict(forecast)
            if entry.get('status')=='occluded':
                # Unknown reachable occupancy still constrains every actual
                # path. It must not turn the progress heuristic into infinity
                # and eliminate all safe observation-seeking actions.
                entry['radius']=np.array([entry['physical_radius']])
                entry.pop('segments',None)
            heuristic.append(entry)
        return super().route_field(SimpleNamespace(forecasts=lambda *_:heuristic),step)

    def desired(self, poses, routes, speeds, waiting):
        velocity,turn,target=super().desired(poses,routes,speeds,waiting)
        staging=np.linalg.norm(routes[:,-1]-self.course.goal[:2],axis=1)>.1
        settling=staging&(np.linalg.norm(poses[:,:2]-routes[:,-1],axis=1)<.18)
        # A waiting point specifies an exit heading as well as a location.
        # Chasing its last few lateral centimetres repeatedly destroys alignment.
        target[settling]=poses[settling,:2]+[1.,0.]
        turn[settling]=self.steering.predict(poses[settling,2],np.zeros(settling.sum()))
        velocity[settling]=np.where(abs(poses[settling,2])<.25,
            np.clip(routes[settling,-1,0]-poses[settling,0],-.08,.08),0.)
        delta=self.course.goal[:2]-poses[:,:2]
        final_line=(np.linalg.norm(delta,axis=1)<.9)&(abs(delta[:,1])<.08)&(abs(poses[:,2])<.2)&(speeds>0)
        velocity[final_line]=np.minimum(velocity[final_line],.20)
        return velocity,turn,target

    def terminal_ready(self, pose, twist):
        delta=self.course.goal[:2]-pose[:2]
        ex=np.array([np.cos(pose[2]),np.sin(pose[2])])@delta
        ey=np.array([-np.sin(pose[2]),np.cos(pose[2])])@delta
        smooth=(np.linalg.norm(delta)<.7 and ex>max(.35,5*abs(ey))
            and abs(wrap(pose[2]-self.course.goal[2]))<.15
            and 0<=twist[0]<=.22 and abs(twist[1])<.15)
        return bool(smooth or super().terminal_ready(pose,twist))

    def gates(self, tracks, step):
        gates=[]
        for forecast in tracks.forecasts(step,[0.]):
            if 'axis' not in forecast:continue
            axis=forecast['axis'];normal=np.array([-axis[1],axis[0]])
            if normal[0]<0:normal=-normal
            if normal[0]<.7:continue
            gates.append(dict(identity=forecast['identity'],center=forecast['centers'][0],normal=normal,
                axis=axis,radius=forecast['radius'][0]+self.p.margin_m+
                    self.p.response_margin_m+self.heading_inflation))
        return gates

    def outside(self, poses, gate):
        f=np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])];side=np.c_[-f[:,1],f[:,0]]
        width=FOOTPRINT[0]*abs(f@gate['normal'])+FOOTPRINT[1]*abs(side@gate['normal'])+gate['radius']
        signed=(poses[:,:2]-gate['center'])@gate['normal']
        return signed-width,signed+width

    def candidates(self, pose, tracks, step):
        routes,speeds,departure=super().candidates(pose,tracks,step)
        gates=self.gates(tracks,step)
        ahead=[g for g in gates if self.outside(pose[None],g)[0][0]<0]
        extra=[];extra_speeds=[]
        if ahead:
            gate=min(ahead,key=lambda g:g['center'][0])
            # Staging and retreat endpoints are outside the crossing including
            # the full body and response allowance. Curves may steer while exiting.
            x=gate['center'][0]-FOOTPRINT[0]-gate['radius']-.18
            for lateral in (-1.6,-1.2,0.,1.2,1.6):
                end=np.array([x,lateral]);mid=np.array([min(pose[0],x)-.15,lateral])
                if pose[0]<x:
                    extra.append(pose[:2]+np.linspace(0.,1.,5)[:,None]*(end-pose[:2]));extra_speeds.append(.6)
                else:
                    extra.append([pose[:2],.5*(pose[:2]+mid),mid,.5*(mid+end),end]);extra_speeds.append(-.25)
            # The moving blocker remains relevant even at a distant lateral
            # extreme. A single corridor can clear every forward tracked actor.
            observed=tracks.forecasts(step,[0.]);last=max([gate['center'][0]]+
                [f['centers'][0,0] for f in observed if pose[0]<f['centers'][0,0]<self.course.goal[0]-.8])
            for offset in (-1.8,-1.4,1.4,1.8):
                entry=min(x,max(pose[0]+.2,x-.3));exit_x=min(self.course.goal[0]-1.,last+.95)
                join=min(self.course.goal[0]-.7,exit_x+1.1)
                extra.append([pose[:2],[entry,offset],[exit_x,offset],[join,0.],self.course.goal[:2]])
                extra_speeds.append(.6)
        # Keep retained and stop last for a stable selection contract.
        if extra:
            routes=np.concatenate([routes[:-2],np.array(extra),routes[-2:]])
            speeds=np.r_[speeds[:-2],extra_speeds,speeds[-2:]]
            departure=np.r_[departure[:-2],np.full(len(extra),step),departure[-2:]]
        return routes,speeds,departure

    def rollout(self, pose, twist, routes, speeds, departure, step, braking_after=None):
        p=self.p;dt=p.prediction_step_s;n=len(speeds)
        times=np.arange(1,round((self.interaction_horizon+p.stopping_s)/dt)+1)*dt
        poses=np.tile(pose,(n,1));velocity=np.tile(twist,(n,1))
        paths=[poses.copy()];commands=[];velocities=[]
        for k,t in enumerate(times):
            v,w,_=self.desired(poses,routes,speeds,step+(t-dt)/DT<departure)
            desired=np.c_[v,w]
            stop=t>self.interaction_horizon if braking_after is None else k>=braking_after
            desired[stop]=0.
            velocity+=(1-np.exp(-dt/p.response_s))*(desired-velocity)
            poses[:,2]=wrap(poses[:,2]+dt*velocity[:,1])
            poses[:,:2]+=dt*velocity[:,0,None]*np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
            paths.append(poses.copy());commands.append(desired.copy());velocities.append(velocity.copy())
        return times,np.array(paths),np.array(commands),np.array(velocities)

    def clearances(self, paths, forecasts, variance):
        nominal=np.array([self.margins(poses,forecasts,k,variance,False) for k,poses in enumerate(paths[1:])])
        bounded=np.array([self.margins(poses,forecasts,k,variance) for k,poses in enumerate(paths[1:])])
        return nominal,bounded

    def plan(self, pose, twist, variance, tracks, step):
        p=self.p;self.crossing_axes(tracks,step)
        self.heading_inflation=np.linalg.norm(FOOTPRINT)*np.sin(min(.5,2*np.sqrt(variance)))
        gates=self.gates(tracks,step);routes,speeds,departure=self.candidates(pose,tracks,step)
        # Overlapping body-expanded crossing bands have no safe stop between
        # them. Their exit sets the interaction length, not an arbitrary timer.
        intervals=sorted((g['center'][0]-g['radius']-np.linalg.norm(FOOTPRINT),
                          g['center'][0]+g['radius']+np.linalg.norm(FOOTPRINT)) for g in gates
                         if self.outside(pose[None],g)[0][0]<0)
        group_end=pose[0]
        if intervals:
            group_end=intervals[0][1]
            for left,right in intervals[1:]:
                if left>group_end:break
                group_end=max(group_end,right)
        duration=(group_end-pose[0])/p.cruise_mps+abs(wrap(pose[2]))/self.steering.p.yaw_limit+1.
        self.interaction_horizon=min(p.maximum_interaction_s,max(p.horizon_s,duration))
        n=len(speeds);retained=n-2;self.max_candidates=max(self.max_candidates,n)
        times,paths,commands,velocities=self.rollout(pose,twist,routes,speeds,departure,step)
        forecasts=self.forecasts(tracks,step,times);nominal,bounded=self.clearances(paths,forecasts,variance)
        trusted=round(p.trusted_s/p.prediction_step_s);threshold=p.margin_m+p.response_margin_m
        # For each candidate, find an entire tail-clear passage when its next
        # committed portion enters a gate. Otherwise a short stop is sufficient.
        exit_step=np.zeros(n,dtype=int);entry_step=np.full(n,-1,dtype=int)
        complete=np.ones(n,dtype=bool);active=np.zeros(n,dtype=bool)
        passage_details=[]
        for gate in gates:
            plus,minus=self.outside(paths.reshape(-1,3),gate)
            plus=plus.reshape(len(paths),n);minus=minus.reshape(len(paths),n)
            in_gate=(plus<0)&(minus>0)
            for j in range(n):
                entered=np.flatnonzero(in_gate[:round(self.interaction_horizon/p.prediction_step_s)+1,j])
                if not len(entered):continue
                if active[j]:continue
                active[j]=True;begin=int(entered[0]);entry_step[j]=begin if entry_step[j]<0 else min(entry_step[j],begin)
                forward=speeds[j]>0 and routes[j,-1,0]>gate['center'][0]
                cleared=np.flatnonzero((plus[:,j]>0 if forward else minus[:,j]<0)&(np.arange(len(paths))>=begin))
                finish=int(cleared[0]) if len(cleared) else len(times)
                complete[j]&=finish<len(times)-round(p.stopping_s/p.prediction_step_s)
                exit_step[j]=max(exit_step[j],finish)
                passage_details.append(dict(candidate=j,obstacle=gate['identity'],entry_s=begin*p.prediction_step_s,
                    tail_clear_s=finish*p.prediction_step_s if len(cleared) else None))
        # Feedback follows the selected curve until it clears, then brakes.
        # This is a spatial endpoint constraint, not a fixed short rolling exit.
        brake_after=np.maximum(1,exit_step+1)
        _,backup,backup_commands,backup_velocity=self.rollout(pose,twist,routes,speeds,departure,step,brake_after)
        # If braking after one crossing ends inside the next, extend the same
        # route to that crossing's tail-clear exit and recheck the whole motion.
        # At most one extension per tracked crossing is needed.
        for _ in gates:
            extended=False
            for gate in gates:
                plus,minus=self.outside(backup[-1],gate)
                for j in np.flatnonzero((plus<0)&(minus>0)&complete):
                    route_plus,route_minus=self.outside(paths[:,j],gate)
                    forward=speeds[j]>0 and routes[j,-1,0]>gate['center'][0]
                    clear=(route_plus>0 if forward else route_minus<0)
                    clear[:brake_after[j]]=False
                    found=np.flatnonzero(clear)
                    finish=int(found[0]) if len(found) else len(times)
                    complete[j]=finish<len(times)-round(p.stopping_s/p.prediction_step_s)
                    if complete[j]:
                        exit_step[j]=finish;brake_after[j]=finish+1;extended=True
                    passage_details.append(dict(candidate=int(j),obstacle=gate['identity'],
                        entry_s=None,tail_clear_s=finish*p.prediction_step_s if complete[j] else None,
                        reason='no_exterior_stop_between_crossings'))
            if not extended:break
            _,backup,backup_commands,backup_velocity=self.rollout(pose,twist,routes,speeds,departure,step,brake_after)
        backup_nominal,backup_bound=self.clearances(backup,forecasts,variance)
        end_safe=np.ones(n,dtype=bool)
        for gate in gates:
            plus,minus=self.outside(backup[-1],gate);end_safe&=(plus>=0)|(minus<=0)
        checks=np.minimum(len(times)-1,brake_after+round(p.stopping_s/p.prediction_step_s))
        near=bounded[:trusted].min(0)
        backup_clear=np.array([backup_bound[:checks[j]+1,j].min() for j in range(n)])
        pass_clear=np.array([bounded[:max(trusted,exit_step[j]),j].min() for j in range(n)])
        backup_safe=complete&end_safe&(backup_clear>=threshold)
        feasible=backup_safe&(near>=threshold)&(pass_clear>=threshold)
        feasible&=(departure<=step)|(active&complete)
        # Time-to-go and time spent waiting share seconds as their unit. The
        # lateral route commitment changes only for a meaningful feasible gain.
        final=paths[round(self.interaction_horizon/p.prediction_step_s)]
        field,origin,resolution=self.route_field(tracks,step)
        grid=np.rint((final[:,:2]-origin)/resolution).astype(int)
        distance=np.full(n,np.inf)
        for di in (-1,0,1):
            for dj in (-1,0,1):
                cell=grid+[di,dj]
                cell[:,0]=np.clip(cell[:,0],0,field.shape[1]-1);cell[:,1]=np.clip(cell[:,1],0,field.shape[0]-1)
                distance=np.minimum(distance,field[cell[:,1],cell[:,0]]+np.linalg.norm(final[:,:2]-origin-resolution*cell,axis=1))
        feasible&=np.isfinite(distance)
        remaining_time=distance/p.cruise_mps
        for gate in gates:
            plus,minus=self.outside(final,gate)
            before=minus<0
            if not before.any():continue
            approach_times=[]
            for offset in (-1.4,1.4):
                entry=np.array([gate['center'][0]-FOOTPRINT[0]-gate['radius']-.18,offset])
                exit_point=np.array([gate['center'][0]+FOOTPRINT[0]+gate['radius']+.18,offset])
                delta=entry-final[:,:2];length=np.linalg.norm(delta,axis=1)
                angle=np.arctan2(delta[:,1],delta[:,0])
                turn_time=(abs(wrap(angle-final[:,2]))+abs(wrap(angle)))/self.steering.p.yaw_limit
                turn_time[length<.18]=abs(wrap(final[length<.18,2]))/self.steering.p.yaw_limit
                approach_times.append((length+np.linalg.norm(exit_point-entry)+
                    np.linalg.norm(self.course.goal[:2]-exit_point))/p.cruise_mps+turn_time)
            remaining_time[before]=np.min(approach_times,axis=0)[before]
            break
        progress_time=np.linalg.norm(paths[1:,:,:2]-self.course.goal[:2],axis=2).sum(0)*p.prediction_step_s/max(.6,np.linalg.norm(pose[:2]-self.course.goal[:2]))
        travel=np.linalg.norm(np.diff(paths[:,:,:2],axis=0),axis=2).sum(0)
        cost=remaining_time+.15*travel+.04*np.sum(velocities[:,:,1]**2,axis=0)*p.prediction_step_s+progress_time
        cost+=2*np.maximum(0.,.45-nominal).sum(0)*p.prediction_step_s
        side=np.sign(routes[:,2,1]).astype(int)
        if self.intent:cost+=p.intent_cost_s*((side!=self.intent)&(side!=0))
        if feasible.any():
            selected=int(np.argmin(np.where(feasible,cost,np.inf)))
            if feasible[retained] and speeds[retained]>0 and cost[retained]<=cost[selected]+p.route_retention_m:selected=retained
            staging_in_progress=(np.linalg.norm(routes[retained,-1]-self.course.goal[:2])>.1
                and np.linalg.norm(pose[:2]-routes[retained,-1])>.18)
            crossing_in_progress=active[retained] and entry_step[retained]==0
            if feasible[retained] and speeds[retained]>0 and (staging_in_progress or crossing_in_progress):
                selected=retained
            lost=[f for f in forecasts if f['status']=='occluded']
            if lost and not np.any(feasible&active&(speeds>0)):
                # Resolve missing information from a checked exterior staging
                # position. Last seen locations are targets for reacquisition,
                # never substituted for the unknown collision occupancy.
                distance_to_observe=np.max([np.linalg.norm(final[:,:2]-f['centers'][0],axis=1)
                    for f in lost],axis=0)
                information_time=np.maximum(0.,distance_to_observe-(p.observation_range_m-.5))/p.cruise_mps
                score=cost+information_time
                hidden=distance_to_observe>p.observation_range_m-.5
                if np.any(feasible&~hidden):score[hidden]=np.inf
                selected=int(np.argmin(np.where(feasible,score,np.inf)))
            self.recovery=False;self.certified=True
        else:
            # Failure remains explicit. Compare complete curved exits, with
            # clearance through the exit, rather than repeated forward creeping.
            clearance=np.array([backup_nominal[:checks[j]+1,j].min() for j in range(n)])
            candidates=complete&end_safe
            outside_now=all((self.outside(pose[None],g)[0][0]>=0 or self.outside(pose[None],g)[1][0]<=0) for g in gates)
            selected=n-1 if outside_now and end_safe[-1] else int(np.argmax(np.where(candidates,clearance,-np.inf))) if candidates.any() else int(np.argmax(near))
            self.recovery=True;self.certified=False;self.no_feasible+=1
        self.recovery_command=commands[0,selected].copy()
        old_mode=self.mode;previous=self.intent
        self.route_changes+=int(selected!=retained and side[selected]!=previous and speeds[selected]!=0)
        self.route=routes[selected].copy();self.speed=float(speeds[selected]);self.depart_step=int(departure[selected])
        if self.speed>0 and side[selected]:self.intent=int(side[selected])
        _,_,target=self.desired(pose[None],self.route[None],np.array([self.speed]),np.array([step<self.depart_step]))
        self.target=target[0]
        holding=self.speed==0 or step<self.depart_step or np.linalg.norm(pose[:2]-self.route[-1])<.08
        self.mode=0 if holding else 5 if self.speed<0 else 2 if self.target[1]>.2 else 3 if self.target[1]<-.2 else 1
        self.phase=1 if active[selected] else 0 if holding else 2
        self.switches+=int(self.plans>0 and self.mode!=old_mode);self.plans+=1
        self.path=paths[:,selected];self.reserve_path=backup[:checks[selected]+2,selected]
        self.reserve_commands=backup_commands[:checks[selected]+1,selected];self.reserve_step=step
        self.last=dict(mode=self.mode,feasible=int(feasible.sum()),candidate_count=n,plans=self.plans,
            no_feasible=self.no_feasible,switches=self.switches,route_changes=self.route_changes,phase=self.phase,
            departure_step=self.depart_step,recovery=self.recovery,reserve_reused=False,
            predicted_clearance=float(pass_clear[selected]),nominal_clearance=float(nominal[:,selected].min()),
            near_clearance=float(near[selected]),brake_clearance=float(backup_clear[selected]),
            backup_available=bool(backup_safe[selected]),entry_s=float(max(0,entry_step[selected])*p.prediction_step_s),
            tail_clear_s=float(exit_step[selected]*p.prediction_step_s),intent_side=self.intent)
        self.last['interaction_horizon_s']=self.interaction_horizon
        self.rejections=[]
        for j in range(n):
            if feasible[j]:continue
            reasons=[]
            if near[j]<threshold:reasons.append('near')
            if pass_clear[j]<threshold:reasons.append('passage')
            if backup_clear[j]<threshold:reasons.append('backup')
            if not complete[j]:reasons.append('tail_not_clear')
            if not end_safe[j]:reasons.append('terminal_stopping_place')
            self.rejections.append(dict(candidate=j,reasons=reasons,conflicts=[]))
        for gate in gates:
            plus,minus=self.outside(backup[-1],gate)
            for item in self.rejections:
                j=item['candidate']
                if plus[j]<0 and minus[j]>0:
                    item['conflicts'].append(dict(obstacle=gate['identity'],condition='terminal_stopping_place',
                        prediction_s=float(times[checks[j]])))
        self.object_status={}
        for f in forecasts:
            object_bound=np.array([self.margins(paths[k+1], [f], k, variance,include_map=False) for k in range(len(times))])
            object_nominal=np.array([self.margins(paths[k+1], [f], k, variance,False,include_map=False) for k in range(len(times))])
            object_backup=np.array([self.margins(backup[k+1], [f], k, variance,include_map=False) for k in range(len(times))])
            rejected=0
            for item in self.rejections:
                j=item['candidate'];caused=False
                for constraint,values,stop in (('path',object_bound,max(trusted,exit_step[j])),
                                                ('backup',object_backup,checks[j]+1)):
                    hits=np.flatnonzero(values[:stop,j]<threshold)
                    if len(hits):
                        k=int(hits[0]);condition=constraint
                        if constraint=='path':condition='nominal_path' if object_nominal[k,j]<threshold else 'confidence_boundary'
                        item['conflicts'].append(dict(obstacle=f['identity'],condition=condition,
                            prediction_s=float(times[k]),clearance_m=float(values[k,j])))
                        caused=True
                rejected+=int(caused)
            minimum=object_bound[:max(trusted,exit_step[selected]),selected]
            k=int(np.argmin(minimum))
            plus=next((self.outside(pose[None],g)[0][0] for g in gates if g['identity']==f['identity']),None)
            if plus is None:
                plus=pose[0]-FOOTPRINT[0]*abs(np.cos(pose[2]))-FOOTPRINT[1]*abs(np.sin(pose[2]))-f['centers'][0,0]-f['physical_radius']-p.margin_m
            if plus is not None and plus>=0:self.passage_times.setdefault(f['identity'],step*DT)
            self.object_status[f['identity']]=dict(status=f['status'],age_s=f['age_s'],
                selected_clearance_m=float(minimum[k]),prediction_s=float(times[k]),
                rejected_candidates=rejected,
                tail_passed_s=self.passage_times.get(f['identity']),model=f.get('model','constant_acceleration'))
        self.diagnostics=dict(selected=selected,candidates=n,objects=self.object_status,rejections=self.rejections,
            selected_speed_mps=self.speed,selected_route=self.route.tolist(),
            passages=passage_details,entry_s=self.last['entry_s'],tail_clear_s=self.last['tail_clear_s'])
        probes=[.3,.6,1.2]
        self.diagnostics['prediction_probes']=dict(times_s=probes,
            robot=np.array([np.interp(probes,np.r_[0.,times],paths[:,selected,k]) for k in range(3)]).T.tolist(),
            obstacles={f['identity']:f['centers'].tolist() for f in tracks.forecasts(step,probes)})
        return self.diagnostics

    def budget(self):
        return dict(super().budget(),parameters=asdict(self.p),intent='side + spatial exit + absolute departure')
