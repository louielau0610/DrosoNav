"""Shared sampled receding-horizon navigation and its physical task geometry."""
from dataclasses import asdict, dataclass
from copy import deepcopy
import heapq
import numpy as np
from common.go2w.navigation import DT, TerminalPathTracker, wrap
from common.go2w.coordination_task import FOOTPRINT, rectangle, polygon_clearance
from common.go2w.dynamic_sensing import intersects
from transient_persistent.goal_steering import GoalSteering


class DynamicCourse:
    def __init__(self, spec):
        self.spec = spec
        length = spec.get('length', 8.)
        self.goal = np.array([length, 0., 0.])
        self.pose = np.column_stack([np.linspace(0., length, 81), np.zeros((81, 2))])
        self.limits = [-1., length+1.3, -2.8, 2.8]
        self.obstacles = [dict(name='parking_cap', center=[length+.81, 0.], half_size=[.06, .9], yaw=0.)]
        self.actors = [dict(name='crossing', center=[.38*length, -1.9], half_size=[.23, .30], yaw=0., moving=True),
                       dict(name='occupying', center=[.67*length, 0.], half_size=[.28, .34], yaw=0., moving=True)]
        self.landmarks = dict(tag17=np.array([length, 3.]), tag42=np.array([length, -3.]))

    def centers(self, time):
        variant=self.spec.get('future_variant')
        if variant and time>variant['onset_s']:
            elapsed=time-variant['onset_s']
            # Environment-only alternative future. Position and velocity are
            # continuous at branching; the policy never receives this parameter.
            time+= (variant['rate']-1.)*(elapsed-(1.-np.exp(-elapsed)))
        centers = np.array([obj['center'] for obj in self.actors])
        if self.spec.get('dynamic', False):
            t = max(0., time-self.spec.get('phase', 0.))
            centers[0, 1] = -1.9*np.cos(np.pi*max(0., t-1.5)/6.)
            centers[1, 1] = 2.3*np.clip((t-18.)/4., 0., 1.)
            if self.spec.get('second_motion')=='persistent':centers[1,1]=0.
            elif self.spec.get('second_motion')=='independent':
                # Environment-only test schedule; none of these parameters
                # are present in the navigation map or detector packets.
                centers[1,1]=1.5*np.sin(.6*(time-self.spec.get('second_phase',0.)))
        centers[:, 1] *= self.spec.get('mirror', 1)
        return centers

    def visible(self, position, centers):
        if not self.spec.get('occlusion', False): return list(self.landmarks)
        boxes = [(w['center'], w['half_size']) for w in self.obstacles]
        boxes += [(center, obj['half_size']) for center, obj in zip(centers, self.actors)]
        return [identity for identity, point in self.landmarks.items()
                if not any(intersects(position, point, center, half) for center, half in boxes)]

    def clearance(self, pose, centers):
        body = rectangle(pose[:2], FOOTPRINT, pose[2])
        walls = [rectangle(w['center'], w['half_size'], 0.) for w in self.obstacles]
        walls += [rectangle(c, o['half_size'], 0.) for c, o in zip(centers, self.actors)]
        lx, hx, ly, hy = self.limits
        boundary = min(body[:, 0].min()-lx, hx-body[:, 0].max(), body[:, 1].min()-ly, hy-body[:, 1].max())
        return min(boundary, *(polygon_clearance(body, wall) for wall in walls))


class MovingWorld:
    """Prescribed collidable mocap bodies, plus robot-only contact evaluation."""
    def __init__(self, base, course):
        self.course, self.origin = course, base.data.time
        self.mocap = [base.model.body(o['name']+'_body').mocapid[0] for o in course.actors]
        self.obstacle_ids = {base.model.geom(o['name']).id for o in course.obstacles+course.actors}
        self.robot_ids = set(range(base.model.ngeom))-self.obstacle_ids-{base.floor_id}
        self.collided, self.contact_steps = False, 0
        self.contact_events, self.active_pairs, self.pair_steps = [], set(), {}
        self.place(base, 0.)

    def place(self, base, time):
        base.data.mocap_pos[self.mocap, :2] = self.course.centers(time)

    def __call__(self, base):
        pairs = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in base.data.contact
                 if c.dist <= 0. and ((int(c.geom1) in self.obstacle_ids and int(c.geom2) in self.robot_ids)
                      or (int(c.geom2) in self.obstacle_ids and int(c.geom1) in self.robot_ids))}
        for pair in pairs:
            self.pair_steps[pair] = self.pair_steps.get(pair, 0)+1
            if pair not in self.active_pairs:
                self.contact_events.append(dict(physics_time_s=float(base.data.time-self.origin),
                    geometry_time_s=float(base.data.time-self.origin-base.model.opt.timestep),
                    geom_ids=list(pair),
                    bodies=[base.model.body(base.model.geom_bodyid[g]).name for g in pair],
                    pair=[base.model.geom(g).name for g in pair]))
        self.active_pairs = pairs
        contact = bool(pairs)
        self.collided |= contact; self.contact_steps += int(contact)
        self.place(base, base.data.time-self.origin)


@dataclass
class PlannerParameters:
    horizon_s: float = 1.2
    prediction_step_s: float = .12
    replan_steps: int = 5
    lookahead_m: float = 1.8
    cruise_mps: float = .60
    response_s: float = .28
    margin_m: float = .12
    lateral_cost: float = .03
    switch_cost: float = .12
    route_grid_m: float = .20
    uncertainty_cost: float = .8


class LocalNavigator:
    """Compare executable waypoint/speed policies, then apply the first action.

    Heading/goal readout is the only controller choice. Candidate set, physics
    predictor, obstacle tracks, clearance constraints and objective are shared.
    The reference line specifies progress; it does not prescribe a detour.
    """
    def __init__(self, course, steering='ordinary', parameters=None):
        self.course, self.p = course, parameters or PlannerParameters()
        self.steering = GoalSteering(steering)
        self.tracker = TerminalPathTracker()
        self.terminal = False
        self.target, self.speed = np.array([1.8, 0.]), 0.
        self.last, self.path = {}, np.zeros((1, 3))
        self.plans = self.switches = self.no_feasible = 0
        self.mode = 0

    def margins(self, poses, forecasts, sample, heading_variance, uncertainty=True, include_map=True):
        f = np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
        lateral = np.c_[-f[:, 1], f[:, 0]]
        inflation = np.linalg.norm(FOOTPRINT)*np.sin(min(.5, 2*np.sqrt(heading_variance)))
        extent = FOOTPRINT[0]*abs(f)+FOOTPRINT[1]*abs(lateral)
        lx, hx, ly, hy = self.course.limits
        clearance = np.minimum.reduce([poses[:, 0]-extent[:, 0]-lx,
            hx-poses[:, 0]-extent[:, 0], poses[:, 1]-extent[:, 1]-ly,
            hy-poses[:, 1]-extent[:, 1]])
        if not include_map:clearance=np.full(len(poses),np.inf)
        for wall in self.course.obstacles if include_map else []:
            # Separating-axis gaps are a conservative distance bound for the
            # oriented task footprint and an axis-aligned mapped wall.
            offset = np.asarray(wall['center'])-poses[:, :2]
            half = np.asarray(wall['half_size'])
            world_gap = abs(offset)-extent-half
            local_gap = np.c_[abs(np.sum(offset*f, axis=1))-FOOTPRINT[0]-abs(f)@half,
                abs(np.sum(offset*lateral, axis=1))-FOOTPRINT[1]-abs(lateral)@half]
            clearance = np.minimum(clearance, np.c_[world_gap, local_gap].max(axis=1))
        for track in forecasts:
            if 'segments' in track and uncertainty:
                endpoints=track['segments'][sample]
                a=(endpoints[0]-poses[:,:2]);b=(endpoints[1]-poses[:,:2])
                # Separating-axis lower bound for a finite capsule and body.
                normal=np.array([-track['axis'][1],track['axis'][0]])
                gaps=[]
                for axis,half in ((f,np.full(len(poses),FOOTPRINT[0])),
                                  (lateral,np.full(len(poses),FOOTPRINT[1])),
                                  (np.tile(normal,(len(poses),1)),
                                   FOOTPRINT[0]*abs(f@normal)+FOOTPRINT[1]*abs(lateral@normal))):
                    low=np.minimum((a*axis).sum(1),(b*axis).sum(1))
                    high=np.maximum((a*axis).sum(1),(b*axis).sum(1))
                    gaps.append(np.maximum(low,-high)-half)
                clearance=np.minimum(clearance,np.max(gaps,axis=0)-track['radius'][sample])
                continue
            offset = track['centers'][sample]-poses[:, :2]
            local = np.c_[np.sum(offset*f, axis=1), np.sum(offset*lateral, axis=1)]
            distance = np.linalg.norm(np.maximum(abs(local)-FOOTPRINT, 0.), axis=1)
            clearance = np.minimum(clearance, distance-(track['radius'][sample] if uncertainty else track['physical_radius']))
        return clearance-inflation

    def terminal_ready(self, pose, twist):
        delta = self.course.goal[:2]-pose[:2]
        distance = np.linalg.norm(delta)
        h = wrap(self.course.goal[2]-pose[2])
        lateral = -np.sin(self.course.goal[2])*delta[0]+np.cos(self.course.goal[2])*delta[1]
        aligned=(abs(lateral)<.06 and abs(h)<.25 and abs(twist[0])<.22 and abs(twist[1])<.25)
        ex=np.cos(pose[2])*delta[0]+np.sin(pose[2])*delta[1]
        ey=-np.sin(pose[2])*delta[0]+np.cos(pose[2])*delta[1]
        rolling=(ex>max(.15,3.5*abs(ey)) and abs(h)<.35 and 0.<=twist[0]<=.22 and abs(twist[1])<.25)
        # A stopped robot with residual lateral error still needs a route to
        # completion. Let the checked terminal maneuver recover that posture.
        stopped=abs(twist[0])<.06 and abs(twist[1])<.12
        return bool(distance<.35 and (aligned or rolling or stopped))

    def terminal_command(self, pose, twist, variance, tracks, step):
        """Preview the actual docking state machine, including its braking tail.

        A blocked maneuver returns to obstacle planning; docking is not latched
        solely by distance. The preview and controller have independent state.
        """
        preview = deepcopy(self.tracker)
        predicted, velocity = np.asarray(pose).copy(), np.asarray(twist).copy()
        braking, brake_velocity = predicted.copy(), velocity.copy()
        poses = [predicted.copy()]
        brake_poses = [braking.copy()]
        duration = 1.2
        times = np.arange(1, round(duration/DT)+1)*DT
        forecasts = tracks.forecasts(step, times)
        clearance = np.inf
        brake_clearance = np.inf
        for k, _ in enumerate(times):
            desired = preview.command(predicted, self.course.goal, np.zeros(2), velocity)
            brake_desired = desired if k*DT < self.p.replan_steps*DT else np.zeros(2)
            brake_velocity += (1-np.exp(-DT/self.p.response_s))*(brake_desired-brake_velocity)
            braking[2] = wrap(braking[2]+DT*brake_velocity[1])
            braking[:2] += DT*brake_velocity[0]*np.array([np.cos(braking[2]),np.sin(braking[2])])
            brake_clearance = min(brake_clearance,self.margins(braking[None],forecasts,k,variance)[0])
            brake_poses.append(braking.copy())
            velocity += (1-np.exp(-DT/self.p.response_s))*(desired-velocity)
            predicted[2] = wrap(predicted[2]+DT*velocity[1])
            predicted[:2] += DT*velocity[0]*np.array([np.cos(predicted[2]), np.sin(predicted[2])])
            clearance = min(clearance, self.margins(predicted[None], forecasts, k, variance)[0])
            poses.append(predicted.copy())
        if min(clearance,brake_clearance) < self.p.margin_m:
            self.terminal = False
            self.tracker.goal = None
            self.last = {}
            return None
        self.terminal = True
        self.mode = 4
        command = self.tracker.command(pose, self.course.goal, np.zeros(2), twist)
        self.path = np.asarray(poses)
        self.reserve_path = np.asarray(brake_poses)
        self.target = self.course.goal[:2].copy()
        self.steering.last = dict(goal_heading=float(self.course.goal[2]),
            goal_error=float(wrap(self.course.goal[2]-pose[2])), expression=False,
            populations=np.zeros((3, self.steering.p.units)))
        self.last.update(mode=4, planned_speed_mps=float(command[0]),
            predicted_clearance=float(clearance), near_clearance=float(clearance), feasible=1, phase=0,
            brake_clearance=float(brake_clearance),backup_available=True,recovery=False,reserve_reused=False)
        return command

    def route_field(self, tracks, step):
        resolution = self.p.route_grid_m
        lx, hx, ly, hy = self.course.limits
        xs, ys = np.arange(lx, hx+resolution/2, resolution), np.arange(ly, hy+resolution/2, resolution)
        x, y = np.meshgrid(xs, ys)
        radius = float(np.linalg.norm(FOOTPRINT))+self.p.margin_m
        blocked = (x < lx+radius)|(x > hx-radius)|(y < ly+radius)|(y > hy-radius)
        for wall in self.course.obstacles:
            dx = np.maximum(abs(x-wall['center'][0])-wall['half_size'][0], 0.)
            dy = np.maximum(abs(y-wall['center'][1])-wall['half_size'][1], 0.)
            blocked |= np.hypot(dx,dy) < radius
        for track in tracks.forecasts(step,[0.]):
            if 'segments' in track:
                a,b=track['segments'][0];delta=b-a
                t=np.clip(((x-a[0])*delta[0]+(y-a[1])*delta[1])/max(1e-9,delta@delta),0.,1.)
                blocked |= np.hypot(x-a[0]-t*delta[0],y-a[1]-t*delta[1]) < radius+track['radius'][0]
            else:blocked |= np.hypot(x-track['centers'][0,0],y-track['centers'][0,1]) < radius+track['radius'][0]
        distances = np.full(x.shape, np.inf)
        gx, gy = int(round((self.course.goal[0]-lx)/resolution)), int(round((self.course.goal[1]-ly)/resolution))
        if blocked[gy,gx]:
            # A valid continuous goal can round into the inflated parking wall.
            # Connect it to the nearest free neighbouring cell; do not change
            # the route field when the original goal cell is already free.
            goal_distance=np.hypot(x-self.course.goal[0],y-self.course.goal[1])
            neighbours=np.argwhere((goal_distance<=np.sqrt(2)*resolution)&~blocked)
            if not len(neighbours):return distances,np.array([lx,ly]),resolution
            gy,gx=neighbours[np.argmin(goal_distance[neighbours[:,0],neighbours[:,1]])]
        distances[gy,gx] = 0.; queue = [(0.,gy,gx)]
        neighbours = [(i,j,np.hypot(i,j)*resolution) for i in (-1,0,1) for j in (-1,0,1) if i or j]
        while queue:
            cost,i,j = heapq.heappop(queue)
            if cost > distances[i,j]: continue
            for di,dj,length in neighbours:
                ni,nj = i+di,j+dj
                if not (0 <= ni < len(ys) and 0 <= nj < len(xs)): continue
                if blocked[ni,nj] or blocked[i,nj] or blocked[ni,j]: continue
                value = cost+length
                if value < distances[ni,nj]:
                    distances[ni,nj] = value; heapq.heappush(queue,(value,ni,nj))
        return distances, np.array([lx,ly]), resolution

    def plan(self, pose, twist, variance, tracks, step):
        p, goal = self.p, self.course.goal
        targets, speeds = [], []
        for lookahead in (.8, p.lookahead_m):
            x = min(goal[0], pose[0]+lookahead)
            lateral = np.array([-2., -1., 0., 1., 2.])*min(1., max(0., (goal[0]-x)/1.5))
            for y in lateral:
                for speed in (p.cruise_mps*.5, p.cruise_mps):
                    targets.append([x,y]); speeds.append(speed)
        targets += [self.target.tolist()]+[(pose[:2]+[np.cos(angle),np.sin(angle)]).tolist()
                    for angle in (-np.pi/2,0.,np.pi/2)]+[self.target.tolist()]
        speeds += [self.speed,-.20,-.20,-.20,0.]
        targets, speeds = np.asarray(targets), np.asarray(speeds)
        n = len(speeds)
        poses = np.tile(pose, (n, 1)); v = np.full(n, twist[0]); w = np.full(n, twist[1])
        times = np.arange(1, round(p.horizon_s/p.prediction_step_s)+1)*p.prediction_step_s
        forecasts = tracks.forecasts(step, times)
        minimum = np.full(n, np.inf); nominal = np.full(n, np.inf)
        distance = np.zeros(n); turning = np.zeros(n)
        paths = [poses.copy()]
        for k, _ in enumerate(times):
            delta = targets-poses[:, :2]
            angles = np.arctan2(delta[:, 1], delta[:, 0])
            error = wrap(angles-poses[:, 2])
            desired_v = speeds*np.maximum(0., np.cos(error))
            desired_v = np.minimum(desired_v, np.linalg.norm(delta, axis=1))
            desired_w = self.steering.predict(poses[:, 2], angles)
            desired_w[speeds == 0] = 0.
            blend = 1-np.exp(-p.prediction_step_s/p.response_s)
            v += blend*(desired_v-v); w += blend*(desired_w-w)
            poses[:, 2] = wrap(poses[:, 2]+w*p.prediction_step_s)
            poses[:, :2] += v[:, None]*p.prediction_step_s*np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
            minimum = np.minimum(minimum, self.margins(poses, forecasts, k, variance))
            nominal = np.minimum(nominal, self.margins(poses, forecasts, k, variance, uncertainty=False))
            distance += abs(v)*p.prediction_step_s
            turning += w**2*p.prediction_step_s
            paths.append(poses.copy())
        field, origin, resolution = self.route_field(tracks,step)
        grid = np.rint((poses[:,:2]-origin)/resolution).astype(int)
        route_cost = np.full(n,np.inf)
        for di in (-1,0,1):
            for dj in (-1,0,1):
                cells=grid+[di,dj]
                cells[:,0]=np.clip(cells[:,0],0,field.shape[1]-1);cells[:,1]=np.clip(cells[:,1],0,field.shape[0]-1)
                cost_to_cell=np.linalg.norm(poses[:,:2]-(origin+resolution*cells),axis=1)
                route_cost=np.minimum(route_cost,field[cells[:,1],cells[:,0]]+cost_to_cell)
        cost = route_cost+.12*distance+p.lateral_cost*poses[:, 1]**2+.02*turning
        cost += p.switch_cost*np.minimum(1., np.linalg.norm(targets-self.target, axis=1))
        cost += p.uncertainty_cost*np.maximum(0.,p.margin_m-minimum)**2
        feasible = (nominal >= p.margin_m)&np.isfinite(cost)
        if feasible.any(): selected = int(np.argmin(np.where(feasible, cost, np.inf)))
        else:
            selected = int(np.argmax(nominal)); self.no_feasible += 1
        old_mode = self.mode
        self.target, self.speed = targets[selected].copy(), float(speeds[selected])
        self.mode = 0 if self.speed == 0 else 5 if self.speed < 0 else 1 if abs(self.target[1]) < .2 else 2 if self.target[1] > 0 else 3
        self.switches += int(self.plans > 0 and self.mode != old_mode)
        self.plans += 1
        self.path = np.asarray(paths)[:, selected]
        self.last = dict(mode=self.mode, feasible=int(feasible.sum()),
            predicted_clearance=float(minimum[selected]), nominal_clearance=float(nominal[selected]), candidate_count=n, plans=self.plans,
            no_feasible=self.no_feasible, switches=self.switches)

    def command(self, pose, twist, variance, tracks, step):
        if self.terminal or self.terminal_ready(pose, twist):
            command = self.terminal_command(pose, twist, variance, tracks, step)
            if command is not None: return command
        if step % self.p.replan_steps == 0 or not self.last:
            self.plan(pose, twist, variance, tracks, step)
        turn = self.steering.command(pose, self.target, self.speed != 0)
        delta = self.target-pose[:2]
        angle = float(np.arctan2(delta[1], delta[0]))
        speed = min(self.speed, float(np.linalg.norm(delta)))*max(0., np.cos(wrap(angle-pose[2])))
        self.last.update(mode=self.mode, planned_speed_mps=speed)
        return np.array([speed, turn])

    def budget(self):
        return dict(parameters=asdict(self.p), candidates=25,
            prediction_steps=round(self.p.horizon_s/self.p.prediction_step_s),
            steering=self.steering.budget(), plans=self.plans)
