"""Minimal differential-drive simulator; geometric oracle is teacher/evaluator only."""
import numpy as np
from research.flynav_v01.collision_scenes import contact_time

# Positive angular velocity turns left; camera x increases to the right.
ACTIONS = np.array([[.7,0],[.55,.6],[.55,-.6],[.3,1.2],[.3,-1.2],
                    [0,1.2],[0,-1.2],[0,0],[-.2,0]],dtype=np.float32)


def make_scene(seed, config):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2,5))
    positions = np.column_stack([rng.uniform(1.2,4.1,n),rng.uniform(-1.1,1.1,n)])
    # One path-intersecting obstacle; additional obstacles may be lateral.
    positions[0,1] = rng.uniform(-.35,.35)
    velocity = np.zeros((n,2))
    if seed%3==0:
        velocity[0,1] = rng.choice([-1,1])*.12
    return dict(seed=int(seed), positions=positions.tolist(), velocity=velocity.tolist(),
                radii=rng.uniform(.16,.30,n).tolist(), phase=rng.uniform(0,6.28,(n,3)).tolist(),
                goal=[config['goal_distance'],float(rng.uniform(-.5,.5))])


class World:
    def __init__(self, scene, config, condition='clean'):
        self.scene, self.cfg, self.condition = scene, config, condition
        self.position = np.zeros(2)
        self.heading = 0.
        self.motion = np.zeros(2)
        self.pending = np.zeros(2)
        self.time, self.steps, self.path = 0., 0, 0.
        self.obstacles = np.array(scene['positions'],float)
        self.velocities = np.array(scene['velocity'],float)*(2 if condition=='fast' else 1)
        self.radii = np.array(scene['radii'])
        self.goal = np.array(scene['goal'])
        self.initial_distance = np.linalg.norm(self.goal)
        self.rng = np.random.default_rng(scene['seed']+900000)
        yy,xx = np.mgrid[:128,:128]
        self.rays = np.stack([(xx-63.5)/64,(yy-63.5)/64,np.ones((128,128))],-1)
        self.rays /= np.linalg.norm(self.rays,axis=-1,keepdims=True)
        self.previous_image = None

    def context(self):
        d = self.goal-self.position
        a = np.arctan2(d[1],d[0])-self.heading
        return np.array([np.cos(a),np.sin(a),min(np.linalg.norm(d)/5,2),self.motion[0]/.7],np.float32)

    def render(self):
        """Pinhole sphere surfaces in world coordinates; no depth is returned."""
        c,s = np.cos(self.heading),np.sin(self.heading)
        forward,right = np.array([c,s]),np.array([s,-c])
        rays = self.rays
        world_dir = rays[...,2,None]*forward + rays[...,0,None]*right
        # Textured distant surrounding wall, visible during rotation/translation.
        bg = self.position + 8*world_dir
        image = .55+.10*np.sin(5*bg[...,0])*np.cos(5*rays[...,1]*8+bg[...,1])
        depth = np.full((128,128),8.)
        if self.condition=='low_texture':
            image[:] = .55
        for p,r,ph in zip(self.obstacles,self.radii,self.scene['phase']):
            relative = p-self.position
            center = np.array([relative@right,0,relative@forward])
            dot = rays@center
            disc = dot*dot - (center@center-r*r)
            dist = dot-np.sqrt(np.maximum(disc,0))
            hit = (disc>=0)&(dist>0)&(dist<depth)
            local = (rays*dist[...,None]-center)/r
            texture = .35+.13*np.sin(5*local[...,0]+ph[0])*np.cos(5*local[...,1]+ph[1])+.06*np.sin(7*local[...,2]+ph[2])
            if self.condition=='low_texture':
                texture[:] = .35
            image[hit],depth[hit] = texture[hit],dist[hit]
        valid = np.ones((128,128),bool)
        if self.condition=='noise':
            image += self.rng.normal(0,.03,image.shape)
        if self.condition=='occlusion':
            image[40:88,48:72] = .5
            valid[40:88,48:72] = False
        if self.condition=='frame_drop' and self.steps%5==2:
            valid[:] = False
            if self.previous_image is not None:
                image = self.previous_image.copy()
        image = np.clip(image,0,1)
        self.previous_image = image.copy()
        return image,valid

    def collision_horizon(self, horizon=2.):
        velocity = self.motion[0]*np.array([np.cos(self.heading),np.sin(self.heading)])
        times = [contact_time(p-self.position,v-velocity,r+self.cfg['robot_radius'],horizon)
                 for p,v,r in zip(self.obstacles,self.velocities,self.radii)]
        index = int(np.argmin(times))
        d = self.obstacles[index]-self.position
        a = np.arctan2(d[1],d[0])-self.heading
        return float(times[index]), np.array([np.cos(a),np.sin(a)],np.float32)

    def step(self, action):
        requested = ACTIONS[int(action)].astype(float)
        command = self.pending.copy()
        self.pending = requested.copy()
        before = self.position.copy()
        collided = False
        dt = self.cfg['dt']/5
        for _ in range(5):
            self.motion += np.clip(command-self.motion,
                -dt*np.array([self.cfg['linear_acceleration'],self.cfg['angular_acceleration']]),
                 dt*np.array([self.cfg['linear_acceleration'],self.cfg['angular_acceleration']]))
            self.heading += self.motion[1]*dt
            displacement = self.motion[0]*dt*np.array([np.cos(self.heading),np.sin(self.heading)])
            relative = self.obstacles-self.position
            relative_step = self.velocities*dt-displacement
            length = np.sum(relative_step**2,axis=1)
            u = np.clip(-np.sum(relative*relative_step,axis=1)/np.maximum(length,1e-12),0,1)
            separation = np.linalg.norm(relative+u[:,None]*relative_step,axis=1)
            collided |= bool(np.any(separation <= self.radii+self.cfg['robot_radius']))
            self.position += displacement
            self.obstacles += self.velocities*dt
            self.path += np.linalg.norm(displacement)
        self.time += self.cfg['dt']; self.steps += 1
        success = np.linalg.norm(self.goal-self.position)<self.cfg['goal_tolerance'] and not collided
        return dict(collision=collided, success=success, requested=requested.tolist(),
                    executed=command.tolist(), measured=self.motion.tolist(),
                    intervention=False, displacement=float(np.linalg.norm(self.position-before)))

    def teacher(self):
        """Finite-horizon full-state local planner; not an equal-information baseline."""
        n = len(ACTIONS)
        pos = np.repeat(self.position[None],n,axis=0)
        heading = np.full(n,self.heading)
        motion = np.repeat(self.motion[None],n,axis=0)
        clearance = np.full(n,10.)
        reached=np.zeros(n,bool)
        dt = .1
        for step in range(24):
            command = np.repeat(self.pending[None],n,axis=0) if step==0 else ACTIONS
            motion += np.clip(command-motion,[-.15,-.3],[.15,.3])
            active=~reached
            motion[reached]=0
            heading += motion[:,1]*dt
            pos += motion[:,0,None]*dt*np.column_stack([np.cos(heading),np.sin(heading)])
            reached|=np.linalg.norm(pos-self.goal,axis=1)<self.cfg['goal_tolerance']
            objects = self.obstacles+self.velocities*(step+1)*dt
            gap = np.linalg.norm(pos[:,None]-objects[None],axis=-1)-self.radii-self.cfg['robot_radius']
            clearance=np.where(active,np.minimum(clearance,gap.min(1)),clearance)
        distance=np.linalg.norm(pos-self.goal,axis=1)
        angle=np.arctan2(self.goal[1]-pos[:,1],self.goal[0]-pos[:,0])-heading
        cost=distance+.35*(1-np.cos(angle))+.035*np.abs(ACTIONS[:,1])
        cost=np.where(reached,-2.,cost)
        cost += 1.5*np.maximum(.35-clearance,0)+100*(clearance<.04)
        cost += .3*(ACTIONS[:,0]<=0)
        return int(np.argmin(cost))

