"""Continuous moving-obstacle extension; original robot, camera and action interface."""
import copy
import numpy as np
from research.flynav_v03.world import World, ACTIONS

CATEGORIES = ['static', 'approach', 'crossing', 'overtake', 'smooth', 'multiple']


def make_dynamic_scene(seed, config, category, difficulty='medium'):
    """Seeded latent geometry and bounded motion commands, without outcome filtering."""
    rng = np.random.default_rng(seed)
    ratio = {'easy': (.2, .4), 'medium': (.4, .7), 'hard': (.7, 1.), 'extreme': (1.05, 1.25)}[difficulty]
    n = int(rng.integers(2, 5)) + (category == 'multiple')
    pos = np.column_stack([rng.uniform(1.5, 4.0, n), rng.uniform(-1.35, 1.35, n)])
    radii = rng.uniform(.16, .26, n)
    speed = np.zeros(n); angles = np.zeros(n); amplitude = np.zeros(n); frequency = np.zeros(n)
    direction = int(rng.choice([-1, 1])); difficult_negative = bool(rng.random() < .3)
    v = float(rng.uniform(*ratio) * config['max_speed'])
    pos[0] = [rng.uniform(2., 3.4), rng.uniform(-.2, .2)]
    if category == 'approach':
        speed[0] = v; angles[0] = np.pi + rng.uniform(-.3, .3)
        if difficult_negative: pos[0, 1] = direction * rng.uniform(.7, 1.0)
    elif category in ('crossing', 'smooth', 'multiple'):
        # Arrival at robot's nominal route is varied, rather than guaranteed contact.
        t_cross = pos[0, 0] / (.7 * .85) + rng.uniform(-1.4, 1.4)
        pos[0, 1] = -direction * min(1.8, max(.55, v * t_cross))
        if difficult_negative: direction *= -1
        speed[0] = v; angles[0] = direction * rng.uniform(1.15, 1.95)
        if category == 'smooth': amplitude[0] = .65; frequency[0] = rng.uniform(.45, .8)
        if category == 'multiple':
            speed[1] = rng.uniform(*ratio) * config['max_speed']
            pos[1] = [rng.uniform(2.5, 3.9), direction * rng.uniform(.8, 1.5)]
            angles[1] = -direction * rng.uniform(1.2, 1.9)
            amplitude[1] = .3; frequency[1] = .5
    elif category == 'overtake':
        speed[0] = v; angles[0] = rng.uniform(-.12, .12)
        pos[0, 0] = rng.uniform(.85, 1.4)
        if difficult_negative: pos[0, 1] = direction * rng.uniform(.65, .95)
    phase = rng.uniform(0, 2*np.pi, n)
    modulation = (amplitude > 0).astype(float)*.15
    initial_angle = angles + amplitude * np.sin(phase)
    initial_speed = speed*(1-modulation+modulation*np.sin(phase))
    velocity = np.column_stack([np.cos(initial_angle), np.sin(initial_angle)]) * initial_speed[:, None]
    return dict(seed=int(seed), category=category, difficulty=difficulty, positions=pos.tolist(),
        velocity=velocity.tolist(), radii=radii.tolist(), phase=rng.uniform(0, 2*np.pi, (n, 3)).tolist(),
        goal=[config['goal_distance'], float(rng.uniform(-.35, .35))],
        motion=dict(speed=speed.tolist(), angle=angles.tolist(), amplitude=amplitude.tolist(),
            frequency=frequency.tolist(), phase=phase.tolist(), speed_modulation=modulation.tolist(), acceleration_limit=.7, yaw_limit=1.2),
        difficult_negative=difficult_negative, process_seed=int(seed), collision_substeps=5)


class DynamicWorld(World):
    """Unbounded plane as before; no obstacle yields, teleports or contact-triggered braking."""
    def __init__(self, scene, config, condition='clean'):
        super().__init__(scene, config, condition)
        self.command = copy.deepcopy(scene['motion'])
        if condition == 'speed_ood':
            self.command['speed'] = (np.asarray(self.command['speed']) * 1.6).tolist()
            self.velocities *= 1.6
        elif condition == 'direction_ood':
            self.command['angle'] = (np.asarray(self.command['angle']) + .65).tolist()
            c, s = np.cos(.65), np.sin(.65)
            self.velocities = self.velocities @ np.array([[c, s], [-s, c]])
        elif condition == 'turn_ood':
            self.command['amplitude'] = (np.asarray(self.command['amplitude']) + (np.asarray(self.command['speed']) > 0)*.8).tolist()
            self.command['frequency'] = (np.asarray(self.command['frequency']) + .7).tolist()
        if condition == 'density_ood':
            self.obstacles = np.concatenate([self.obstacles, self.obstacles + [1., .7]])
            self.velocities = np.tile(self.velocities, (2, 1)); self.radii = np.tile(self.radii, 2)
            for k in ['speed', 'angle', 'amplitude', 'frequency', 'phase', 'speed_modulation']: self.command[k] *= 2
            self.scene = dict(scene, phase=scene['phase']*2)

    def obstacle_increment(self, dt):
        m = self.command
        desired_angle = np.asarray(m['angle']) + np.asarray(m['amplitude']) * np.sin(np.asarray(m['frequency'])*(self.time+self._subtime)+np.asarray(m['phase']))
        current_angle = np.arctan2(self.velocities[:, 1], self.velocities[:, 0])
        delta = np.arctan2(np.sin(desired_angle-current_angle), np.cos(desired_angle-current_angle))
        angle = current_angle + np.clip(delta, -m['yaw_limit']*dt, m['yaw_limit']*dt)
        modulation=np.asarray(m['speed_modulation'])
        speed=np.asarray(m['speed'])*(1-modulation+modulation*np.sin(np.asarray(m['frequency'])*(self.time+self._subtime)+np.asarray(m['phase'])))
        desired = speed[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
        dv = desired-self.velocities
        dv *= np.minimum(1., m['acceleration_limit']*dt/np.maximum(np.linalg.norm(dv, axis=1), 1e-12))[:, None]
        next_velocity = self.velocities+dv
        displacement = (self.velocities+next_velocity)*(.5*dt)
        self.velocities = next_velocity
        return displacement

    def step(self, action):
        requested = ACTIONS[int(action)].astype(float); command = self.pending.copy(); self.pending = requested.copy()
        before = self.position.copy(); collided = False; minimum = float('inf'); dt = self.cfg['dt']/5
        for sub in range(5):
            self._subtime = sub*dt
            self.motion += np.clip(command-self.motion, -dt*np.array([self.cfg['linear_acceleration'], self.cfg['angular_acceleration']]), dt*np.array([self.cfg['linear_acceleration'], self.cfg['angular_acceleration']]))
            self.heading += self.motion[1]*dt
            displacement = self.motion[0]*dt*np.array([np.cos(self.heading), np.sin(self.heading)])
            obs_displacement = self.obstacle_increment(dt)
            relative = self.obstacles-self.position; relative_step = obs_displacement-displacement
            u = np.clip(-np.sum(relative*relative_step, axis=1)/np.maximum(np.sum(relative_step**2, axis=1), 1e-12), 0, 1)
            gap = np.linalg.norm(relative+u[:, None]*relative_step, axis=1)-self.radii-self.cfg['robot_radius']
            minimum = min(minimum, float(gap.min())); collided |= bool(np.any(gap <= 0))
            self.position += displacement; self.obstacles += obs_displacement; self.path += np.linalg.norm(displacement)
        self.time += self.cfg['dt']; self.steps += 1
        success = np.linalg.norm(self.goal-self.position) < self.cfg['goal_tolerance'] and not collided
        return dict(collision=collided, success=success, requested=requested.tolist(), executed=command.tolist(),
            measured=self.motion.tolist(), intervention=False, displacement=float(np.linalg.norm(self.position-before)), minimum_swept_gap=minimum)

    def teacher(self, diagnostics=False):
        """Velocity-predictive sampled planner with legal wait/turn-to-forward sequences."""
        first = np.tile(np.arange(9), 3); second = first.copy()
        second[9:18] = 0
        bearing = np.arctan2(*(self.goal-self.position)[::-1])-self.heading
        bearing = np.arctan2(np.sin(bearing), np.cos(bearing))
        second[18:] = 1 if bearing > .2 else (2 if bearing < -.2 else 0)
        n = len(first); pos = np.tile(self.position, (n, 1)); heading = np.full(n, self.heading)
        motion = np.tile(self.motion, (n, 1)); clearance = np.full(n, 10.); reached = np.zeros(n, bool)
        dt = .05; horizon = 2.8
        for j in range(round(horizon/dt)):
            t = (j+1)*dt
            a = np.where(j*dt < .9, first, second)
            command = np.tile(self.pending, (n, 1)) if j < 2 else ACTIONS[a]
            # Two .05 steps approximate original five .02 substeps, preserving the .1 queue.
            motion += np.clip(command-motion, -dt*np.array([self.cfg['linear_acceleration'], self.cfg['angular_acceleration']]), dt*np.array([self.cfg['linear_acceleration'], self.cfg['angular_acceleration']]))
            active = ~reached; motion[reached] = 0
            heading += motion[:, 1]*dt
            next_pos = pos + motion[:, 0, None]*dt*np.column_stack([np.cos(heading), np.sin(heading)])
            obs0 = self.obstacles+self.velocities*(t-dt); obs_step = self.velocities*dt
            relative = obs0[None]-pos[:, None]; relative_step = obs_step[None]-(next_pos-pos)[:, None]
            u = np.clip(-np.sum(relative*relative_step, axis=-1)/np.maximum(np.sum(relative_step**2, axis=-1), 1e-12), 0, 1)
            gap = np.linalg.norm(relative+u[..., None]*relative_step, axis=-1)-self.radii-self.cfg['robot_radius']
            # Uncertainty margin is zero for static objects and grows for moving objects.
            gap -= np.minimum(.06, .008*t*t)*(np.linalg.norm(self.velocities, axis=1)>0)
            clearance = np.where(active, np.minimum(clearance, gap.min(1)), clearance)
            pos = next_pos; reached |= np.linalg.norm(pos-self.goal, axis=1) < self.cfg['goal_tolerance']
        distance = np.linalg.norm(pos-self.goal, axis=1)
        angle = np.arctan2(self.goal[1]-pos[:, 1], self.goal[0]-pos[:, 0])-heading
        cost = distance+.35*(1-np.cos(angle))+.035*np.abs(ACTIONS[first, 1])+.12*(ACTIONS[first, 0]<=0)
        cost = np.where(reached, -2., cost)
        cost += 2*np.maximum(.22-clearance, 0)+1000*(clearance < .015)
        selected = int(np.argmin(cost)); action = int(first[selected])
        if diagnostics: return action, dict(predicted_min_gap=float(clearance[selected]), predicted_goal_distance=float(distance[selected]), candidate=int(selected), horizon_s=horizon)
        return action
