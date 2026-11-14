"""Analytic delayed ego detections, geometric occlusion and causal motion tracks."""
from collections import deque
import numpy as np
from common.go2w.navigation import DT


def intersects(start, end, center, half_size):
    """Open line segment against an axis-aligned box in the task plane."""
    start, end, center, half = map(np.asarray, (start, end, center, half_size))
    d = end-start
    lo, hi = 0., 1.
    for k in range(2):
        if abs(d[k]) < 1e-12:
            if abs(start[k]-center[k]) > half[k]: return False
        else:
            a, b = sorted(((center[k]-half[k]-start[k])/d[k], (center[k]+half[k]-start[k])/d[k]))
            lo, hi = max(lo, a), min(hi, b)
    return hi > max(lo, .001) and lo < .999


class ObstacleDetections:
    def __init__(self, seed, noise=.025, period=5, delay=4, maximum_range=5.):
        self.rng = np.random.default_rng(seed+610031)
        self.noise, self.period, self.delay, self.maximum_range = noise, period, delay, maximum_range
        self.queue = deque()

    def sample(self, pose, centers, objects, walls, step):
        if step % self.period == 0:
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[c, s], [-s, c]])
            detections = []
            for j, obj in enumerate(objects):
                delta = centers[j]-pose[:2]
                relative = rotation@delta+self.rng.normal(0., self.noise, 2)
                blocked = any(intersects(pose[:2], centers[j], w['center'], w['half_size']) for w in walls)
                blocked |= any(k != j and intersects(pose[:2], centers[j], centers[k], o['half_size'])
                               for k, o in enumerate(objects))
                if np.linalg.norm(delta) <= self.maximum_range and not blocked:
                    detections.append(dict(identity=obj['name'], relative=relative,
                                           radius=float(np.linalg.norm(obj['half_size']))))
            self.queue.append(dict(step=step, detections=detections))
        frames = []
        while self.queue and self.queue[0]['step'] <= step-self.delay:
            frames.append(self.queue.popleft())
        return frames


class ObstacleTracks:
    """Six-state position/velocity/acceleration filters; missing objects propagate.

    Transform only with the saved estimated pose at acquisition. Future motion
    uses estimated acceleration and jerk covariance, never an event trajectory.
    """
    def __init__(self, jerk_std=.35, measurement_std=.025, maximum_age_s=1.2, maximum_speed_mps=1.2,
                 retain_occluded_occupancy=True):
        self.jerk_std, self.measurement_std = jerk_std, measurement_std
        self.maximum_age_s = maximum_age_s
        self.maximum_speed_mps = maximum_speed_mps
        self.retain_occluded_occupancy = retain_occluded_occupancy
        self.tracks = {}
        self.updates = 0

    def predict(self, track, dt):
        f = np.eye(6); f[:2, 2:4] = np.eye(2)*dt; f[:2, 4:] = np.eye(2)*dt**2/2
        f[2:4,4:] = np.eye(2)*dt
        q = np.array([[dt**5/20,dt**4/8,dt**3/6],
                      [dt**4/8,dt**3/3,dt**2/2],[dt**3/6,dt**2/2,dt]])
        return f@track['x'], f@track['p']@f.T+self.jerk_std**2*np.kron(q,np.eye(2))

    def update(self, frames, history):
        for frame in frames:
            stamp = frame['step']
            pose, _ = history[stamp]
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[c, -s], [s, c]])
            for detection in frame['detections']:
                delta = rotation@detection['relative']
                z = pose[:2]+delta
                # Tracks are conditional on the shared estimated navigation
                # frame. Its common yaw offset is not independent detector
                # noise on every frame; doing that destroys velocity evidence.
                noise = np.eye(2)*(self.measurement_std**2+.004**2)
                identity = detection['identity']
                if identity not in self.tracks or (stamp-self.tracks[identity]['step'])*DT > self.maximum_age_s:
                    covariance = np.zeros((6, 6)); covariance[:2, :2] = noise
                    covariance[2:4, 2:4] = np.eye(2)*.3**2
                    covariance[4:, 4:] = np.eye(2)*.6**2
                    self.tracks[identity] = dict(x=np.r_[z, 0., 0., 0., 0.], p=covariance,
                        step=stamp, radius=detection['radius'])
                else:
                    track = self.tracks[identity]
                    x, p = self.predict(track, (stamp-track['step'])*DT)
                    gain = np.linalg.solve(p[:2, :2]+noise, p[:2]).T
                    x += gain@(z-x[:2])
                    a = np.eye(6); a[:, :2] -= gain
                    track.update(x=x, p=a@p@a.T+gain@noise@gain.T, step=stamp)
                self.updates += 1

    def forecasts(self, step, times):
        result = []
        for identity, track in self.tracks.items():
            age=(step-track['step'])*DT
            if age > self.maximum_age_s:
                if not self.retain_occluded_occupancy:
                    # Historical comparison mode has the known occlusion gap.
                    continue
                # Motion confidence expires; physical existence does not. This
                # reachable disk uses a declared speed bound, not stale acceleration.
                elapsed=age+np.asarray(times,dtype=float)
                result.append(dict(identity=identity,centers=np.tile(track['x'][:2],(len(times),1)),
                    radius=track['radius']+2*np.sqrt(np.linalg.eigvalsh(track['p'][:2,:2])[-1])+
                           self.maximum_speed_mps*elapsed,
                    physical_radius=track['radius'],status='occluded',age_s=age))
                continue
            states, radii = [], []
            for t in times:
                state, covariance = self.predict(track, (step-track['step'])*DT+float(t))
                states.append(state[:2])
                radii.append(track['radius']+2*np.sqrt(np.linalg.eigvalsh(covariance[:2, :2])[-1]))
            result.append(dict(identity=identity, centers=np.asarray(states), radius=np.asarray(radii),
                               physical_radius=track['radius'],status='tracked',age_s=age))
        return result

    def damped_forecasts(self, step, times):
        """One-second acceleration decay with the matching covariance law.

        The decay time is the existing mean regularizer's time constant. Both
        mean and covariance now propagate the SAME tracked state; fitted-history
        means no longer borrow uncertainty from a different acceleration model.
        Lost tracks retain their declared bounded-speed occupancy disks.
        """
        result=self.forecasts(step,times)
        nodes,weights=np.polynomial.legendre.leggauss(8)
        for forecast in result:
            if forecast['status']=='occluded':continue
            track=self.tracks[forecast['identity']]
            t=np.asarray(times)+(step-track['step'])*DT;decay=np.exp(-t)
            scalar=np.tile(np.eye(3),(len(t),1,1))
            scalar[:,0,1]=t;scalar[:,0,2]=t-1.+decay
            scalar[:,1,2]=1.-decay;scalar[:,2,2]=decay
            f=np.kron(scalar,np.eye(2))
            u=.5*t[:,None]*(nodes+1.);d=np.exp(-u)
            impulse=np.stack([u-1.+d,1.-d,d],-1)
            q=.5*t[:,None,None]*np.einsum('tni,n,tnj->tij',impulse,weights,impulse)
            covariance=f@track['p']@f.transpose(0,2,1)+self.jerk_std**2*np.kron(q,np.eye(2))
            centers=np.einsum('tij,j->ti',f,track['x'])[:,:2]
            radii=track['radius']+2*np.sqrt(np.linalg.eigvalsh(covariance[:,:2,:2])[:,-1])
            forecast.update(centers=centers,radius=radii,model='damped_acceleration')
        return result

    def budget(self):
        return dict(model='constant acceleration', tracks=len(self.tracks), means=6*len(self.tracks),
                    covariance_scalars=36*len(self.tracks), updates=self.updates,maximum_age_s=self.maximum_age_s,
                    retain_occluded_occupancy=self.retain_occluded_occupancy,maximum_speed_mps=self.maximum_speed_mps)
