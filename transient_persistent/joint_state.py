"""Ordinary delayed-observation EKF/IMM for motion and sensor biases.

Joint state: x, y, heading, forward speed, yaw rate, gyro bias, two cue biases.
The five-state motion core also runs independently without body-model scores.
Discrete body modes are calibrated response models, not biological modules.
The online API receives only timestamped sensors and previously applied commands.
"""
import numpy as np

from common.go2w.navigation import DT, wrap


def fit_response_models(rows):
    """Fit two scalar ARX responses from the six retained calibration traces.

    Offline calibration uses measured physical motion; this privilege is shared
    with the existing capability table. No online physical state is consumed.
    """
    models = []
    residuals = []
    for gain in sorted({r['efficiency'] for r in rows}):
        arrays = [np.load(r['source']) for r in rows if r['efficiency'] == gain]
        coefficients = []
        for axis in range(2):
            predictors = np.concatenate([np.column_stack([a['true_twist'][:-1, axis],
                a['command'][:-1, axis]]) for a in arrays])
            target = np.concatenate([a['true_twist'][1:, axis] for a in arrays])
            coefficients.append(np.linalg.lstsq(predictors, target, rcond=None)[0])
        coefficients = np.asarray(coefficients)
        errors = []
        for a in arrays:
            pose, twist, command = a['pose'], a['true_twist'], a['command']
            pred_xy = pose[:-1, :2]+DT*twist[:-1, :1]*np.column_stack([
                np.cos(pose[:-1, 2]), np.sin(pose[:-1, 2])])
            pred_twist = twist[:-1]*coefficients[:, 0]+command[:-1]*coefficients[:, 1]
            errors.append(np.column_stack([pose[1:, :2]-pred_xy,
                wrap(pose[1:, 2]-pose[:-1, 2]-DT*twist[:-1, 1]), twist[1:]-pred_twist]))
        errors = np.concatenate(errors)
        residuals.append(errors)
        models.append(dict(efficiency=gain, coefficients=coefficients.tolist(),
                           fit_rmse=np.sqrt(np.mean(errors**2, axis=0)).tolist()))
    # Shared noise avoids favoring a mode solely because it has larger fitted variance.
    floors = np.array([.001, .001, .002, .03, .10])**2
    process = np.maximum(floors, np.mean(np.concatenate(residuals)**2, axis=0))
    return dict(models=models, process_variance=process.tolist(), calibration_episodes=len(rows),
        fit_samples=sum(len(a) for a in residuals),
        scope='One-step linear response approximation. Not direct identification of torque, friction or maximum maneuverability.')


def mean_state(states, probabilities):
    value = probabilities @ states
    value[2] = wrap(states[0, 2]+probabilities @ wrap(states[:, 2]-states[0, 2]))
    return value


class JointMotionFilter:
    """One nominal EKF or three interacting body models with eight states each."""
    def __init__(self, library, multimodel=True, cue_variance_rate=.01,
                 gyro_variance_rate=.0002, transition_tau=2., kinematic=False):
        chosen = library['models'] if multimodel else [max(library['models'], key=lambda m: m['efficiency'])]
        self.gains = np.array([m['efficiency'] for m in chosen])
        self.coefficients = np.asarray([m['coefficients'] for m in chosen])
        if kinematic:
            self.coefficients[:] = [[1., 0.], [1., 0.]]
        self.process = np.diag([*library['process_variance'],
            gyro_variance_rate*DT, cue_variance_rate*DT, cue_variance_rate*DT])
        self.count = len(chosen)
        stay = np.exp(-DT/transition_tau)
        self.transition = stay*np.eye(self.count)+(1-stay)/self.count
        self.states = self.covariances = self.probabilities = None
        self.inputs, self.history = {}, {}

    def _snapshot(self):
        return self.states.copy(), self.covariances.copy(), self.probabilities.copy()

    def _predict(self, command):
        prior = self.probabilities @ self.transition
        mixed = self.probabilities[:, None]*self.transition/prior[None, :]
        states, covariances = [], []
        for j in range(self.count):
            x = mean_state(self.states, mixed[:, j])
            delta = self.states-x; delta[:, 2] = wrap(delta[:, 2])
            p = np.sum(mixed[:, j, None, None]*(self.covariances+delta[:, :, None]*delta[:, None, :]), axis=0)
            yaw, velocity, rate = x[2:5]
            c, s = np.cos(yaw), np.sin(yaw)
            f = np.eye(8)
            f[0, 2], f[0, 3] = -DT*velocity*s, DT*c
            f[1, 2], f[1, 3] = DT*velocity*c, DT*s
            f[2, 4] = DT
            f[3, 3], f[4, 4] = self.coefficients[j, :, 0]
            x[:2] += DT*velocity*np.array([c, s])
            x[2] = wrap(yaw+DT*rate)
            x[3:5] = self.coefficients[j, :, 0]*[velocity, rate]+self.coefficients[j, :, 1]*command
            states.append(x); covariances.append(f@p@f.T+self.process)
        self.states, self.covariances, self.probabilities = np.asarray(states), np.asarray(covariances), prior

    def _measure(self, values, h, variance, angular=()):
        logs = np.empty(self.count)
        noise = np.diag(variance)
        for j in range(self.count):
            x, p = self.states[j], self.covariances[j]
            error = values-h@x
            if angular: error[list(angular)] = wrap(error[list(angular)])
            residual_cov = h@p@h.T+noise
            gain = np.linalg.solve(residual_cov, h@p).T
            x += gain@error; x[2] = wrap(x[2])
            left = np.eye(8)-gain@h
            self.covariances[j] = left@p@left.T+gain@noise@gain.T
            logs[j] = -.5*(np.linalg.slogdet(residual_cov)[1]+error@np.linalg.solve(residual_cov, error))
        score = np.log(np.maximum(self.probabilities, 1e-300))+logs
        self.probabilities = np.exp(score-score.max()); self.probabilities /= self.probabilities.sum()

    def _gyro(self, value):
        h = np.zeros((1, 8)); h[0, [4, 5]] = 1.
        self._measure(np.array([value]), h, [.008**2])

    def _delayed(self, position, cues):
        values, rows, variances, angular = [], [], [], []
        for axis in range(2):
            h = np.zeros(8); h[axis] = 1.
            values.append(position[axis]); rows.append(h); variances.append(.002**2)
        for k in np.flatnonzero(cues['valid']):
            h = np.zeros(8); h[[2, 6+k]] = 1.
            angular.append(len(values)); values.append(cues['yaw'][k]); rows.append(h); variances.append(.03**2)
        self._measure(np.asarray(values), np.asarray(rows), variances, angular)

    def update(self, gyro, packet, previous_command, step):
        """packet = {step, position[2], yaw[2], valid[2]}, delayed by two ticks.

        Rewind to the timestamp, update once, then replay commands/gyros. Future
        observations are never read. Three snapshots suffice at this fixed delay.
        """
        self.inputs[step] = (np.asarray(previous_command).copy(), float(gyro))
        if self.states is None:
            if packet is None: return None
            stamp = packet['step']
            heading = np.angle(np.exp(1j*np.asarray(packet['yaw'])[packet['valid']]).mean())
            initial = np.r_[packet['position'], heading, 0., self.inputs[stamp][1], 0., 0., 0.]
            self.states = np.repeat(initial[None, :], self.count, axis=0)
            p = np.diag(np.array([.002, .002, .03, .1, .1, .02, .03, .03])**2)
            self.covariances = np.repeat(p[None, :, :], self.count, axis=0)
            self.probabilities = np.ones(self.count)/self.count
            self.history[stamp] = self._snapshot()
            # Initialization already used this first packet; do not count it twice.
            start = stamp+1
        elif packet is not None:
            stamp = packet['step']
            self.states, self.covariances, self.probabilities = (a.copy() for a in self.history[stamp])
            self._delayed(packet['position'], packet)
            self.history[stamp] = self._snapshot()
            start = stamp+1
        else:
            start = step
        for tick in range(start, step+1):
            command, measured_gyro = self.inputs[tick]
            self._predict(command); self._gyro(measured_gyro)
            self.history[tick] = self._snapshot()
        self.inputs = {k: v for k, v in self.inputs.items() if k >= step-2}
        self.history = {k: v for k, v in self.history.items() if k >= step-2}
        estimate = mean_state(self.states, self.probabilities)
        return dict(pose=estimate[:3].copy(), twist=estimate[3:5].copy(),
            bias=estimate[5:].copy(), probabilities=self.probabilities.copy(),
            efficiency=float(self.probabilities@self.gains),
            entropy=float(-np.sum(self.probabilities*np.log(np.maximum(self.probabilities, 1e-300)))))

    def capability(self, table):
        lookup = {r['efficiency']: r for r in table}
        return {key: float(self.probabilities@np.array([lookup[g][key] for g in self.gains]))
                for key in ('forward_mps', 'left_rps', 'right_rps', 'brake_mps2', 'delay_s')}


class MotionStateFilter:
    """Ordinary kinematic EKF + source inconsistency, without body-model scores.

    Five states: x, y, heading, forward speed and gyro bias. Cue errors modify
    observation variances instead of two unconstrained persistent cue biases.
    Only process variances and timestamped sensors are required. This is the
    complete perception calculation used by SeparatedMotionFilter below.
    """
    def __init__(self, process_variance, reliability_tau=.3):
        self.process = np.diag([*np.asarray(process_variance)[:4], .00002*DT])
        self.reliability_tau = reliability_tau
        self.x = self.p = None
        self.variance = np.ones(2)*.03**2
        self.inputs, self.history = {}, {}

    def _snapshot(self):
        return self.x.copy(), self.p.copy(), self.variance.copy()

    def _predict(self, gyro):
        yaw, velocity = self.x[2:4]; c, s = np.cos(yaw), np.sin(yaw)
        f = np.eye(5)
        f[0, 2], f[0, 3] = -DT*velocity*s, DT*c
        f[1, 2], f[1, 3] = DT*velocity*c, DT*s
        f[2, 4] = -DT
        self.x[:2] += DT*velocity*np.array([c, s])
        self.x[2] = wrap(yaw+DT*(gyro-self.x[4]))
        self.p = f@self.p@f.T+self.process

    def _correct(self, z, h, variance, angular=()):
        error = z-h@self.x
        if angular: error[list(angular)] = wrap(error[list(angular)])
        noise = np.diag(variance); s = h@self.p@h.T+noise
        gain = np.linalg.solve(s, h@self.p).T
        self.x += gain@error; self.x[2] = wrap(self.x[2])
        left = np.eye(5)-gain@h
        self.p = left@self.p@left.T+gain@noise@gain.T

    def _delayed(self, packet):
        h = np.zeros((2, 5)); h[:2, :2] = np.eye(2)
        self._correct(packet['position'], h, [.002**2, .002**2])
        valid = np.flatnonzero(packet['valid'])
        if len(valid):
            innovation = wrap(np.asarray(packet['yaw'])[valid]-self.x[2])
            self.variance[valid] += (1-np.exp(-.04/self.reliability_tau))*(
                np.clip(innovation**2, .03**2, .8**2)-self.variance[valid])
            h = np.zeros((len(valid), 5)); h[:, 2] = 1.
            self._correct(np.asarray(packet['yaw'])[valid], h, self.variance[valid], tuple(range(len(valid))))

    def update(self, gyro, packet, step):
        self.inputs[step] = float(gyro)
        if self.x is None:
            if packet is None: return None
            stamp = packet['step']
            yaw = np.angle(np.exp(1j*np.asarray(packet['yaw'])[packet['valid']]).mean())
            self.x = np.r_[packet['position'], yaw, 0., 0.]
            self.p = np.diag(np.array([.002, .002, .03, .1, .02])**2)
            self.history[stamp] = self._snapshot(); start = stamp+1
        elif packet is not None:
            stamp = packet['step']
            self.x, self.p, self.variance = (a.copy() for a in self.history[stamp])
            self._delayed(packet); self.history[stamp] = self._snapshot(); start = stamp+1
        else:
            start = step
        for tick in range(start, step+1):
            self._predict(.5*(self.inputs[tick-1]+self.inputs[tick]))
            self.history[tick] = self._snapshot()
        self.inputs = {k: v for k, v in self.inputs.items() if k >= step-2}
        self.history = {k: v for k, v in self.history.items() if k >= step-2}
        twist = np.array([self.x[3], gyro-self.x[4]])
        return dict(pose=self.x[:3].copy(), twist=twist,
                    bias=np.array([self.x[4], 0., 0.]), weights=.03**2/self.variance)


class SeparatedMotionFilter(MotionStateFilter):
    """Keep body scores for diagnostics or capability-conditioned planning.

    Scores never feed back into MotionStateFilter. An observer with nominal
    capability can use that smaller class with the same state/control outputs.
    """
    def __init__(self, library, reliability_tau=.3):
        super().__init__(library['process_variance'], reliability_tau)
        self.gains = np.array([m['efficiency'] for m in library['models']])
        self.coefficients = np.asarray([m['coefficients'] for m in library['models']])
        self.motion_noise = np.asarray(library['process_variance'])
        self.probabilities = np.ones(len(self.gains))/len(self.gains)
        self.transition = np.exp(-DT/2.)*np.eye(len(self.gains))+(1-np.exp(-DT/2.))/len(self.gains)
        self.previous_twist = None

    def update(self, gyro, packet, previous_command, step):
        estimated = super().update(gyro, packet, step)
        if estimated is None: return None
        twist = estimated['twist']
        prior = self.probabilities@self.transition
        if self.previous_twist is not None and np.max(np.abs(previous_command)) > .15:
            prediction = self.coefficients[:, :, 0]*self.previous_twist+self.coefficients[:, :, 1]*previous_command
            variance = self.motion_noise[3:5]+2*np.array([self.p[3, 3], self.p[4, 4]+.008**2])
            score = np.log(np.maximum(prior, 1e-300))-.5*np.sum((twist-prediction)**2/variance, axis=1)
            prior = np.exp(score-score.max()); prior /= prior.sum()
        self.probabilities = prior; self.previous_twist = twist
        estimated.update(probabilities=prior.copy(), efficiency=float(prior@self.gains),
            entropy=float(-np.sum(prior*np.log(np.maximum(prior, 1e-300)))))
        return estimated

    capability = JointMotionFilter.capability
