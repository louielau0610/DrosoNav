"""Learn how identity-bearing cues map onto a persistent heading state.

PlasticHeadingRing implements the rate circuit and inhibitory local ER->EPG
rule in Basnak et al. (2025), DOI 10.1038/s41593-024-01823-z, Methods; checked
against the authors' ra_network.py and notebooks (Zenodo 13270653).
It is a reduced physiology-motivated circuit, NOT MaleCNS measured wiring.

Robot-specific choices: uniform uninformative synapses, known launch heading,
per-observed-identity banks, noiseless internal rate units, population-vector
readout and physical-second learning. Inactive-bank retention is an explicit
engineering intervention. All external noise comes through the shared sensor.
"""
from dataclasses import dataclass, asdict
import numpy as np

from common.go2w.navigation import wrap
from common.go2w.landmark_sensing import BearingHistory


@dataclass
class RingMappingParameters:
    units: int = 32
    tau: float = .05
    self_excitation: float = -8.93
    neighbor_excitation: float = 5.19
    global_inhibition: float = .11
    velocity_scale: float = 3.64
    substep: float = .0025
    learning_rate: float = .34
    maximum_weight: float = 1/17
    cue_amplitude: float = 2.124
    cue_width: float = .8
    initial_weight_norm: float = 1.5


class PlasticHeadingRing:
    def __init__(self, retain_inactive=False, parameters=None, initial_heading=0.):
        self.p = parameters or RingMappingParameters()
        self.retain_inactive = retain_inactive
        self.history = BearingHistory()
        self.angles = np.arange(self.p.units)*2*np.pi/self.p.units
        self.basis = np.exp(1j*self.angles)
        self.activity = np.maximum(0., np.cos(self.angles-initial_heading))
        self.weights = {}
        self.heading = float(initial_heading)
        self.learn = True
        self.kappa = np.log(.5)/(np.cos(self.p.cue_width/2)-1)
        # Numerical attractor settling; no observations, actions or learning.
        for _ in range(round(2./self.p.substep)):
            self._activity_step(0., {}, self.p.substep)
        self._readout()

    def _population(self, phase):
        return self.p.cue_amplitude*np.exp(self.kappa*(np.cos(self.angles-phase)-1))

    def _activity_step(self, velocity, sensory, dt):
        p, r = self.p, self.activity
        left, right = np.roll(r, 1), np.roll(r, -1)
        # Author-code convention: J_even - (v/v_rel)*J_odd. Positive measured
        # velocity moves the bump towards increasing angle indices.
        drive = (p.self_excitation*r+p.neighbor_excitation*(left+right)
                 + velocity/p.velocity_scale*(left-right)/2
                 - p.global_inhibition*r.sum()+1.)
        for identity, g in sensory.items():
            drive -= self.weights[identity]@g
        self.activity = r + dt/p.tau*(np.maximum(drive, 0.)-r)

    def _plasticity_step(self, velocity, sensory, dt):
        if not self.learn:
            return
        p = self.p
        for identity, weights in self.weights.items():
            if self.retain_inactive and identity not in sensory:
                continue
            g = sensory.get(identity, np.zeros(p.units))
            # Author discrete rule: 5e-5*|v|*f*(1-g-17W) per 2.5 ms.
            # Equivalent rate: .34*|v|*f*((1-g)/17-W) per second.
            target = p.maximum_weight*(1.-g)
            weights += dt*p.learning_rate*abs(velocity)*self.activity[:, None]*(target[None, :]-weights)
            np.maximum(weights, 0., out=weights)

    def _readout(self):
        vector = self.activity@self.basis
        self.heading = float(np.angle(vector))
        self.concentration = float(abs(vector)/max(self.activity.sum(), 1e-12))

    def update(self, gyro, packets, step):
        phases, fresh, age, dt, velocity = self.history.update(gyro, packets, step)
        for identity in phases:
            if identity not in self.weights:
                # A constant matrix contains no preferred cue->heading map.
                self.weights[identity] = np.full((self.p.units, self.p.units), self.p.initial_weight_norm/self.p.units)
        count = max(1, round(dt/self.p.substep))
        h = dt/count
        for index in range(count):
            # Back-transport current observations inside this numerical update;
            # all packets have already arrived, so no future sample is used.
            sensory = {identity: self._population(phase-(dt-(index+.5)*h)*velocity)
                       for identity, phase in phases.items()}
            self._activity_step(velocity, sensory, h)
            self._plasticity_step(velocity, sensory, h)
        self._readout()
        return dict(heading=self.heading, yaw_rate=float(gyro), bias=0.,
                    concentration=self.concentration, visible=len(phases),
                    activity=self.activity.copy())

    def predict_from_cue(self, identity, phase):
        """Diagnostic preferred heading, from learned synapses alone."""
        inhibition = self.weights[identity]@self._population(phase)
        disinhibition = inhibition.max()-inhibition
        vector = disinhibition@self.basis
        strength = float(abs(vector))
        return (float(np.angle(vector)) if strength > 1e-12 else None), strength

    def budget(self):
        size = sum(w.size for w in self.weights.values())
        return dict(active_rates=self.p.units, learned_scalars=size if self.learn else 0,
                    fixed_mapping_scalars=0 if self.learn else size,
                    memory_banks=len(self.weights), allocated_numeric_bytes=self.activity.nbytes+self.angles.nbytes
                    +self.basis.nbytes+sum(w.nbytes for w in self.weights.values()),
                    parameters=asdict(self.p), scope='Estimator arrays, excluding shared history, Python containers and policy.')


@dataclass
class MappingEKFParameters:
    initial_heading_std: float = .01
    heading_variance_rate: float = .00002
    bias_variance_rate: float = .000001
    offset_variance_rate: float = .00002
    bearing_variance: float = .015**2


class LandmarkMappingEKF:
    """Ordinary augmented EKF: heading, gyro bias, unknown cue azimuths.

    Measurement: minus bearing = heading - cue azimuth. New landmarks are
    augmented with the correct cross-covariance, not a second absolute heading
    anchor. Cue azimuth random walk allows slow finite-distance parallax.
    Unseen means are retained. There is no supplied map azimuth or cause label.
    """
    def __init__(self, parameters=None, initial_heading=0.):
        self.p = parameters or MappingEKFParameters()
        self.x = np.array([initial_heading, 0.])
        self.covariance = np.diag([self.p.initial_heading_std**2, .02**2])
        self.indices = {}
        self.history = BearingHistory()
        self.heading = float(initial_heading)

    def update(self, gyro, packets, step):
        phases, fresh, age, dt, velocity = self.history.update(gyro, packets, step, self.x[1])
        self.x[0] = wrap(self.x[0]+dt*velocity)
        n = len(self.x)
        f = np.eye(n); f[0, 1] = -dt
        q = np.full(n, self.p.offset_variance_rate)
        q[:2] = self.p.heading_variance_rate, self.p.bias_variance_rate
        self.covariance = f@self.covariance@f.T+np.diag(q*dt)
        if fresh:
            for identity, phase in phases.items():
                if identity not in self.indices:
                    j = len(self.x)
                    self.indices[identity] = j
                    self.x = np.r_[self.x, wrap(self.x[0]-phase)]
                    old = self.covariance
                    # Delayed measurement phase transport depends on bias.
                    h = np.zeros(j); h[0] = 1.; h[1] = age
                    cross = old@h
                    self.covariance = np.block([[old, cross[:, None]],
                        [cross[None, :], np.array([[h@cross+self.p.bearing_variance]])]])
                    continue
                j = self.indices[identity]
                h = np.zeros(len(self.x)); h[0] = 1.; h[1] = age; h[j] = -1.
                error = wrap(phase-(self.x[0]-self.x[j]))
                p = self.covariance
                gain = p@h/(h@p@h+self.p.bearing_variance)
                self.x += gain*error
                self.x[0] = wrap(self.x[0]); self.x[2:] = wrap(self.x[2:])
                # Joseph update keeps the joint covariance meaningful.
                a = np.eye(len(self.x))-np.outer(gain, h)
                self.covariance = a@p@a.T+self.p.bearing_variance*np.outer(gain, gain)
        self.heading = float(self.x[0])
        return dict(heading=self.heading, yaw_rate=float(gyro-self.x[1]), bias=float(self.x[1]),
                    concentration=None, visible=len(phases), activity=np.empty(0))

    def correct_heading(self, heading, variance, transport_age=0.):
        """Shared course constraint, including its gyro-bias correlation."""
        h = np.zeros(len(self.x)); h[0] = 1.; h[1] = transport_age
        prior = self.covariance
        gain = prior@h/(h@prior@h+variance)
        self.x += gain*wrap(heading-self.x[0])
        self.x[0] = wrap(self.x[0]); self.x[2:] = wrap(self.x[2:])
        a = np.eye(len(self.x))-np.outer(gain, h)
        self.covariance = a@prior@a.T+variance*np.outer(gain, gain)
        self.heading = float(self.x[0])

    def predict_from_cue(self, identity, phase):
        return float(wrap(phase+self.x[self.indices[identity]])), 1.

    def budget(self):
        return dict(active_means=len(self.x), covariance_scalars=self.covariance.size,
                    learned_scalars=len(self.indices), memory_banks=len(self.indices),
                    allocated_numeric_bytes=self.x.nbytes+self.covariance.nbytes,
                    parameters=asdict(self.p), scope='Estimator arrays, excluding shared history, Python containers and policy.')


METHODS = ('mapping_ekf', 'plastic_ring', 'retained_ring')


class GyroHeading:
    """No learned mapping: shared launch orientation plus gyro integration."""
    def __init__(self):
        self.heading = 0.
        self.history = BearingHistory()
        self.weights = {}  # Empty diagnostic mapping-bank interface.

    def update(self, gyro, packets, step):
        phases, fresh, age, dt, velocity = self.history.update(gyro, packets, step)
        self.heading = float(wrap(self.heading+velocity*dt))
        return dict(heading=self.heading, yaw_rate=float(gyro), bias=0., concentration=None,
                    visible=len(phases), activity=np.empty(0))

    def budget(self):
        return dict(active_means=1, learned_scalars=0, memory_banks=0, allocated_numeric_bytes=8,
                    parameters={}, scope='One heading scalar, excluding shared history and Python containers.')


def make_mapper(method, parameters=None):
    if method == 'gyro_only':
        return GyroHeading()
    if method == 'mapping_ekf':
        return LandmarkMappingEKF(MappingEKFParameters(**(parameters or {})))
    if method == 'ring_static':
        model = PlasticHeadingRing(parameters=RingMappingParameters(**(parameters or {})))
        model.learn = False
        return model
    if method in METHODS[1:]:
        return PlasticHeadingRing(method == 'retained_ring', RingMappingParameters(**(parameters or {})))
    raise ValueError(method)
