"""Heading memory and source reliability, upstream of the unchanged motor loop.

The rate ring is a reduced computational hypothesis, not a MaleCNS cell model.
All estimators receive the same gyro and timestamped landmark observations.
"""
from dataclasses import dataclass
import numpy as np

from common.go2w.navigation import DT, wrap


@dataclass
class HeadingParameters:
    correction_tau: float = .3
    process_variance: float = .02
    reliability_tau: float = 1.5
    cue_strength: float = 1.2


class HeadingState:
    methods = ('cue', 'gyro', 'complementary', 'kalman', 'adaptive', 'ring', 'ring_fixed', 'ring_no_memory')

    def __init__(self, method, parameters=None):
        if method not in self.methods: raise ValueError(method)
        self.method, self.p = method, parameters or HeadingParameters()
        self.heading = None
        self.initial_heading = None
        self.bias = 0.
        self.covariance = np.diag([.03**2, .02**2])
        self.variance = np.full(2, .03**2)
        self.weights = np.ones(2)
        self.angles = np.arange(32)*2*np.pi/32
        self.basis = np.exp(1j*self.angles)
        self.recurrence = np.cos(self.angles[:,None]-self.angles)
        self.activity = np.ones(32)/32
        self.gyro_integral = 0.
        self.integrals = {}
        self.concentration = 0.
        self.innovation = np.zeros(2)

    def update(self, gyro, packets, step):
        self.gyro_integral += gyro*DT
        self.integrals[step] = self.gyro_integral
        # A bounded timestamp buffer is enough for the declared 40 ms delay.
        self.integrals.pop(step-10, None)
        available = np.zeros(2, dtype=bool)
        cues = np.zeros(2)
        ages = np.zeros(2)
        for packet in packets:
            age = (step-packet['step'])*DT
            delta = self.gyro_integral-self.integrals[packet['step']]-age*self.bias
            for k in range(2):
                if packet['valid'][k]:
                    cues[k] = wrap(packet['yaw'][k]+delta)
                    available[k] = True; ages[k] = age
        if self.heading is None:
            if not available.any(): return None
            self.heading = float(np.angle(np.exp(1j*cues[available]).mean()))
            self.initial_heading = self.heading
            self.activity = self._population(self.heading)
        else:
            if self.method=='ring_no_memory':
                self.heading=self.initial_heading
                self.activity=self._population(self.initial_heading)
            self.heading = float(wrap(self.heading+DT*(gyro-self.bias))) if self.method!='cue' else self.heading
            if self.method.startswith('ring'):
                shift = DT*(gyro-self.bias)*32/(2*np.pi)
                integer = int(np.floor(shift)); fraction = shift-integer
                self.activity = ((1-fraction)*np.roll(self.activity,integer)+fraction*np.roll(self.activity,integer+1))
            if self.method in ('kalman','adaptive'):
                transition=np.array([[1.,-DT],[0.,1.]])
                self.covariance = transition@self.covariance@transition.T+np.diag([self.p.process_variance*DT, .00002*DT])
        self.innovation = wrap(cues-self.heading)
        if self.method in ('adaptive','ring','ring_no_memory'):
            # Source-specific prediction inconsistency, NOT an event classifier.
            # This engineering learning rule is shared by adaptive and ring.
            alpha=1-np.exp(-.04/self.p.reliability_tau)
            error2=np.clip(self.innovation**2,.03**2,.8**2)
            self.variance[available] += alpha*(error2[available]-self.variance[available])
        self.weights = .03**2/np.maximum(.03**2,self.variance)
        if self.method=='cue' and available.any():
            self.heading=float(np.angle(np.exp(1j*cues[available]).mean()))
        elif self.method=='complementary' and available.any():
            self.heading=float(wrap(self.heading+(1-np.exp(-.04/self.p.correction_tau))*np.mean(self.innovation[available])))
        elif self.method in ('kalman','adaptive'):
            for k in np.flatnonzero(available):
                h=np.array([1., ages[k]])
                variance=self.variance[k] if self.method=='adaptive' else .03**2
                gain=self.covariance@h/(h@self.covariance@h+variance)
                change=gain*wrap(cues[k]-self.heading)
                self.heading=float(wrap(self.heading+change[0])); self.bias=float(np.clip(self.bias+change[1],-.15,.15))
                self.covariance=(np.eye(2)-np.outer(gain,h))@self.covariance
        elif self.method.startswith('ring'):
            sensory=np.zeros(32)
            for k in np.flatnonzero(available):
                sensory += self.weights[k]*np.cos(self.angles-cues[k])
            # Recurrent directional excitation and divisive population
            # normalization retain a bump; gyro transports its position.
            field=4.*(self.recurrence@self.activity)+self.p.cue_strength*sensory
            target=np.exp(field-field.max()); target/=target.sum()
            self.activity+=(1-np.exp(-DT/.06))*(target-self.activity)
            vector=self.activity@self.basis
            self.concentration=float(abs(vector))
            if self.concentration>1e-8: self.heading=float(np.angle(vector))
        return dict(heading=self.heading, yaw_rate=float(gyro-self.bias), weights=self.weights.copy(),
                    variance=self.variance.copy(), bias=self.bias, concentration=self.concentration,
                    innovation=self.innovation.copy(), activity=self.activity.copy())

    def _population(self, heading):
        population=np.exp(4.*np.cos(self.angles-heading))
        return population/population.sum()
