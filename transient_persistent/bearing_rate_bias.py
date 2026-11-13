"""Bias remains observable from bearing change while XY is stationary.

No absolute landmark azimuth or attitude yaw is needed. Actual yaw rotation
cancels between bearing change and gyro integral. Disjoint observation windows
avoid repeatedly treating the same measurements as independent evidence.
"""
import numpy as np
from common.go2w.navigation import DT


class BearingRateBias:
    def __init__(self, window_s=2., maximum_translation_m=.015, bearing_std=.015):
        self.window_s,self.maximum_translation_m,self.bearing_std=window_s,maximum_translation_m,bearing_std
        self.integral=0.;self.previous_gyro=0.;self.previous_step=None
        self.integrals={};self.samples={};self.last=dict(used=False)
        self.updates=0

    def update(self, estimator, gyro, packets, positions, step):
        if self.previous_step is not None:self.integral+=self.previous_gyro*(step-self.previous_step)*DT
        self.previous_step,self.previous_gyro=step,gyro
        self.integrals[step]=self.integral;self.integrals.pop(step-round((self.window_s+.5)/DT),None)
        self.last=dict(used=False)
        observations=[]
        for packet in packets:
            stamp=packet['step']
            if stamp not in self.integrals or stamp not in positions:continue
            position=positions[stamp][0][:2]
            for cue in packet['observations']:
                samples=self.samples.setdefault(cue['identity'],[])
                samples.append((stamp,position.copy(),self.integrals[stamp],cue['bearing']))
                while samples and np.linalg.norm(position-samples[0][1])>self.maximum_translation_m:samples.pop(0)
                if not samples or (stamp-samples[0][0])*DT<self.window_s:continue
                xy=np.array([s[1] for s in samples]);t=np.array([s[0]*DT for s in samples]);t-=t.mean()
                if np.max(np.linalg.norm(xy-xy.mean(0),axis=1))<=self.maximum_translation_m:
                    value=np.array([s[2] for s in samples])+np.unwrap([s[3] for s in samples])
                    bias=float(t@(value-value.mean())/(t@t))
                    variance=self.bearing_std**2/(t@t)+(.002+self.maximum_translation_m/(3*self.window_s))**2
                    observations.append((bias,variance))
                samples[:]=[samples[-1]]
        if observations:
            # Common gyro and position errors do not average away with more tags.
            bias=float(np.median([o[0] for o in observations]));variance=max(o[1] for o in observations)
            estimator.correct_gyro_bias(bias,variance)
            self.updates+=1;self.last=dict(used=True,bias=bias,variance=variance)
        return self.last

    def budget(self):
        return dict(window_s=self.window_s,maximum_translation_m=self.maximum_translation_m,
            bearing_std=self.bearing_std,updates=self.updates,stored_samples=sum(map(len,self.samples.values())))
