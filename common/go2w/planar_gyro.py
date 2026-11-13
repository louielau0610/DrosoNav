"""Tilt-compensated yaw rate from a declared simulated IMU tilt/gyro interface.

Only roll and pitch of imu_quat are used; its yaw is not given to navigation.
This assumes an attitude estimator for gravity direction, with independent
0.003 rad tilt noise. It is not a claim of hardware attitude validation.
"""
import numpy as np


def yaw_rate(body_gyro, roll, pitch):
    return float((np.sin(roll)*body_gyro[1]+np.cos(roll)*body_gyro[2])/np.cos(pitch))


class PlanarGyro:
    def __init__(self, seed, tilt_std=.003, gyro_std=.008):
        self.rng=np.random.default_rng(seed+920031)
        self.tilt_std,self.gyro_std=tilt_std,gyro_std
        self.last={}

    def sample(self, base, z_noise):
        w,x,y,z=base.data.sensor('imu_quat').data
        roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
        pitch=np.arcsin(np.clip(2*(w*y-z*x),-1.,1.))
        roll,pitch=np.array([roll,pitch])+self.rng.normal(0.,self.tilt_std,2)
        gyro=base.data.sensor('imu_gyro').data.copy()
        gyro[:2]+=self.rng.normal(0.,self.gyro_std,2);gyro[2]+=z_noise
        value=yaw_rate(gyro,roll,pitch)
        self.last=dict(roll=float(roll),pitch=float(pitch),body_gyro=gyro.tolist(),yaw_rate=value)
        return value
