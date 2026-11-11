"""Delayed IMU and encoder-only flat-ground contact/velocity estimation."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from common.sp.control import HIP, SIDE


@dataclass
class SensingParameters:
    imu_delay_steps: int = 2
    accelerometer_std: float = .08
    gyro_std: float = .008
    attitude_tau: float = .5
    velocity_tau: float = .08
    contact_height_scale: float = .012
    foot_radius: float = .022


def forward_kinematics(q):
    abduction, thigh, knee = np.asarray(q).T
    x = -.213*np.sin(thigh)-.002*np.cos(thigh+knee)-.213*np.sin(thigh+knee)
    down = -.213*np.cos(thigh)+.002*np.sin(thigh+knee)-.213*np.cos(thigh+knee)
    y = SIDE*.0955*np.cos(abduction)-down*np.sin(abduction)
    z = SIDE*.0955*np.sin(abduction)+down*np.cos(abduction)
    return HIP+np.stack([x,y,z],axis=1)


def foot_kinematics(q,dq):
    feet=forward_kinematics(q); jacobian=np.empty((4,3,3)); epsilon=1e-5
    for axis in range(3):
        offset=np.zeros((4,3)); offset[:,axis]=epsilon
        jacobian[:,:,axis]=(forward_kinematics(q+offset)-forward_kinematics(q-offset))/(2*epsilon)
    return feet,np.einsum('lij,lj->li',jacobian,dq)


class SharedSensing:
    """Only numeric encoder and IMU packets enter; no simulator state/contact.

    Contact is a kinematic proximity estimate on locally flat ground, not a
    force measurement. The relative ground height comes from the deepest feet.
    Specific force is gravity compensated using an estimated attitude.
    """
    def __init__(self,seed,parameters=None,dt=.01):
        self.p=parameters or SensingParameters(); self.dt=dt
        self.rng=np.random.default_rng(seed+290031)
        self.queue=deque(maxlen=self.p.imu_delay_steps+1)
        self.angles=np.zeros(2)
        self.velocity=np.zeros(3)
        self.phase_velocity=np.zeros(3)

    def update(self,q,dq,acc,gyro,phase):
        p=self.p
        self.queue.append((np.asarray(acc)+self.rng.normal(0,p.accelerometer_std,3),
                           np.asarray(gyro)+self.rng.normal(0,p.gyro_std,3)))
        acceleration,omega=self.queue[0]
        self.angles+=omega[:2]*self.dt
        gravity_angles=np.array([np.arctan2(acceleration[1],acceleration[2]),
                                np.arctan2(-acceleration[0],np.hypot(acceleration[1],acceleration[2]))])
        trust=np.exp(-((np.linalg.norm(acceleration)-9.81)/2.)**2)
        self.angles+=(1-np.exp(-self.dt/p.attitude_tau))*trust*(gravity_angles-self.angles)
        roll,pitch=self.angles
        gravity=np.array([-9.81*np.sin(pitch),9.81*np.sin(roll)*np.cos(pitch),9.81*np.cos(roll)*np.cos(pitch)])
        feet,foot_velocity=foot_kinematics(q,dq)
        vertical=np.array([-np.sin(pitch),np.sin(roll)*np.cos(pitch),np.cos(roll)*np.cos(pitch)])
        height=feet@vertical
        plane=np.mean(np.sort(height)[:2])
        contact=np.exp(-(np.maximum(height-plane,0.)/p.contact_height_scale)**2)
        # Estimate translation from candidate stationary feet; downweight slip.
        joint_omega=np.column_stack([dq[:,0],np.cos(q[:,0])*(dq[:,1]+dq[:,2]),
                                    np.sin(q[:,0])*(dq[:,1]+dq[:,2])])
        # Encoders locate the spherical foot centre, not its stationary contact
        # point. Account for rolling using model geometry and measured rates.
        candidates=-(foot_velocity+np.cross(omega,feet))+p.foot_radius*np.cross(joint_omega+omega,vertical)
        center=np.median(candidates[contact>.5],axis=0)
        weights=contact*np.exp(-np.sum((candidates[:,:2]-center[:2])**2,axis=1)/.15**2)
        kinematic=np.sum(weights[:,None]*candidates,axis=0)/np.sum(weights)
        encoder_height=feet[:,2]
        encoder_plane=np.mean(np.sort(encoder_height)[:2])
        encoder_contact=np.exp(-(np.maximum(encoder_height-encoder_plane,0.)/p.contact_height_scale)**2)
        encoder_candidates=-foot_velocity+p.foot_radius*np.cross(joint_omega,np.array([0.,0.,1.]))
        encoder_velocity=np.sum(encoder_contact[:,None]*encoder_candidates,axis=0)/np.sum(encoder_contact)
        planned=(np.asarray(phase)<.70).astype(float)
        phase_kinematic=np.sum(planned[:,None]*candidates,axis=0)/np.sum(planned)
        gain=1-np.exp(-self.dt/p.velocity_tau)
        self.velocity+=(acceleration-gravity-np.cross(omega,self.velocity))*self.dt
        self.velocity+=gain*(kinematic-self.velocity)
        self.phase_velocity+=(acceleration-gravity-np.cross(omega,self.phase_velocity))*self.dt
        self.phase_velocity+=gain*(phase_kinematic-self.phase_velocity)
        return dict(contact=contact,encoder_contact=encoder_contact,phase_contact=planned,velocity=self.velocity.copy(),
                    phase_velocity=self.phase_velocity.copy(),kinematic_velocity=encoder_velocity,
                    angles=self.angles.copy(),gyro=omega.copy(),acc=acceleration.copy())
