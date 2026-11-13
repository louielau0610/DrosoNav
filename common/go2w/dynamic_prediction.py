"""One fitted motion model for both forecast centers and directional bounds.

The motion axis is an observed constraint, not an environment trajectory.
Speed/acceleration limits are declared assumptions. Forecast intervals are
statistical; they do not certify arbitrary unobserved changes of motion axis.
"""
from dataclasses import asdict, dataclass
import numpy as np
from common.go2w.navigation import DT
from common.go2w.dynamic_sensing import ObstacleTracks


@dataclass
class MotionParameters:
    fit_seconds: float = 1.4
    axis_seconds: float = 8.
    maximum_speed_mps: float = 1.2
    maximum_acceleration_mps2: float = .8
    acceleration_decay_s: float = 2.
    transverse_drift_mps: float = .025
    jerk_std_mps3: float = .20


class MotionTubeTracks(ObstacleTracks):
    def __init__(self, parameters=None, workspace_limits=None, **kwargs):
        self.parameters=parameters or MotionParameters()
        super().__init__(maximum_speed_mps=self.parameters.maximum_speed_mps,**kwargs)
        self.samples={}
        self.models={}
        self.calibration={}
        self.pending={}
        self.workspace_limits=workspace_limits

    def update(self, frames, history):
        super().update(frames,history)
        for frame in frames:
            stamp=frame['step'];pose=history[stamp][0]
            c,s=np.cos(pose[2]),np.sin(pose[2]);rotation=np.array([[c,-s],[s,c]])
            for detection in frame['detections']:
                identity=detection['identity'];z=pose[:2]+rotation@detection['relative']
                errors=self.calibration.setdefault(identity,[])
                pending=self.pending.setdefault(identity,[])
                for due,horizon,predicted,model_name in pending:
                    if due==stamp:errors.append((stamp,horizon,z-predicted,model_name))
                pending[:]=[x for x in pending if x[0]>stamp]
                errors[:]=[x for x in errors if (stamp-x[0])*DT<=8.]
                samples=self.samples.setdefault(identity,[])
                if samples and (stamp-samples[-1][0])*DT>self.maximum_age_s:samples.clear()
                samples.append((stamp,z))
                samples[:]=[(s,x) for s,x in samples if (stamp-s)*DT<=self.parameters.axis_seconds]
                previous=self.models.get(identity)
                self.models[identity]=self.fit(samples,previous.get('reversal_observed',False) if previous else False)
                model=self.models[identity]
                if model['axis'] is None and previous is not None and previous['axis'] is not None:
                    # Preserve observed transverse confinement through a pause
                    # or occlusion. New off-axis detections invalidate it.
                    normal=np.array([-previous['axis'][1],previous['axis'][0]])
                    if abs((z-previous['position'])@normal)<.15:
                        model['axis']=previous['axis'].copy()
                        model['transverse_std']=max(model['transverse_std'],previous['transverse_std'])
                variances=[history[s][1] for s,_ in samples if s in history and (stamp-s)*DT<=self.parameters.fit_seconds]
                # Common frame uncertainty is correlated with the robot. Only
                # reference contraction within this fit can deform its history.
                self.models[identity]['registration_std']=float(np.linalg.norm(detection['relative'])*np.sqrt(np.ptp(variances)))
                horizons=np.array([.3,.6,1.2,2.4,3.6])
                forecast=self.forecast(identity,stamp,horizons,calibrate=False)
                pending.extend((stamp+round(h/DT),h,x.copy(),forecast['model']) for h,x in zip(horizons,forecast['centers']))

    def fit(self, samples, reversal_observed=False):
        p=self.parameters;stamp=samples[-1][0]
        t=np.array([(s-stamp)*DT for s,_ in samples]);xy=np.array([x for _,x in samples])
        selected=t>=-p.fit_seconds-1e-9;t_fit=t[selected];z=xy[selected]
        axis=None
        if len(samples)>=6:
            values,vectors=np.linalg.eigh(np.cov(xy.T))
            if values[-1]>.025 and values[0]<.08*values[-1]:axis=vectors[:,-1]
        stationary=(len(z)>=8 and np.linalg.norm(z[-3:].mean(0)-z[:3].mean(0))<.08
            and np.mean(np.sum((z-z.mean(0))**2,axis=1))<3*self.measurement_std**2)
        degree=2 if len(z)>=8 and not stationary else 1 if len(z)>=3 and not stationary else 0
        design=np.c_[np.ones(len(z)),t_fit,.5*t_fit*t_fit][:,:degree+1]
        coef=np.linalg.lstsq(design,z,rcond=None)[0]
        residual=z-design@coef
        noise=np.maximum(self.measurement_std**2,np.mean(residual**2,axis=0))
        covariance=np.linalg.pinv(design.T@design)
        position=coef[0];velocity=coef[1] if degree>=1 else np.zeros(2)
        acceleration=coef[2] if degree>=2 else np.zeros(2)
        if axis is not None:
            velocity=axis*(velocity@axis);acceleration=axis*(acceleration@axis)
            normal=np.array([-axis[1],axis[0]])
            position+=normal*((z@normal).mean()-position@normal)
            transverse_std=max(self.measurement_std,float(np.std(z@normal)))
        else:transverse_std=self.measurement_std
        velocity*=min(1.,p.maximum_speed_mps/max(1e-9,np.linalg.norm(velocity)))
        acceleration*=min(1.,p.maximum_acceleration_mps2/max(1e-9,np.linalg.norm(acceleration)))
        oscillators=[]
        if axis is not None and not stationary and -t[0]>=3. and np.ptp(xy@axis)>.8:
            signal=xy@axis
            for omega in np.linspace(.25,1.5,51):
                matrix=np.c_[np.ones(len(t)),np.cos(omega*t),np.sin(omega*t)]
                weights=np.linalg.lstsq(matrix,signal,rcond=None)[0]
                amplitude=np.linalg.norm(weights[1:])
                loss=float(np.mean((matrix@weights-signal)**2))
                if amplitude*omega<=p.maximum_speed_mps and amplitude*omega**2<=p.maximum_acceleration_mps2:
                    oscillators.append((loss,omega,weights))
            if oscillators:
                best=min(x[0] for x in oscillators)
                # At least one observed change in slope is needed to identify
                # restoring motion; a short straight segment is insufficient.
                differences=np.diff(signal[::5])
                reversal=(np.any(np.convolve((differences>.12).astype(int),np.ones(3),mode='valid')>=3)
                    and np.any(np.convolve((differences<-.12).astype(int),np.ones(3),mode='valid')>=3)) if len(differences)>=3 else False
                reversal_observed|=reversal
                oscillators=[x for x in oscillators if reversal_observed and best<.01 and x[0]<=best+.0016]
        return dict(step=stamp,position=position,velocity=velocity,acceleration=acceleration,
            covariance=covariance,noise=noise,degree=degree,axis=axis,stationary=stationary,
            transverse_std=transverse_std,
            oscillators=oscillators,
            reversal_observed=reversal_observed,
            observed_min=xy.min(0),observed_max=xy.max(0))

    def forecasts(self, step, times):
        result=[]
        for identity,track in self.tracks.items():
            if identity not in self.models:
                result.extend(f for f in super().forecasts(step,times) if f['identity']==identity)
                continue
            result.append(self.forecast(identity,step,times))
        return result

    def forecast(self, identity, step, times, calibrate=True):
        times=np.asarray(times,dtype=float);p=self.parameters
        track=self.tracks[identity];age=(step-track['step'])*DT
        model=self.models[identity];elapsed=times+age
        axis=model['axis'];position=model['position'];velocity=model['velocity'];acceleration=model['acceleration']
        tau=p.acceleration_decay_s
        acceleration_time=tau*(elapsed-tau*(1-np.exp(-elapsed/tau)))
        centers=position+elapsed[:,None]*velocity+acceleration_time[:,None]*acceleration
        delta=centers-position;length=np.linalg.norm(delta,axis=1)
        centers=position+delta*np.minimum(1.,p.maximum_speed_mps*elapsed/np.maximum(length,1e-9))[:,None]
        design=np.c_[np.ones(len(times)),elapsed,acceleration_time][:,:model['degree']+1]
        multiplier=np.einsum('ij,jk,ik->i',design,model['covariance'],design)
        sigma=np.sqrt(multiplier[:,None]*model['noise']+self.measurement_std**2)
        # Residual and parameter covariance belong to the same fitted mean.
        width=2*sigma.max(axis=1)+p.transverse_drift_mps*elapsed
        along=width+p.jerk_std_mps3*elapsed**3/6
        if model['stationary']:along=width+.05*elapsed
        if axis is not None:width=2*model['transverse_std']+p.transverse_drift_mps*elapsed
        width=np.hypot(width,2*model.get('registration_std',0.))
        oscillators=model['oscillators']
        model_name='oscillation_bank' if oscillators else 'stationary' if model['stationary'] else 'damped_acceleration'
        model_name+='_axial' if axis is not None else '_free'
        if oscillators:
            bank=np.array([np.c_[np.ones(len(times)),np.cos(omega*elapsed),np.sin(omega*elapsed)]@weights
                           for _,omega,weights in oscillators])
            midpoint=(bank.max(0)+bank.min(0))/2
            centers+=((midpoint-centers@axis)[:,None])*axis
            along=(bank.max(0)-bank.min(0))/2+2*np.sqrt(min(x[0] for x in oscillators))+.05
        if calibrate and self.calibration[identity]:
            errors=self.calibration[identity]
            horizons=np.array([.3,.6,1.2,2.4,3.6]);longitudinal=[];transverse=[]
            for h in horizons:
                residual=np.array([e for _,duration,e,kind in errors if abs(duration-h)<1e-6 and kind==model_name])
                if not len(residual):longitudinal.append(0.);transverse.append(0.);continue
                parallel=abs(residual@axis) if axis is not None else np.linalg.norm(residual,axis=1)
                normal=np.array([-axis[1],axis[0]]) if axis is not None else None
                longitudinal.append(float(np.quantile(parallel,.95))+.025)
                transverse.append(float(np.quantile(abs(residual@normal),.95))+.025 if axis is not None else longitudinal[-1])
            along=np.maximum(along,np.interp(elapsed,horizons,longitudinal))
            width=np.maximum(width,np.interp(elapsed,horizons,transverse))
        if age>self.maximum_age_s:
            centers=np.tile(position,(len(times),1))
            along=width+p.maximum_speed_mps*elapsed
            if axis is None:width=along.copy()
        forecast=dict(identity=identity,centers=centers,
            radius=track['radius']+along,physical_radius=track['radius'],
            status='occluded' if age>self.maximum_age_s else 'coasting' if age>.14 else 'tracked',age_s=age,
            velocity=velocity.copy(),acceleration=acceleration.copy(),stationary=model['stationary'])
        if axis is not None:
            # A finite capsule gives the same center and model uncertainty
            # to prediction, collision checks, route fields and diagnostics.
            forecast.update(axis=axis.copy(),segments=np.stack([centers-along[:,None]*axis,
                centers+along[:,None]*axis],axis=1),radius=track['radius']+width)
        if age>self.maximum_age_s and self.workspace_limits is not None:
            lx,hx,ly,hy=self.workspace_limits
            if axis is not None:
                lo,hi=-np.inf,np.inf
                for coordinate,(lower,upper) in enumerate(((lx,hx),(ly,hy))):
                    if abs(axis[coordinate])<1e-9:continue
                    ends=sorted(((lower-position[coordinate])/axis[coordinate],(upper-position[coordinate])/axis[coordinate]))
                    lo=max(lo,ends[0]);hi=min(hi,ends[1])
                forecast['segments']=np.stack([position+np.maximum(-along,lo)[:,None]*axis,
                    position+np.minimum(along,hi)[:,None]*axis],axis=1)
            else:forecast['radius']=np.minimum(forecast['radius'],track['radius']+np.hypot(hx-lx,hy-ly))
        forecast['model']=model_name
        return forecast

    def budget(self):
        return dict(super().budget(),model='fitted damped acceleration / observed-axis capsule',
            parameters=asdict(self.parameters),history_samples=sum(map(len,self.samples.values())),
            fitted_models=len(self.models),pending_predictions=sum(map(len,self.pending.values())),
            calibration_residuals=sum(map(len,self.calibration.values())),
            oscillator_components=sum(len(m['oscillators']) for m in self.models.values()),
            memory_scope='Live entry counts; Python container overhead and allocated bytes are not measured.')
