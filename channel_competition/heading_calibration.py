"""Replay terminal-heading failures without changing the physical trajectory."""
import json
from pathlib import Path
import numpy as np
from common.experiment import save_json
from common.go2w.navigation import DT, wrap
from transient_persistent.registered_mapping import RegisteredHeading, RegisteredParameters
from transient_persistent.motion_heading import MotionHeading, CourseParameters


def replay(source, tilt_counterfactual=False, bias_constraint=False):
    a=np.load(source);row=json.loads(source.with_suffix('.json').read_text(encoding='utf8'))
    plan=json.loads((source.parent/'protocol.json').read_text(encoding='utf8'))['plan'];method=plan['methods'][row['method']]
    estimator=RegisteredHeading(method['backend'],RegisteredParameters(**dict(plan['estimator'],maximum_contexts=method['contexts'])))
    motion=MotionHeading(CourseParameters(**plan.get('motion_heading',{})))
    from transient_persistent.bearing_rate_bias import BearingRateBias
    observer=BearingRateBias() if bias_constraint else None
    positions={}
    lookup={int(round(t/DT)):i for i,t in enumerate(a['time'])};command=np.zeros(2);records=[];differences=[]
    correction=np.zeros(len(a['sensor_replay']))
    if tilt_counterfactual:
        # Offline scoring intervention only: old logs lack full IMU vectors.
        # Frame-derived derivatives are never used by the implemented sensor.
        from scipy.spatial.transform import Rotation
        angles=Rotation.from_quat(a['video_qpos'][:,[4,5,6,3]]).as_euler('xyz')
        time=a['video_time'];rates=np.gradient(np.unwrap(angles,axis=0),time,axis=0)
        body_z=np.cos(angles[:,0])*np.cos(angles[:,1])*rates[:,2]-np.sin(angles[:,0])*rates[:,1]
        correction=np.interp(a['sensor_replay'][:,0]*DT,time,rates[:,2]-body_z)
    for sensor in a['sensor_replay']:
        step=int(sensor[0]);packets=[]
        if sensor[2]>=0:
            packets=[dict(step=int(sensor[2]),observations=[dict(identity=identity,bearing=sensor[j])
                for j,identity in ((3,'tag17'),(4,'tag42')) if np.isfinite(sensor[j])])]
        position=sensor[5:7] if np.isfinite(sensor[5]) else None
        gyro=sensor[1]+correction[step]
        estimator.update(gyro,packets,step,position=position,velocity=sensor[7:9])
        motion.update(estimator,gyro,position,command,step)
        if observer is not None and position is not None:
            positions[step]=(np.r_[position,estimator.heading],estimator.covariance[0,0])
            observer.update(estimator,gyro,packets,positions,step)
        if step not in lookup:continue
        i=lookup[step];command=a['command'][i]
        actual=a['pose'][max(0,i-1),2]
        differences.append(abs(wrap(estimator.heading-a['heading'][i])))
        if motion.last['course_used'] or step%50==0:
            records.append(dict(time_s=step*DT,course_used=motion.last['course_used'],
                course_error_rad=float(wrap(motion.last['course_heading']-actual)) if np.isfinite(motion.last['course_heading']) else None,
                heading_error_rad=float(wrap(estimator.heading-actual)),sigma_rad=float(np.sqrt(estimator.covariance[0,0])),
                gyro_bias=float(estimator.x[1]),clearance_m=float(a['clearance'][i])))
    return dict(source=str(source),maximum_replay_difference=max(differences),records=records)


if __name__=='__main__':
    root=Path('channel_competition/results');folder=root/'dynamic_repair_02/validate'
    results=[replay(folder/(name+'_dynamic_occluded_s22302.npz')) for name in ('ordinary','pfl_only','mapping_only')]
    save_json(root/'dynamic_passage_04/heading_replay.json',dict(physical_episodes=0,results=results))
    for result in results:
        print(Path(result['source']).stem,'replay_difference',result['maximum_replay_difference'])
        for row in result['records']:
            if row['course_used'] or abs(row['heading_error_rad'])>2*row['sigma_rad']:print(row,flush=True)
