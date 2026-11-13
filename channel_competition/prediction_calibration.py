"""Evaluate causal forecast coverage on saved observations; truth is scoring only."""
import json
from pathlib import Path
import numpy as np
from common.experiment import save_json
from common.go2w.navigation import DT, wrap
from common.go2w.dynamic_prediction import MotionTubeTracks


def evaluate(source):
    a=np.load(source);tracks=MotionTubeTracks()
    indices={int(round(t/DT)):i for i,t in enumerate(a['time'])}
    history={s:(a['observed_pose'][i],a['heading_variance'][i]) for s,i in indices.items()}
    history.update({0:(np.zeros(3),.08**2),1:(np.zeros(3),.08**2)})
    comparisons=[]
    for step in range(max(indices)+1):
        rows=a['obstacle_replay'][a['obstacle_replay'][:,0]==step]
        frames=[dict(step=int(stamp),detections=[dict(identity=('crossing','occupying')[int(r[2])],relative=r[3:5],radius=r[5])
            for r in rows[rows[:,1]==stamp]]) for stamp in np.unique(rows[:,1])]
        tracks.update(frames,history)
        if step%5 or step not in indices:continue
        i=indices[step];pose=a['observed_pose'][i];actual0=a['pose'][max(0,i-1)]
        shift=wrap(pose[2]-actual0[2]);c,s=np.cos(shift),np.sin(shift);rotation=np.array([[c,-s],[s,c]])
        times=[.3,.6,1.2,2.4,3.6]
        for f in tracks.forecasts(step,times):
            for k,horizon in enumerate(times):
                j=indices.get(step+round(horizon/DT)-1)
                if j is None:continue
                actor=('crossing','occupying').index(f['identity'])
                actual=pose[:2]+rotation@(a['actor_centers'][j,actor]-actual0[:2])
                residual=actual-f['centers'][k]
                if 'segments' in f:
                    extent=np.linalg.norm(f['segments'][k,1]-f['segments'][k,0])/2
                    parallel=residual@f['axis'];perp=np.linalg.norm(residual-parallel*f['axis'])
                    remaining=np.hypot(max(0.,abs(parallel)-extent),perp)
                else:remaining=np.linalg.norm(residual)
                comparisons.append(dict(time_s=step*DT,obstacle=f['identity'],horizon_s=horizon,
                    error_m=float(np.linalg.norm(residual)),covered=bool(remaining<=f['radius'][k]-f['physical_radius']),
                    axis='axis' in f,status=f['status']))
    return dict(source=str(source),comparisons=comparisons)


if __name__=='__main__':
    root=Path('channel_competition/results');old=root/'dynamic_repair_02'
    sources=[old/'develop_selected/combined_dynamic_occluded_s21301.npz',
        old/'validate/ordinary_dynamic_occluded_s22301.npz',old/'validate/ordinary_dynamic_occluded_s22302.npz']
    results=[evaluate(s) for s in sources]
    save_json(root/'dynamic_passage_04/prediction_calibration.json',dict(physical_episodes=0,results=results))
    for result in results:
        print(Path(result['source']).stem)
        for obj in ('crossing','occupying'):
            for h in (.3,.6,1.2,2.4,3.6):
                rows=[r for r in result['comparisons'] if r['obstacle']==obj and r['horizon_s']==h and 2<=r['time_s']<=12]
                print(obj,h,'p50/p95',np.quantile([r['error_m'] for r in rows],[.5,.95]).round(3).tolist(),
                    'coverage',round(np.mean([r['covered'] for r in rows]),3),flush=True)
