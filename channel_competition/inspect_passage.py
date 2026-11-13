"""Inspect selected development snapshots from saved observations only."""
import sys
from pathlib import Path
import json
import numpy as np
from common.go2w.dynamic_prediction import MotionTubeTracks
from common.go2w.dynamic_passage import PassageNavigator
from common.go2w.dynamic_navigation import DynamicCourse

source=Path(sys.argv[1]);a=np.load(source);row=json.loads(source.with_suffix('.json').read_text())
nav=PassageNavigator(DynamicCourse(row['spec']));tracks=MotionTubeTracks()
indices={int(round(t/.02)):i for i,t in enumerate(a['time'])}
history={s:(a['observed_pose'][i],a['heading_variance'][i]) for s,i in indices.items()}
history.update({0:(np.zeros(3),.08**2),1:(np.zeros(3),.08**2)})
snapshots=[round(float(t)/.02) for t in sys.argv[2:]] if len(sys.argv)>2 else [650,850,1050,1250]
for step in range(max(snapshots)+1):
    rows=a['obstacle_replay'][a['obstacle_replay'][:,0]==step]
    for stamp in np.unique(rows[:,1]):
        tracks.update([dict(step=int(stamp),detections=[dict(identity=('crossing','occupying')[int(r[2])],relative=r[3:5],radius=r[5])
            for r in rows[rows[:,1]==stamp]])],history)
    nav.crossing_axes(tracks,step)
    if step not in snapshots:continue
    i=indices[step];d=nav.plan(a['observed_pose'][i],a['measured'][i],a['heading_variance'][i],tracks,step)
    print('snapshot',step*.02,'pose',a['observed_pose'][i].round(3),'selected',d['selected'],d['selected_speed_mps'],
        'feasible',nav.last['feasible'],'route',np.round(d['selected_route'],2).tolist(),flush=True)
    for f in tracks.forecasts(step,[0.,1.2,2.4,3.6,4.8]):
        print(f['identity'],f['model'],f['status'],'centers',f['centers'].round(2).tolist(),
            'radius',f['radius'].round(2).tolist(),'axis',f.get('axis'),
            'along',np.linalg.norm(f['segments'][:,1]-f['segments'][:,0],axis=1).round(2).tolist() if 'segments' in f else None,flush=True)
    for r in d['rejections']:
        if r['candidate'] in (3,9,21,27,44,45,46,47):print(r,flush=True)
