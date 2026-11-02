"""Optional known-map navigation, explicitly separated from neural steering."""
from pathlib import Path
import json,hashlib,math
import numpy as np
from scipy.ndimage import binary_dilation
from .planning import astar
class Navigator:
    def __init__(self,blocked,resolution,origin,progress_timeout=10.):
        self.blocked=np.asarray(blocked,bool);self.resolution=float(resolution);self.origin=np.asarray(origin,float)
        if self.blocked.ndim!=2 or self.resolution<=0 or self.origin.shape!=(2,) or not np.isfinite(np.r_[self.resolution,self.origin]).all():raise ValueError('Invalid map geometry')
        self.progress_timeout=progress_timeout;self.active=False;self.target=None;self.events=[];self.index=0;self.replans=0;self.points=[];self.route=[];self.goal=None
    @classmethod
    def from_bundle(cls,path):
        p=Path(path).resolve();d=json.loads(p.read_text())
        if d.get('schema') not in (1,2) or d.get('frame_id')!='odom':raise ValueError('Map bundle requires odom frame/schema 1 or 2')
        def check(key):
            f=p.parent/d[key]
            if d['schema']==1 and hashlib.sha256(f.read_bytes()).hexdigest()!=d[key+'_sha256']:raise ValueError(key+' identity mismatch')
            if not f.is_file():raise ValueError(key+' file missing')
            return f
        check('world');grid=np.load(check('grid'),allow_pickle=False)
        if grid.dtype!=np.bool_:raise ValueError('Map must be boolean raw occupancy')
        radius=float(d['robot_radius_m'])+float(d['margin_m']);resolution=float(d['resolution_m'])
        if radius<=0 or resolution<=0:raise ValueError('Invalid inflation geometry')
        # Conservative cell-centre map inflation includes a full cell diagonal.
        k=int(math.ceil(radius/resolution+math.sqrt(2)));yy,xx=np.mgrid[-k:k+1,-k:k+1];structure=(xx*xx+yy*yy)<=(radius/resolution+math.sqrt(2))**2
        return cls(binary_dilation(grid,structure=structure),resolution,d['origin_xy'])
    def cell(self,xy):return tuple(np.floor((np.asarray(xy)-self.origin)/self.resolution).astype(int)[::-1])
    def point(self,rc):return tuple(self.origin+(np.asarray(rc[::-1])+.5)*self.resolution)
    def start(self,xy,goal):
        self.active=False;self.target=None;self.points=[];self.route=[];self.index=0;self.events.append('planning_requested')
        try:
            start=np.asarray(xy,float);destination=np.asarray(goal,float)
            if start.shape!=(2,) or destination.shape!=(2,) or not np.isfinite(np.r_[start,destination]).all():raise ValueError('Invalid planning start/goal')
            self.goal=tuple(destination);self.route=astar(self.blocked,self.cell(start),self.cell(destination))
        except Exception:
            self.events.append('planning_failed');raise
        # Retain every corner and insert straight-segment points at <=0.35 m.
        keep=[];last=0
        for i in range(1,len(self.route)-1):
            previous=np.subtract(self.route[i],self.route[i-1]);following=np.subtract(self.route[i+1],self.route[i])
            if not np.array_equal(previous,following) or math.dist(self.route[last],self.route[i])*self.resolution>=.35:keep.append(self.route[i]);last=i
        self.points=[self.point(rc) for rc in keep]+[self.goal];self.index=0;self.target=self.points[0];self.active=True;self.best=math.inf;self.last_progress=None;self.replans=0;self.events.append('planned')
    def update(self,xy,stamp):
        if not self.active:return 'idle'
        distance=math.dist(xy,self.target)
        if self.last_progress is None:self.last_progress=stamp
        if distance<self.best-.02:self.best=distance;self.last_progress=stamp
        if distance<=max(.25 if self.index==len(self.points)-1 else .12,self.resolution*.6):
            if self.index==len(self.points)-1:self.active=False;self.events.append('arrived');return 'arrived'
            self.index+=1;self.target=self.points[self.index];self.best=math.inf;self.last_progress=stamp;self.events.append('waypoint');return 'waypoint'
        if stamp-self.last_progress>self.progress_timeout:
            if self.replans==0:
                goal=self.goal;self.start(xy,goal);self.replans=1;self.last_progress=stamp;self.events.append('replanned');return 'waypoint'
            self.active=False;self.events.append('blocked');return 'blocked'
        return 'tracking'
