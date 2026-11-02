from dataclasses import dataclass,fields
from pathlib import Path
import json,math
@dataclass(frozen=True)
class Config:
    profile:str='ours_analytic'
    mode:str='shadow'
    scan_frame:str='base_scan'
    odom_topic:str='/odom'
    base_frame:str='base_footprint'
    period_s:float=.05
    compute_deadline_s:float=.045
    command_timeout_s:float=.15
    scan_yaw_rad:float=0.
    planner_bundle:str=''
    artifact:str=''
    calibration:str=''
    dwa_preset:str='balanced'
    planned_scan_availability:bool=False
    def __post_init__(self):
        if self.dwa_preset not in ('balanced','clearance','progress'):raise ValueError('Unknown DWA preset')
        if self.mode not in ('shadow','gazebo'):raise ValueError('Only shadow/gazebo modes are implemented')
        if self.odom_topic not in ('/odom','/odom_world'):raise ValueError('Unsupported odometry topic')
        if not all(math.isfinite(x) and x>0 for x in [self.period_s,self.compute_deadline_s,self.command_timeout_s]):raise ValueError('Invalid timing')
        if self.compute_deadline_s>self.period_s or self.command_timeout_s>.3:raise ValueError('Invalid deadline/timeout')
        if not math.isfinite(self.scan_yaw_rad):raise ValueError('Invalid scan extrinsic yaw')
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text());extra=set(d)-{f.name for f in fields(cls)}
        if extra:raise ValueError('Unknown configuration keys: '+str(extra))
        return cls(**d)
