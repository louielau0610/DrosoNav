"""Opt-in lidar controller input/output capture. No controller decisions here."""
import json
import math
from pathlib import Path
import numpy as np


def clean(value):
    if isinstance(value, dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):return [clean(v) for v in value]
    if isinstance(value, np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


class RecordingPublisher:
    def __init__(self, publisher):self.publisher=publisher;self.last=None;self.count=0
    def publish(self,message):
        self.last=message;self.count+=1;self.publisher.publish(message)


class ControlTrace:
    def __init__(self,path,parameters):
        path=Path(path).expanduser().resolve();path.parent.mkdir(parents=True,exist_ok=True)
        self.handle=path.open('x',buffering=262144)
        self.handle.write(json.dumps(dict(kind='parameters',values=clean(parameters)))+'\n')
    def input(self,node):
        scan=node.scan
        s=None if scan is None else dict(stamp=scan.header.stamp.sec+scan.header.stamp.nanosec*1e-9,
            angle_min=scan.angle_min,angle_max=scan.angle_max,angle_increment=scan.angle_increment,
            range_min=scan.range_min,range_max=scan.range_max,ranges=clean(list(scan.ranges)))
        return dict(time_ns=node.get_clock().now().nanoseconds,have_odom=node.have_odom,pos=node.pos.tolist(),
            heading=node.heading,speed=node.speed,speed_y=getattr(node,'speed_y',0.),omega=getattr(node,'omega_meas',0.),
            scan=s,sensor_stamps=dict(node.sensor_stamps),
            goal=[node.get_parameter(k).value for k in ('goal_x','goal_y')],
            goal_active=node.get_parameter('goal_active').value,goal_start=node.get_parameter('goal_start_sim_s').value)
    def output(self,node,inputs,before_count):
        cmd=node.pub.last if node.pub.count!=before_count else None
        event=getattr(node.learner,'credit_event',None) if node.learner is not None else None
        row=dict(kind='tick',input=inputs,output=dict(
            command=None if cmd is None else [cmd.linear.x,cmd.angular.z],
            decision=getattr(node,'research_decision',None),r=node.net.r.tolist(),
            reference_r=node.no_visual_net.r.tolist() if node.no_visual_net is not None else None),event=event)
        self.handle.write(json.dumps(clean(row),separators=(',',':'),allow_nan=False)+'\n')
    def close(self):self.handle.close()
