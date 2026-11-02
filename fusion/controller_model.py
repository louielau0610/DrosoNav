"""Production controller hosted with local in-process I/O. No experiment imports."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[1]
os.environ['MALECNS_ROOT']=str(ROOT)
sys.path[:0]=[str(ROOT/'neural'),str(ROOT/'ros2_ws/src/malecns_control')]
from malecns_control.fly_brain_node import FlyBrain
class Sink:
    last=None
    def publish(self,msg):self.last=msg
class HostedBrain(FlyBrain):
    overrides={}
    def scan_to_profile(self,msg,fov_deg=270.,n=61):
        sectors=getattr(self,'visual_missing_sectors',[])
        if not sectors:return super().scan_to_profile(msg,fov_deg,n)
        import numpy as np
        from .degradation import interpolate_observed
        angles=(msg.angle_min+np.arange(len(msg.ranges))*msg.angle_increment+np.pi)%(2*np.pi)-np.pi
        ranges=np.asarray(msg.ranges,float)
        ranges[np.isposinf(ranges)]=msg.range_max
        order=np.argsort(angles);targets=np.deg2rad(np.linspace(-fov_deg/2,fov_deg/2,n))
        values=interpolate_observed(targets,angles[order],ranges[order],sectors)
        observed=np.isfinite(values)
        return targets[observed],values[observed]
    def declare_parameters(self,namespace,parameters,*args,**kwargs):
        return super().declare_parameters(namespace,[(p[0],self.overrides.get(p[0],p[1]),*p[2:]) for p in parameters],*args,**kwargs)
    def create_publisher(self,*args,**kwargs):return Sink()
    def create_subscription(self,*args,**kwargs):return None
    def create_timer(self,*args,**kwargs):return None
    def publish_viz(self,*args,**kwargs):pass
    def publish_eye_images(self):pass
