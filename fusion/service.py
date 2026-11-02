"""Same controller service in shadow and explicit Gazebo modes; separate gate process."""
import argparse,json,math,time,uuid
from dataclasses import asdict
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy,ReliabilityPolicy
from geometry_msgs.msg import PoseStamped,Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from .config import Config
from .core import Controller,Frame,Command,Limits
from .lease import Gate,Envelope
from .models import create

def seconds(s):return s.sec+s.nanosec/1e9
def goal_key(msg):return json.dumps([msg.pose.position.x,msg.pose.position.y,msg.header.frame_id,seconds(msg.header.stamp)],separators=(',',':'))
def encode(v):
    def safe(x):
        if isinstance(x,dict):return {str(k):safe(value) for k,value in x.items() if not any(term in str(k).lower() for term in ('sha256','hash','digest','fingerprint'))}
        if isinstance(x,(list,tuple)):return [safe(value) for value in x]
        if isinstance(x,np.ndarray):return safe(x.tolist())
        if isinstance(x,np.generic):return safe(x.item())
        if isinstance(x,float) and not math.isfinite(x):return None
        if x is None or isinstance(x,(str,bool,int,float)):return x
        return repr(x)
    return json.dumps(safe(v),allow_nan=False)
def twist(command):
    msg=Twist();msg.linear.x=float(command.v);msg.angular.z=float(command.w);return msg
class Service(Node):
    def __init__(self,cfg):
        super().__init__('fusion_controller');self.cfg=cfg
        self.scan=None;self.pose=None;self.twist=(0.,0.);self.sw=self.ow=0.;self.os=0.;self.goal_key='';self.sequence=0;self.session=uuid.uuid4().hex;self.busy=False
        # Subscriptions exist only when model initialization has completed.
        self.model=create(cfg.profile,cfg.dwa_preset) if not cfg.artifact else self.experimental_model(cfg)
        limits=Limits()
        if cfg.calibration or cfg.mode=='gazebo':
            from .deployment import validate
            from .models import ROOT
            from dataclasses import replace
            validation=validate(cfg.calibration or ROOT/'profiles/sim_calibration.json',ROOT/'experiments/frozen_v9/assets/model.sdf')
            cal=validation['calibration']
            from .geometry import verify_calibration
            verify_calibration(cal,ROOT/'experiments/frozen_v9/assets/model.sdf')
            if cal['kind']!='simulation' or cal['scan_frame']!=cfg.scan_frame or cal['base_frame']!=cfg.base_frame or abs(cal['scan_yaw_rad']-cfg.scan_yaw_rad)>1e-9:raise ValueError('Frame/extrinsic/calibration mismatch')
            limits=replace(limits,stop_distance=max(limits.stop_distance,validation['conservative_stop_distance_m']))
        self.controller=Controller(self.model,limits)
        if cfg.planner_bundle:
            from .navigation import Navigator
            self.navigator=Navigator.from_bundle(cfg.planner_bundle)
            from .navigation_model import NavigationModel
            self.model=NavigationModel(self.model)
            self.controller.model=self.model
        else:self.navigator=None
        self.pub=self.create_publisher(String,'/fusion/approved',10);self.audit=self.create_publisher(String,'/fusion/decision',10)
        self.create_subscription(LaserScan,'/scan',self.scan_cb,qos_profile_sensor_data);self.create_subscription(Odometry,cfg.odom_topic,self.odom_cb,qos_profile_sensor_data);self.create_subscription(PoseStamped,'/goal_pose',self.goal_cb,10)
        self.create_timer(cfg.period_s,self.tick)
        self.status=self.create_publisher(String,'/fusion/service_status',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE))
        ready=String();ready.data=encode(dict(ready=True,session=self.session,profile=cfg.profile,mode=cfg.mode));self.status.publish(ready)
    @staticmethod
    def experimental_model(cfg):
        from .artifacts import load_experimental
        return load_experimental(cfg.artifact)
    def scan_cb(self,m):
        self.scan=m if m.header.frame_id==self.cfg.scan_frame else None;self.sw=time.monotonic()
    def odom_cb(self,m):
        p=m.pose.pose.position;q=m.pose.pose.orientation
        if m.header.frame_id!='odom' or not np.isfinite([p.x,p.y,q.x,q.y,q.z,q.w]).all() or abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)>.01:self.pose=None;return
        self.pose=(p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)));self.twist=(m.twist.twist.linear.x,m.twist.twist.angular.z);self.os=seconds(m.header.stamp);self.ow=time.monotonic()
    def goal_cb(self,m):
        if m.header.frame_id!='odom':return
        self.goal_key=goal_key(m)
        try:
            goal=(m.pose.position.x,m.pose.position.y)
            if self.navigator:
                if self.pose is None:raise ValueError('Planner requires valid start pose')
                self.navigator.start(self.pose[:2],goal);goal=self.navigator.target
            self.controller.set_goal(goal)
        except Exception as e:
            self.controller.goal=None;self.get_logger().error(str(e))
    def tick(self):
        began=time.monotonic();ros_now=self.get_clock().now().nanoseconds/1e9;command=Command();reason='missing_sensor';activity={};candidate=command;frame_stamp=ros_now;deadline=began
        self.controller.model_called=False
        try:
            if self.scan is not None and self.pose is not None:
                s=self.scan
                missing=None
                if self.cfg.planned_scan_availability:
                    availability=np.asarray(s.intensities)
                    if availability.shape!=(len(s.ranges),) or not np.isin(availability,[0.,1.]).all():raise ValueError('Planned scan requires per-ray 0/1 availability in intensities')
                    missing=availability==0
                f=Frame(np.asarray(s.ranges),np.rad2deg(s.angle_min+np.arange(len(s.ranges))*s.angle_increment+self.cfg.scan_yaw_rad),self.pose,ros_now,seconds(s.header.stamp),self.os,self.sw,self.ow,s.range_min,s.range_max,self.twist,missing)
                if self.navigator and self.controller.reached and self.navigator.index==len(self.navigator.points)-1:
                    self.navigator.active=False
                if self.navigator and self.navigator.active:
                    state=self.navigator.update(self.pose[:2],ros_now)
                    if state=='waypoint':self.controller.set_goal(self.navigator.target)
                    elif state=='blocked':self.controller.goal=None
                    from dataclasses import replace
                    final_waypoint=self.navigator.index==len(self.navigator.points)-1
                    self.controller.limits=replace(self.controller.limits,goal_tolerance=.25 if final_waypoint else .04)
                d=self.controller.tick(f,began);candidate=d.candidate;command=d.final;reason=d.reason;activity=d.activity;deadline=min(self.sw,self.ow)+self.controller.limits.freshness_s
            elapsed=time.monotonic()-began
            if elapsed>self.cfg.compute_deadline_s:
                command=Command();reason='compute_deadline'
            elif time.monotonic()>=deadline and reason in ('model','command_limits','clearance_slow'):
                command=Command();reason='expired_after_compute'
        except Exception as e:
            command=Command();reason='model_exception';activity={'error':repr(e),'model_called':self.controller.model_called};elapsed=time.monotonic()-began
        if command==Command():deadline=max(deadline,time.monotonic()+.05)
        self.sequence+=1;envelope=Envelope(self.session,self.sequence,frame_stamp,deadline,command.v,command.w,self.goal_key)
        msg=String();msg.data=encode(asdict(envelope));self.pub.publish(msg)
        audit=String()
        try:audit.data=encode(dict(sequence=self.sequence,frame_stamp=frame_stamp,compute_s=elapsed,candidate=asdict(candidate),final=asdict(command),reason=reason,activity=activity,navigation=None if self.navigator is None else dict(active=self.navigator.active,target=self.navigator.target,index=self.navigator.index,event=self.navigator.events[-1] if self.navigator.events else 'idle',replans=getattr(self.navigator,'replans',0)),sensor_ages=dict(scan_ros=ros_now-seconds(self.scan.header.stamp) if self.scan is not None else None,odom_ros=ros_now-self.os if self.pose is not None else None,scan_wall=began-self.sw,odom_wall=began-self.ow)))
        except ValueError:audit.data=encode(dict(sequence=self.sequence,reason=reason,compute_s=elapsed,diagnostic='nonfinite diagnostic omitted'))
        self.audit.publish(audit)
class ActuatorGate(Node):
    def __init__(self,cfg):
        super().__init__('fusion_actuator_gate');self.gate=Gate(cfg.command_timeout_s)
        self.pub=self.create_publisher(Twist,'/fusion/gazebo_cmd_vel' if cfg.mode=='gazebo' else '/fusion/shadow_cmd_vel',10)
        self.audit=self.create_publisher(String,'/fusion/gate_state',10)
        self.create_subscription(String,'/fusion/approved',self.receive,10);self.create_subscription(PoseStamped,'/goal_pose',self.goal,10);self.create_timer(.02,self.tick,clock=rclpy.clock.Clock(clock_type=rclpy.clock.ClockType.STEADY_TIME))
    def goal(self,m):
        if m.header.frame_id=='odom':self.gate.change_goal(goal_key(m),self.get_clock().now().nanoseconds/1e9)
    def receive(self,m):
        try:self.gate.receive(Envelope(**json.loads(m.data)),time.monotonic())
        except (ValueError,TypeError,KeyError):pass
    def tick(self):
        command=self.gate.output(time.monotonic(),self.get_clock().now().nanoseconds/1e9);self.pub.publish(twist(command));a=String();a.data=encode(dict(reason=self.gate.reason,command=asdict(command),wall=time.monotonic()));self.audit.publish(a)
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--role',choices=['controller','gate'],required=True);args,ros=p.parse_known_args();cfg=Config.load(args.config);rclpy.init(args=ros);node=None
    try:node=Service(cfg) if args.role=='controller' else ActuatorGate(cfg);rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        if node:
            if isinstance(node,ActuatorGate) and rclpy.ok():node.pub.publish(Twist())
            if isinstance(node,Service):node.model.close()
            node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
