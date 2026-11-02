"""Read-only real-driver preflight. Reports missing TF; never fabricates transforms."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
from .deployment import validate

def verify_mount(translation,quaternion,calibration):
    q=np.asarray(quaternion,float);p=np.asarray(translation,float)
    if q.shape!=(4,) or p.shape!=(3,) or not np.isfinite(np.r_[q,p]).all() or abs(q@q-1)>.01:raise ValueError('Invalid TF quaternion/translation')
    x,y,z,w=q;yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z));pitch=math.asin(float(np.clip(2*(w*y-z*x),-1,1)));roll=math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
    error=(yaw-calibration['scan_yaw_rad']+math.pi)%(2*math.pi)-math.pi
    if np.linalg.norm(p-np.asarray(calibration['scan_xyz_m']))>.01 or abs(error)>.02 or abs(roll)>.02 or abs(pitch)>.02:raise ValueError('Observed scan TF does not match planar calibrated mount')
    return dict(translation_error_m=float(np.linalg.norm(p-np.asarray(calibration['scan_xyz_m']))),yaw_error_rad=error)

def verify_pose(translation,quaternion,odom_translation,odom_quaternion):
    def yaw(values):
        q=np.asarray(values,float)
        if q.shape!=(4,) or not np.isfinite(q).all() or abs(q@q-1)>.01:raise ValueError('Invalid dynamic pose quaternion')
        x,y,z,w=q;return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    if not np.isfinite(np.r_[translation,odom_translation]).all():raise ValueError('Nonfinite dynamic pose')
    error=(yaw(quaternion)-yaw(odom_quaternion)+math.pi)%(2*math.pi)-math.pi
    if np.linalg.norm(np.asarray(translation)[:2]-np.asarray(odom_translation)[:2])>.05 or abs(error)>.05:raise ValueError('TF/odometry pose disagreement')
    return dict(yaw_error_rad=error)

def main():
    import rclpy,tf2_ros
    from rclpy.time import Time
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Odometry
    parser=argparse.ArgumentParser();parser.add_argument('--calibration',required=True);parser.add_argument('--odom-topic',default='/odom');parser.add_argument('--output',required=True);args,ros=parser.parse_known_args();cal=validate(args.calibration)['calibration'];rclpy.init(args=ros);node=Node('fusion_tf_audit');buffer=tf2_ros.Buffer();listener=tf2_ros.TransformListener(buffer,node);received={}
    def record(name,m):received[name]=(m,time.monotonic())
    node.create_subscription(LaserScan,'/scan',lambda m:record('scan',m),qos_profile_sensor_data);node.create_subscription(Odometry,args.odom_topic,lambda m:record('odom',m),qos_profile_sensor_data)
    result=dict(passed=False,hardware_authority=False,error=None)
    try:
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.02)
        if set(received)!={'scan','odom'} or any(time.monotonic()-w>.3 for m,w in received.values()):raise ValueError('Missing/stale real scan or odometry')
        scan=received['scan'][0];odom=received['odom'][0];now=node.get_clock().now().nanoseconds/1e9
        for msg,w in received.values():
            age=now-msg.header.stamp.sec-msg.header.stamp.nanosec/1e9
            if not 0<=age<=.3:raise ValueError('Invalid ROS sensor clock age')
        if scan.header.frame_id!=cal['scan_frame'] or odom.header.frame_id!='odom' or odom.child_frame_id!=cal['base_frame']:raise ValueError('Driver frame identity mismatch')
        transform=buffer.lookup_transform(cal['base_frame'],cal['scan_frame'],Time());t=transform.transform.translation;q=transform.transform.rotation
        result['mount']=verify_mount([t.x,t.y,t.z],[q.x,q.y,q.z,q.w],cal)
        dynamic=buffer.lookup_transform('odom',cal['base_frame'],Time());stamp=dynamic.header.stamp.sec+dynamic.header.stamp.nanosec/1e9
        if not 0<=now-stamp<=.3:raise ValueError('Stale odom-to-base TF')
        p=odom.pose.pose.position;t=dynamic.transform.translation
        q=dynamic.transform.rotation;oq=odom.pose.pose.orientation
        result['dynamic_pose']=verify_pose([t.x,t.y,t.z],[q.x,q.y,q.z,q.w],[p.x,p.y,p.z],[oq.x,oq.y,oq.z,oq.w])
        result['passed']=True
    except Exception as exc:result['error']=repr(exc)
    finally:Path(args.output).write_text(json.dumps(result,indent=2));node.destroy_node();rclpy.shutdown()
    if not result['passed']:raise SystemExit(2)
if __name__=='__main__':main()
