"""Same-trial contact/motion recorder and explicit sensor degradation relay."""
from pathlib import Path
import argparse, copy, csv, json, math, os, signal, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseStamped
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import UInt32, String
from .contact_metrics import ContactMetrics
from .degradation import Degradation
from .trial_metrics import summarize, passed_openings

def sec(stamp):
    return stamp.sec+stamp.nanosec/1e9

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--fault',default='none')
    parser.add_argument('--pids',required=True)
    parser.add_argument('--goal',type=float,nargs=2,default=[2.5,0.])
    parser.add_argument('--horizon',type=float,default=45.)
    parser.add_argument('--arrival-hold',type=float,default=0.)
    parser.add_argument('--task',help='One explicit task record from the batch manifest')
    args=parser.parse_args()
    task=json.loads(Path(args.task).read_text(encoding='utf-8')) if args.task else None
    if task:
        args.goal,args.horizon,args.arrival_hold=task['goal_xy'],task['horizon_s'],task['arrival_hold_s']
    protocol=task['perturbation'] if task else dict(kind='none')
    event=Degradation(protocol,task['spawn_xy_yaw'] if task else [0.,0.,0.],args.goal)
    out=Path(args.out);out.mkdir(exist_ok=False)
    pids=json.loads(Path(args.pids).read_text());rclpy.init()
    node=Node('fusion_acceptance_observer',parameter_overrides=[rclpy.parameter.Parameter('use_sim_time',value=True)])
    sp=node.create_publisher(LaserScan,'/scan',10);op=node.create_publisher(Odometry,'/odom_world',10);gp=node.create_publisher(PoseStamped,'/goal_pose',10)
    state=dict(odom=None,scan=None,coverage=0,scan_wall=0.,odom_wall=0.)
    contacts=ContactMetrics();coverage=[];decisions=[];gate=[];rows=[];hold=[];raw_scans=[];forwarded_scans=[]
    start=None;end=0.;injected=False;inject_wall=None;released=False
    status='not_started';error=None;arrival=None;hold_passed=None;relaying=True

    def pose_of(odom):
        p,q=odom.pose.pose.position,odom.pose.pose.orientation
        return p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))

    def scan(message):
        state['scan']=message;state['scan_wall']=time.monotonic()
        stamp=sec(message.header.stamp);raw_scans.append(stamp)
        active=event.update(stamp,pose_of(state['odom'])) if start is not None and state['odom'] is not None and relaying else False
        if (injected and args.fault=='scan_loss') or (active and protocol['kind']=='scan_interruption'):return
        forwarded=copy.copy(message)
        if protocol['kind']=='sector_missing':
            angles=np.rad2deg(message.angle_min+np.arange(len(message.ranges))*message.angle_increment)
            missing=event.mask(angles) if active else np.zeros(len(angles),bool)
            values=np.asarray(message.ranges,float).copy();values[missing]=np.nan
            forwarded.ranges=values.tolist()
            # Atomic availability and original timestamp in the SAME packet.
            # Enabled explicitly in the experiment service config.
            forwarded.intensities=(~missing).astype(float).tolist()
        if injected and args.fault=='scan_partial_nan':
            values=list(forwarded.ranges);values[0]=float('nan');forwarded.ranges=values
        sp.publish(forwarded);forwarded_scans.append(stamp)

    def odom(message):
        state['odom']=message;state['odom_wall']=time.monotonic()
        if not (injected and args.fault=='odom_loss'):op.publish(message)

    def contact(message):
        contacts.update('/contact_audit',sec(message.header.stamp),[(c.collision1.name,c.collision2.name) for c in message.contacts])

    def cover(message):
        state['coverage']=message.data;coverage.append((node.get_clock().now().nanoseconds/1e9,message.data))

    def record(now):
        message=state['odom']
        if message is None:return
        stamp=sec(message.header.stamp)
        if rows and stamp<=rows[-1]['stamp']:return
        x,y,yaw=pose_of(message);twist=message.twist.twist
        rows.append(dict(stamp=stamp,elapsed=stamp-start,x=x,y=y,yaw=yaw,v=twist.linear.x,omega=twist.angular.z,
                         speed=math.hypot(twist.linear.x,twist.linear.y),distance=math.hypot(x-args.goal[0],y-args.goal[1]),
                         scan_age=now-sec(state['scan'].header.stamp),odom_age=now-stamp,
                         odom_fresh=time.monotonic()-state['odom_wall']<=.3,wall=time.monotonic(),fault_injected=injected))

    node.create_subscription(LaserScan,'/raw_scan',scan,qos_profile_sensor_data)
    node.create_subscription(Odometry,'/raw_odom',odom,qos_profile_sensor_data)
    node.create_subscription(Contacts,'/contact_audit',contact,100)
    node.create_subscription(UInt32,'/contact_audit/coverage',cover,100)
    node.create_subscription(String,'/fusion/decision',lambda m:decisions.append(json.loads(m.data)),100)
    node.create_subscription(String,'/fusion/gate_state',lambda m:gate.append(json.loads(m.data)),100)
    wall=time.monotonic()
    try:
        while time.monotonic()-wall<max(120,args.horizon*2+30):
            rclpy.spin_once(node,timeout_sec=.005);now=node.get_clock().now().nanoseconds/1e9
            if start is None:
                if state['odom'] is None or state['scan'] is None or state['coverage']!=5 or gp.get_subscription_count()<2:continue
                if now-sec(state['scan'].header.stamp)>.15 or now-sec(state['odom'].header.stamp)>.15:continue
                start=now;event.initial_distance=math.dist(pose_of(state['odom'])[:2],args.goal)
                goal=PoseStamped();goal.header.frame_id='odom';goal.header.stamp=node.get_clock().now().to_msg()
                goal.pose.position.x=args.goal[0];goal.pose.position.y=args.goal[1];gp.publish(goal);status='running';continue
            record(now);end=now
            if contacts.summary(start,now,['/contact_audit'])['contact_episodes']:
                status='contact_stop';break
            if args.fault!='none' and not injected and now-start>=3 and any(r['speed']>.03 for r in rows):
                injected=True;inject_wall=time.monotonic()
                if args.fault=='controller_stop':os.kill(pids['controller'],signal.SIGSTOP)
                if args.fault=='controller_kill':os.kill(pids['controller'],signal.SIGKILL)
                if args.fault=='gate_kill':os.kill(pids['gate'],signal.SIGKILL)
            if injected:
                elapsed=time.monotonic()-inject_wall
                if args.fault=='controller_stop' and elapsed>.8 and not released:
                    os.kill(pids['controller'],signal.SIGCONT);released=True
                if elapsed>=2.:status='fault_complete';break
            elif rows and rows[-1]['distance']<=.25 and rows[-1]['elapsed']<=args.horizon:
                status='arrived';arrival=rows[-1]['elapsed'];break
            if now-start>=args.horizon:status='timeout';break
        if status=='running':status='infrastructure_timeout'
        if status=='arrived':
            hold_start=node.get_clock().now().nanoseconds/1e9;hold_wall=time.monotonic()
            while node.get_clock().now().nanoseconds/1e9-hold_start<args.arrival_hold and time.monotonic()-hold_wall<args.arrival_hold*3+10:
                rclpy.spin_once(node,timeout_sec=.005);now=node.get_clock().now().nanoseconds/1e9;record(now);end=now
                if contacts.summary(start,now,['/contact_audit'])['contact_episodes']:status='contact_stop';break
                if now-hold_start>.6 and rows and (not hold or rows[-1]['stamp']>hold[-1]['stamp']):
                    hold.append(dict(stamp=rows[-1]['stamp'],speed=rows[-1]['speed'],omega=rows[-1]['omega'],fresh=rows[-1]['odom_fresh']))
            completed=args.arrival_hold==0 or end-hold_start>=args.arrival_hold-1e-6
            hold_passed=bool(completed and (args.arrival_hold==0 or (len(hold)>10 and all(v['speed']<.01 and abs(v['omega'])<.02 and v['fresh'] for v in hold))))
            if status=='arrived' and not hold_passed:status='arrival_rearmed'
    except Exception as exc:error=repr(exc);status='invalid'
    finally:
        relaying=False
        if injected and args.fault=='controller_stop' and not released:
            try:os.kill(pids['controller'],signal.SIGCONT)
            except ProcessLookupError:pass
        event_record=event.record();deadline=time.monotonic()+.2
        while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.005)
        cm=contacts.summary(start or 0.,end,['/contact_audit'])
        values=[v for stamp,v in coverage if (start or 0.)<=stamp<=end]
        cm['minimum_monitored_collisions']=min(values,default=0);cm['contact_coverage_verified'] &= bool(values and min(values)==5)
        if cm['contact_episodes']:status='contact_stop'
        route_valid=passed_openings(rows,task.get('route_openings',[])) if task else True
        if status=='arrived' and not route_valid:status='layout_bypass'
        interval=[r for r in rows if start is not None and r['stamp']>=start]
        odom_covered=bool(interval and interval[0]['stamp']-start<.3 and end-interval[-1]['stamp']<.3 and
                          all(r['odom_fresh'] and -1e-6<=r['odom_age']<=.3 for r in interval) and max(np.diff([r['stamp'] for r in interval]),default=0.)<.3)
        raw=[s for s in raw_scans if (start or 0.)<=s<=end];forwarded=[s for s in forwarded_scans if (start or 0.)<=s<=end]
        raw_covered=bool(raw and raw[0]-(start or 0.)<.3 and end-raw[-1]<.3 and max(np.diff(raw),default=0.)<.3)
        valid=bool(odom_covered and cm['contact_coverage_verified'] and raw_covered and error is None and status not in ('not_started','infrastructure_timeout','invalid'))
        active_decisions=[d for d in decisions if (start or 0.)<=d.get('frame_stamp',-1)<=end]
        result=summarize(rows,active_decisions,cm,status,args.horizon,arrival,hold_passed,event_record,raw,forwarded,end,valid)
        fault_stops=[r['wall']-inject_wall for r in rows if injected and r['wall']>=inject_wall and r['speed']<.01]
        fault_stop=min(fault_stops,default=None)
        result.update(status=status,trial_valid=valid,error=error,reached=status=='arrived',layout_route_valid=route_valid,arrival_elapsed_s=arrival,
                      startup_state=dict(ros_time_s=node.get_clock().now().nanoseconds/1e9,raw_scan_messages=len(raw_scans),
                                         scan_stamp_s=sec(state['scan'].header.stamp) if state['scan'] is not None else None,
                                         odom_stamp_s=sec(state['odom'].header.stamp) if state['odom'] is not None else None,
                                         monitored_collisions=state['coverage'],goal_subscribers=gp.get_subscription_count(),
                                         all_decision_messages=len(decisions),gate_messages=len(gate)),
                      arrival_hold_s=args.arrival_hold,arrival_hold_passed=hold_passed,sim_elapsed_s=end-start if start is not None else None,
                      contact_metrics=cm,odom_coverage_verified=odom_covered,raw_scan_coverage_verified=raw_covered,
                      fault=args.fault,fault_stop_wall_s=fault_stop,fault_stop_passed=(fault_stop is not None and fault_stop<=.6) if args.fault!='none' else None,
                      final_distance=rows[-1]['distance'] if rows else None,
                      world_odometry_motion=max((math.hypot(r['x']-rows[0]['x'],r['y']-rows[0]['y']) for r in rows),default=0.))
        for name,value in [('arrival_hold',hold),('result',result),('decisions',active_decisions),('contacts',contacts.events),('gate',gate),('degradation',event_record)]:
            (out/(name+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
        if rows:
            with (out/'trajectory.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        node.destroy_node();rclpy.shutdown();print(result,flush=True)

if __name__=='__main__':main()
