"""Explicit model alternatives. No automatic fallback or online learning."""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
from .core import Command
ROOT=Path(__file__).resolve().parents[1]
MECHANISM_PROFILES={
    'ours_mech_plain_turn':'C',
    'ours_mech_no_continuous_tangent':'T',
    'ours_mech_neural_history_reset':'N',
}

def neural_resource_name(profile):
    if profile=='ours_neural_none':return 'none'
    if profile.startswith('ours_neural_shuffled_'):return 'shuffled_'+profile.rsplit('_',1)[1]
    if profile=='ours_neural_v9' or profile in MECHANISM_PROFILES:return 'original'
    return None

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def native_binding():
    paths=list((ROOT/'vendor/chen/malecns_nav/brain').glob('*.py'))+list((ROOT/'vendor/chen/connectome_cache/malecns_v1.0_ei').glob('*'))+[ROOT/'vendor/chen/config/real_graph_params.json',ROOT/'profiles/chen_calibrated.json']
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths) if p.is_file()}

class Native:
    def __init__(self):
        expected=json.loads((ROOT/'profiles/native_binding.json').read_text())
        if native_binding()!=expected:raise ValueError('Native graph/model/calibration binding mismatch; explicit recalibration required')
        sys.path.insert(0,str(ROOT/'vendor/chen'))
        from malecns_nav.brain import Brain,BrainConfig
        from malecns_nav.brain.lif import LIFParams
        from malecns_nav.brain.decoders import DecoderParams
        data=json.loads((ROOT/'profiles/chen_calibrated.json').read_text())
        data['cache_dir']=str(ROOT/'vendor/chen/connectome_cache/malecns_v1.0_ei')
        data['lif']=LIFParams(**data['lif']);data['decoder']=DecoderParams(**data['decoder'])
        self.brain=Brain(BrainConfig(**data))
        if self.brain.cx.source.lower().find('synthetic')>=0:raise ValueError('Real native profile rejects synthetic graph')
    def reset(self):self.brain.reset()
    def command(self,ranges,angles,pose,goal):
        q=self.brain.step(ranges,angles,pose[2],math.atan2(goal[1]-pose[1],goal[0]-pose[0]),.05)
        return Command(float(q.v),float(q.w)),q.debug
    def close(self):pass

class Ours:
    def __init__(self, neural=False, csr=False, graph="original", graph_seed=0, mechanism='off'):
        from .controller_model import HostedBrain
        import rclpy
        if not rclpy.ok():rclpy.init()
        options=dict(goal_x=0.,goal_y=0.,goal_active=False,goal_tolerance=.25,v_max=.15,w_max=1.,sensor_mode='lidar',lidar_range=3.5,world_guidance=False,ablation_mode='direct',online_learning=False,online_evaluation=False,online_speed_selection=False,plastic_readout_gain=0.,primary_turn_mode='analytic',primary_pair_reference=False,sampling_mode='latest',command_audit=False)
        if neural:options.update(neuron_model='lif',matrix_mode='csr',lif_engine='cpp',shuffle_scope='rate_only',primary_turn_mode='neural',primary_pair_reference=True,primary_turn_artifact=str(ROOT/'experiments/frozen_v9/signal_checks/original_runtime.npz'))
        if graph not in ('original','shuffled','none') or (not neural and graph!='original'):raise ValueError('Unsupported graph intervention')
        if graph=='shuffled':options.update(connectome_mode='shuffled',shuffle_seed=int(graph_seed),primary_turn_artifact=str(ROOT/f'experiments/frozen_v9/signal_checks/shuffled_{graph_seed}_runtime.npz'))
        if graph=='none':options.update(recurrence_mode='none',primary_turn_artifact=str(ROOT/'experiments/frozen_v9/signal_checks/none_runtime.npz'))
        if csr:options['matrix_mode']='csr'
        options['mechanism_intervention']=mechanism
        HostedBrain.overrides=options;self.brain=HostedBrain();self.frame=None;self.source_time=0.;self.goal=None
        if neural:
            b=self.brain
            b.get_logger().info('Mechanism initialization: '+json.dumps(dict(
                intervention=mechanism,readout=Path(options['primary_turn_artifact']).name,
                feature_mode=b.primary_readout.feature_mode,observer_tau=b.primary_readout.observer_tau,
                graph=b.P['connectome_mode'],recurrence=b.P['recurrence_mode'],
                stage_s=b.dt,model_time_per_tick_s=2*b.dt,
                continuous_tangent=mechanism!='T',legacy_detour=True,
                progress_recovery=b.P['progress_recovery'],recovery_policy=b.P['recovery_policy'])))
        from rclpy.time import Time
        self.brain.get_clock=lambda:type('SourceClock',(),{'now':lambda _:Time(nanoseconds=int(self.source_time*1e9))})()
    def reset(self):
        self.brain.net.reset()
        for name in ['no_visual_net','primary_reference']:
            net=getattr(self.brain,name,None)
            if net is not None:net.reset()
        self.goal=None
        for name in ['stuck_t','detour_t','detour','turn_side','w_filt','last_v','last_primary_turn']:setattr(self.brain,name,0.)
        self.brain.pi_goal=None;self.brain.last_pos=None;self.brain.prev_prox=None;self.brain.lc4_trace=None;self.brain.reached=False
        self.brain.navigation_status=type(self.brain.navigation_status)()
    def set_goal(self,goal):
        from geometry_msgs.msg import PoseStamped
        msg=PoseStamped();msg.header.frame_id='odom';msg.pose.position.x=float(goal[0]);msg.pose.position.y=float(goal[1]);self.brain.on_goal_set(msg);self.goal=tuple(goal)
    def configure_limits(self,limits):
        self.brain.P["goal_tolerance"]=limits.goal_tolerance
        self.brain.P["v_max"]=limits.max_v
        self.brain.P["w_max"]=limits.max_w
    def observe(self,frame):self.frame=frame;self.source_time=frame.stamp
    def command(self,ranges,angles,pose,goal):
        from sensor_msgs.msg import LaserScan
        if self.frame is None:raise ValueError('An actual timestamped frame is required')
        if self.goal!=tuple(goal):self.set_goal(goal)
        if len(angles)<2 or not np.allclose(np.diff(angles),np.diff(angles)[0]):raise ValueError('Ours profile requires uniform scan angles')
        b=self.brain;f=self.frame;b.pos=np.array(pose[:2]);b.heading=pose[2];b.speed=f.measured_twist[0];b.speed_y=0.;b.omega_meas=f.measured_twist[1];b.have_odom=True;b.sensor_stamps=dict(odom=f.odom_stamp,scan=f.scan_stamp)
        from .degradation import missing_sectors
        b.visual_missing_sectors=missing_sectors(np.deg2rad(angles),f.planned_missing) if f.planned_missing is not None else []
        b.io.visual_missing_sectors=b.visual_missing_sectors
        scan=LaserScan();scan.angle_min=float(np.deg2rad(angles[0]));scan.angle_max=float(np.deg2rad(angles[-1]));scan.angle_increment=float(np.deg2rad(angles[1]-angles[0]));scan.range_min=f.range_min;scan.range_max=f.range_max;ns=int(f.scan_stamp*1e9);scan.header.stamp.sec=ns//10**9;scan.header.stamp.nanosec=ns%10**9;scan.ranges=ranges.tolist();b.scan=scan;b.pub.last=None;b.control();q=b.pub.last
        if q is None:raise RuntimeError('Model did not emit a command')
        return Command(float(q.linear.x),float(q.angular.z)),getattr(b,'last_control',{})
    def close(self):self.brain.destroy_node()

def create(profile, dwa_preset='balanced'):
    if profile in MECHANISM_PROFILES:return Ours(neural=True,mechanism=MECHANISM_PROFILES[profile])
    if profile=='dwa_local':
        from .dwa import DWAPolicy
        return DWAPolicy(dwa_preset)
    if profile=='chen_native':return Native()
    if profile=='ours_analytic_fast':
        from .rate_accel import attach
        model=Ours(csr=True)
        for name in ['net','no_visual_net']:
            net=getattr(model.brain,name,None)
            if net is not None:attach(net)
        return model
    if profile.startswith('ours_neural_shuffled_'):
        seed=int(profile.rsplit('_',1)[1])
        if seed not in (101,202,303):raise ValueError('Unqualified shuffled graph seed')
        return Ours(neural=True,graph='shuffled',graph_seed=seed)
    if profile=='ours_neural_none':return Ours(neural=True,graph='none')
    if profile=='simple':
        from .simple import SimplePolicy
        return SimplePolicy()
    if profile in ('ours_analytic','ours_analytic_csr','ours_neural_v9'):return Ours(profile=='ours_neural_v9',profile=='ours_analytic_csr')
    raise ValueError('Unknown model profile: '+profile)
