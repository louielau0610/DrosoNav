"""ROS2 节点：用果蝇连接组网络控制差速小车。

按模式订阅双眼相机或 /scan，并用 /odom 更新路径积分，发布 /cmd_vel。
神经网络与二维仿真用的是同一套代码（neural/），保证仿真与上机行为一致。

感知 → 神经 → 决策的对应关系：
  /odom 的朝向        → EPG 罗盘群体（按原扇体桥柱编号的余弦调谐注入）
  /scan 的接近度与膨胀 → LC4 / LPLC2（按突触质心排序得到的视野方位）
  目标方向            → 独立 PathIntegrator.mem 解码；可选世界引导改为中间目标
  障碍方向            → LC4 活动偏差群体向量；DNp01 参与排斥，MDN 参与后退
  主转向              → CXSteering.motor(里程计朝向, 合成目标)，不是整网 DNa02 差
  /cmd_vel            → 主转向经滤波/规则修正；线速度由距离、感觉和后退规则生成
  正常导航一轮两次 net.step：默认控制 50 ms，主网络模型时间累计 100 ms。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
import hashlib
import math
import os
import pathlib
import signal
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import ColorRGBA, Float32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray
from malecns_control.world_nav import WorldGuide

def _find_neural_dir():
    """定位 neural/ 目录：优先环境变量，其次从本文件向上搜索，最后回退到默认路径。
    colcon 安装后本文件是副本，不能按固定层级数往上取。"""
    env = os.environ.get("MALECNS_ROOT")
    cands = [pathlib.Path(env) / "neural"] if env else []
    p = pathlib.Path(__file__).resolve()
    cands += [a / "neural" for a in p.parents]
    cands.append(pathlib.Path.home() / "malecns-ros2" / "neural")
    for c in cands:
        if (c / "connectome_net.py").exists():
            return c
    raise RuntimeError("找不到 neural/ 目录，可设置环境变量 MALECNS_ROOT 指向项目根")


sys.path.insert(0, str(_find_neural_dir()))
from circuit_io import CircuitIO          # noqa: E402
from cx_steering import CXSteering       # noqa: E402
from dvs_encoder import DVSPair          # noqa: E402
from path_integrator import PathIntegrator  # noqa: E402
from connectome_net import Connectome     # noqa: E402
from network_timing_audit import NetworkTimingAudit
from navigation_status import NavigationStatus
from network_factory import make_network
from control_ablation import MODES, select_readout
from motion_diagnostics import motion_diagnostics
from mdn_gate import MDNGate
from rear_guard import guard_reverse
from progress_recovery import ProgressRecovery
from recovery_window_memory import RecoveryWindowMemory
from recovery_handoff import RecoveryHandoff
from handoff_monitor import HandoffMonitor
from recovery_tracking import stable_target, alignment_omega
from recovery_feasibility import POLICIES as FEASIBLE_POLICIES, FeasibleRecovery, feasible_target
from scoped_recovery import (ScopedRecovery, choose_heading, full_profile,
                             corridor_distance, choose_corridor, recovery_velocity)
from vision_safety import VisionSafety     # noqa: E402


from timestamp_sampler import TimestampSampler
from reverse_decision import ReverseDecision
from near_reverse import NearReverse


class FlyBrain(Node):
    def __init__(self):
        super().__init__("fly_brain")
        p = self.declare_parameters("", [
            ("goal_x", 2.0), ("goal_y", 0.0), ("goal_active", True),
            ("goal_queue", "[]"),   # 待依次前往的目标点 JSON：[[x1,y1], [x2,y2], ...]
            ("v_max", 0.18), ("w_max", 1.6),
            ("lidar_range", 1.5), ("rate_hz", 20.0),
            ("sampling_mode", "latest"), ("sampling_lockstep", False), ("sampling_delay_s", .05), ("goal_start_sim_s", 0.),
            ("gain", 20.0), ("norm_k", 2.0), ("neuron_model", "rate"), ("matrix_mode", "dense"),
            ("online_reward_mode", "legacy"), ("online_credit_mode", "legacy"), ("online_learning", False), ("online_weight_learning", True), ("online_speed_selection", True),
            ("online_persistence", True), ("online_checkpoint", str(_find_neural_dir().parent / "logs/online_learning/weights.npz")),
            ("plastic_readout_gain", 0.0), ("plastic_readout_mode", "opponent"), ("research_trace_path", ""), ("online_save_interval_s", 30.0), ("online_evaluation", False), ("online_audit_dir", ""),
            ("primary_turn_mode", "analytic"), ("primary_turn_artifact", ""),
            ("primary_learning_control", "normal"), ("lif_engine", "numpy"), ("command_audit", False),
            ("primary_pair_reference", False),
            ("mechanism_intervention", "off"),
            ("network_time_policy", "legacy_100ms"), ("network_timing_full_input", False),
            ("ablation_mode", "full"), ("recurrence_mode", "full"),
            ("connectome_mode", "original"), ("shuffle_seed", 0),
            ("shuffle_scope", "all"),
            ("heading_drive", 60.0), ("visual_drive", 0.6),
            ("goal_tolerance", 0.32), ("mdn_reverse", 0.08),
            ("mdn_persistence", 0.0), ("mdn_decision_debounce", False), ("near_decision_hysteresis", False), ("rear_guard", False), ("progress_recovery", False), ("progress_window_memory", False), ("recovery_handoff", False), ("handoff_monitor", False), ("recovery_policy", "legacy"),
            ("sensor_mode", "lidar"), ("pure_vision", False),
            ("dvs_scale", 0.06), ("dvs_threshold", 0.15),
            ("obstacle_weight", 2.0), ("slow_factor", 0.8), ("pfl3_drive", 8.0), ("reverse_dist", 0.28), ("stuck_time", 4.0), ("detour_time", 6.0), ("pi_mode", "odom"),
            ("viz_frame", "odom"), ("viz_hz", 10.0), ("dvs_image_scale", 3),
            ("world_guidance", False), ("world_sdf", ""),
        ])
        self.P = {x.name: x.value for x in p}
        self.neural_reset_count = 0
        self.primary_reference = None
        if self.P['primary_pair_reference'] and self.P['primary_turn_mode'] != 'neural':
            raise ValueError('Paired primary reference requires neural mode')
        if self.P['primary_turn_mode'] not in ('analytic', 'neural', 'simple', 'linear'):
            raise ValueError('Unknown primary_turn_mode')
        if self.P['primary_turn_mode'] != 'analytic' and self.P['plastic_readout_gain'] != 0:
            raise ValueError('Primary-turn comparison forbids additive experimental residual')
        if self.P['primary_turn_mode'] in ('neural', 'linear') and not self.P['primary_turn_artifact']:
            raise ValueError('Fitted primary turn requires an explicit artifact')
        self.mdn_gate = MDNGate(self.P["mdn_persistence"])
        self.reverse_decision = ReverseDecision()
        self.near_reverse = NearReverse()
        self.progress_watch = RecoveryWindowMemory() if self.P["progress_window_memory"] else ProgressRecovery()
        self.handoff_watch = HandoffMonitor()
        self.scoped_recovery = (RecoveryHandoff() if self.P["recovery_handoff"] else FeasibleRecovery()) if self.P["recovery_policy"] in FEASIBLE_POLICIES else ScopedRecovery()
        self.sampling_frame = {}
        self.live_scan = None
        self.live_odom = None
        self.sampler = None
        if self.P["sampling_mode"] not in ("latest", "timestamped"):
            raise ValueError("Unknown sampling_mode")
        if self.P["sampling_mode"] == "timestamped":
            if self.P["sensor_mode"] != "lidar" or self.P["pure_vision"] or self.P["world_guidance"]:
                raise ValueError("Timestamped sampling currently requires lidar without world guidance")
            self.sampler = TimestampSampler(1./self.P["rate_hz"], self.P["sampling_delay_s"])
        from reward_ablation import MODES as REWARD_MODES
        if self.P["online_reward_mode"] not in REWARD_MODES:raise ValueError("Unknown online reward mode")
        from plastic_readout import validate_gain
        validate_gain(self.P["plastic_readout_gain"], self.P["neuron_model"], self.P["recurrence_mode"])
        if self.P["online_credit_mode"] not in ("legacy","warm","motor"):raise ValueError("Unknown online credit mode")
        if self.P["plastic_readout_mode"] not in ("opponent","goal_error","goal_current"):raise ValueError("Unknown plastic readout mode")
        if self.P["plastic_readout_mode"]=="goal_current" and self.P["neuron_model"]!="lif":raise ValueError("Current readout requires formal LIF")
        if self.P["online_credit_mode"]=="motor" and (self.P["plastic_readout_mode"]!="goal_current" or self.P["plastic_readout_gain"]<=0):
            raise ValueError("Motor credit requires positive goal_current readout")
        self.sensor_stamps = {}
        self.initial_control_state = {}
        self.recovery_target_switch_at = 0.0
        if self.P["recovery_policy"] not in ("legacy", "scoped_heading", "scoped_corridor", "scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES):
            raise ValueError("Unknown recovery_policy")
        self.ablation_mode = self.P["ablation_mode"]
        if self.ablation_mode not in MODES:
            raise ValueError(f"ablation_mode must be one of {MODES}")
        if self.ablation_mode == "direct" and (
                self.P["sensor_mode"] != "lidar" or self.P["pi_mode"] != "odom"
                or self.P["world_guidance"] or self.P["pure_vision"]):
            raise ValueError("direct comparison requires lidar, odom PI, no world guidance")
        self.pure_vision = bool(self.P["pure_vision"])
        if self.pure_vision and (self.P["sensor_mode"] != "dvs" or self.P["world_guidance"]):
            raise ValueError("pure_vision requires DVS input and WORLD_GUIDANCE=0")

        self.get_logger().info("加载 male-cns 连接组 …")
        if self.P["shuffle_scope"] not in ("all", "rate_only"):
            raise ValueError("shuffle_scope must be all or rate_only")
        self.rate_conn = Connectome(mode=self.P["connectome_mode"], seed=self.P["shuffle_seed"])
        self.conn = (Connectome() if self.P["shuffle_scope"] == "rate_only" else self.rate_conn)
        self.get_logger().info("递归连接结构：" + str({k:v for k,v in self.rate_conn.structure_audit.items() if k not in ('original_sha256','matrix_sha256')}))
        self.get_logger().info("连接结构：" + str({k:v for k,v in self.conn.structure_audit.items() if k not in ('original_sha256','matrix_sha256')}))
        self.io = CircuitIO(self.conn)
        if self.P["recurrence_mode"] == "none" and self.P["shuffle_scope"] != "rate_only":
            raise ValueError("No recurrence requires rate_only to freeze calibration and CX/PI")
        self.net = make_network(self.rate_conn, lif_engine=self.P["lif_engine"], model=self.P["neuron_model"], matrix_mode=self.P["matrix_mode"], gain=self.P["gain"], norm_k=self.P["norm_k"],
                               recurrence_mode=self.P["recurrence_mode"])
        # 激光代理视觉模式的同构无感觉回路：接收相同的罗盘/目标输入，
        # 用两路活动差消除转头造成的非视觉基线漂移。
        self.no_visual_net = (make_network(self.rate_conn, lif_engine=self.P["lif_engine"], model=self.P["neuron_model"], matrix_mode=self.P["matrix_mode"], gain=self.P["gain"],
                                          norm_k=self.P["norm_k"], recurrence_mode=self.P["recurrence_mode"])
                              if self.P["sensor_mode"] == "lidar" and
                              not self.P["world_guidance"] else None)
        # 中央复合体转向环路：输入模式按已验证模型（Stone 2017；Nature 2024 的
        # PFL3 机制），连线取自 MaleCNS 连接组。主转向使用 CXSteering 的解析读出，
        # 整网 DNa02 差用于对照，并在目标与排斥抵消时选边。
        self.cx = CXSteering(self.conn)
        self.primary_readout = None
        if self.P['primary_turn_mode'] == 'neural':
            if self.P['neuron_model'] != 'lif' or self.P['shuffle_scope'] != 'rate_only':
                raise ValueError('Neural primary pilot requires lif and frozen original encoding')
            from primary_readout import PrimaryReadout
            self.primary_readout = PrimaryReadout(self.P['primary_turn_artifact'], self.rate_conn)
            if self.primary_readout.recurrence_mode != self.P['recurrence_mode']:raise ValueError('Primary recurrence mismatch')
            if self.primary_readout.feature_mode in ('state_ema', 'rates_voltage_ema') and self.primary_readout.observer_tau != self.net.VOLTAGE_OBSERVER_TAU:
                raise ValueError('Primary readout observer timescale mismatch')
        elif self.P['primary_turn_mode'] == 'linear':
            from primary_readout import RawLinearReadout
            self.primary_readout = RawLinearReadout(self.P['primary_turn_artifact'])
        # 路径积分：目标向量存在独立的 mem 数组里，使用连接组推导的 hDelta 相位。
        # 目标坐标只在设定时读一次，之后导航不再依赖绝对定位。
        self.pi = PathIntegrator(self.conn, epg_phase=self.cx.epg_phase, epg_idx=self.cx.epg)
        self.pi_goal = None          # 记忆对应的目标点，用于检测目标变更
        self.pi_last_t = None
        self.pi_heading = 0.0        # 罗盘读出的朝向，首个周期前先置零
        self.last_pos = None
        self.speed = 0.0

        # rate_only freezes baseline/readout calibration as well as IO/CX/PI.
        runtime_net = self.net
        if self.P["shuffle_scope"] == "rate_only":
            self.net = make_network(self.conn, lif_engine=self.P["lif_engine"], model=self.P["neuron_model"], matrix_mode=self.P["matrix_mode"], gain=self.P["gain"], norm_k=self.P["norm_k"])

        # 记录无感觉刺激时的基线活动。子网络的递归结构会让各群体停在一个非零基线上，
        # 有意义的信号是相对基线的偏差，所有读出都按偏差解释。
        base_ext = self.io.external_input(0.0, 0.0, None,
                                          heading_drive=self.P["heading_drive"], goal_drive=0.0)
        self.net.step(base_ext, n=400)
        self.baseline = self.net.r.copy()
        self.net.reset()
        if self.no_visual_net is not None:
            self.no_visual_net.reset()
        self.mdn = self.conn.of_type("MDN")
        self.lc4_diag = self.conn.of_type("LC4")

        # 标定转向读出：在无障碍条件下给出目标偏左 90° 与偏右 90° 两种输入，
        # 量出 DNa02 左右差的幅度与中点，之后用它把读出归一化到 ±1。
        self.steer_mid, self.steer_span = self._calibrate_steering()
        self.get_logger().info(
            f"转向读出标定：中点 {self.steer_mid:+.3f}，幅度 {self.steer_span:.3f}；"
            f"路径积分柱 {len(self.pi.hd)} 个（hDelta），PFN 柱 {len(self.pi.pfn)} 个")
        self.get_logger().info(
            f"网络就绪：{self.conn.n} 个神经元，{int((self.conn.syn > 0).sum())} 条连接，"
            f"数据集 {self.conn.dataset}；已记录基线活动")

        self.net = runtime_net
        self.net.reset()
        if self.P['primary_pair_reference']:
            self.primary_reference = make_network(self.rate_conn, lif_engine=self.P["lif_engine"], model='lif', matrix_mode='csr',
                gain=self.P['gain'], norm_k=self.P['norm_k'], recurrence_mode=self.P['recurrence_mode'])
        self.weight_checkpoint = None
        self.checkpoint_timer = None
        self.learner = None
        self.weight_state = None
        self.checkpoint_loaded = False
        if self.P["online_evaluation"] and self.P["online_learning"]:
            raise ValueError("online_evaluation and online_learning are mutually exclusive")
        if self.P["online_learning"] or self.P["online_evaluation"]:
            if self.P["neuron_model"] != "lif" or self.P["recurrence_mode"] != "full":
                raise ValueError("online_learning requires formal lif with full recurrence")
            from online_learning import OnlineLearning
            learner_args=(self.net,self.cx.pfl3,self.P["online_weight_learning"],self.P["online_speed_selection"],self.P["online_reward_mode"],self.P["v_max"],self.P["w_max"])
            if self.P['primary_turn_mode'] == 'neural':
                if self.P['online_credit_mode'] != 'legacy':
                    raise ValueError('Primary R-STDP comparison uses common legacy eligibility')
                from primary_learning import PrimaryControlledLearning
                self.learner = PrimaryControlledLearning(*learner_args,
                    control=self.P['primary_learning_control'], seed=self.P['shuffle_seed'])
            elif self.P["online_credit_mode"]=="legacy":self.learner=OnlineLearning(*learner_args)
            else:
                from credit_alignment import AlignedLearning
                self.learner=AlignedLearning(*learner_args,credit_mode=self.P["online_credit_mode"],cx=self.cx,readout_mode=self.P["plastic_readout_mode"])
            self.weight_state = self.learner
            if self.P["online_evaluation"]:
                self.weight_state.weight_learning = False
                self.weight_state.speed_selection = False
                self.learner = None  # Evaluation has no pulse hook or reward/strategy updates.
            else:
                self.net.online_learning = self.learner
            if self.P["online_persistence"]:
                from weight_checkpoint import WeightCheckpoint
                interval = float(self.P["online_save_interval_s"])
                if not math.isfinite(interval) or interval <= 0 or not self.P["online_checkpoint"].strip():
                    raise ValueError("Checkpoint path must be nonempty and save interval positive/finite")
                context = {k: self.P[k] for k in (
                    "neuron_model", "recurrence_mode", "gain", "norm_k", "network_time_policy",
                    "connectome_mode", "shuffle_seed", "shuffle_scope", "sensor_mode", "pure_vision",
                    "heading_drive", "visual_drive", "pfl3_drive", "v_max", "w_max",
                    "rate_hz", "ablation_mode", "sampling_mode", "sampling_delay_s")}
                if self.P["plastic_readout_gain"]:
                    context["plastic_readout_gain"] = self.P["plastic_readout_gain"]
                    context["plastic_readout_version"] = 1
                if self.P["online_reward_mode"]!="legacy":
                    context["online_reward_mode"]=self.P["online_reward_mode"]
                    context["reward_ablation_version"]=1
                if self.P["online_credit_mode"]!="legacy":
                    context["online_credit_mode"]=self.P["online_credit_mode"];context["credit_alignment_version"]=1
                if self.P["plastic_readout_mode"]!="opponent":
                    context["plastic_readout_mode"]=self.P["plastic_readout_mode"];context["goal_readout_version"]=1
                if self.P['primary_turn_mode'] != 'analytic':
                    context['primary_turn_mode'] = self.P['primary_turn_mode']
                    context['primary_pair_reference'] = self.P['primary_pair_reference']
                    context['primary_turn_artifact_sha256'] = (hashlib.sha256(
                        pathlib.Path(self.P['primary_turn_artifact']).read_bytes()).hexdigest()
                        if self.P['primary_turn_artifact'] else 'analytic_sine_v1')
                context["neuron_order_sha256"] = hashlib.sha256(
                    json.dumps(self.rate_conn.neurons, sort_keys=True).encode()).hexdigest()
                self.weight_checkpoint = WeightCheckpoint(self.weight_state, self.P["online_checkpoint"], context,
                                                          read_only=self.P["online_evaluation"])
                try:
                    loaded = self.weight_checkpoint.load()
                    if self.P["online_evaluation"] and not loaded:
                        raise ValueError("Frozen evaluation requires an existing checkpoint")
                    self.checkpoint_loaded = loaded
                except Exception:
                    self.weight_checkpoint.close()
                    raise
                self.get_logger().info(f"在线权重检查点：{'已加载' if loaded else '首次运行，使用原始权重'} {self.weight_checkpoint.path}")
                if not self.P["online_evaluation"]:
                    self.checkpoint_timer = self.create_timer(
                        interval, self.save_online_weights, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.write_weight_audit("startup")
        self.heading = 0.0
        self.pos = np.zeros(2)
        self.have_odom = False
        self.prev_prox = None
        self.scan = None
        self.reached = False
        self.w_filt = 0.0        # 角速度低通，抑制指令抖动
        self.stuck_t = 0.0       # 卡住计时
        self.detour = 0.0        # 绕行目标的临时偏转角
        self.detour_t = 0.0
        self.turn_side = 0.0     # 回避转向的记忆，带迟滞，避免左右反复横跳
        self.vision_safety = VisionSafety()
        self.lc4_trace = None    # LC4 短时活动痕迹：停住后 DVS 无新事件时仍保留障碍侧别
        self.guide = WorldGuide(self.P["world_sdf"]) if self.P["world_guidance"] else None
        self.route = []
        self.guide_ticks = 0

        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=5,
                         reliability=QoSReliabilityPolicy.BEST_EFFORT,
                         durability=QoSDurabilityPolicy.VOLATILE)
        if not self.pure_vision:
            self.create_subscription(LaserScan, "scan", self.on_scan, 10 if self.sampler else qos)
        # 视觉模式：两只朝外张开的相机各覆盖一侧半视野，事件由帧差分生成。
        # 普通 DVS 模式保留激光安全层；pure_vision 模式不订阅激光。
        # 事件编码器总是运行：sensor_mode=dvs 时它是神经输入，
        # sensor_mode=lidar 时它只产生 RViz 里的事件图像，不参与控制。
        self.sensor_dvs = self.P["sensor_mode"] == "dvs"
        self.dvs = DVSPair(threshold=self.P["dvs_threshold"], scale=self.P["dvs_scale"])
        self.dvs_out = None
        self.img = {"left": None, "right": None}
        for side in ("left", "right"):
            self.create_subscription(
                Image, f"/eye_{side}/cam/image_raw",
                lambda m, s=side: self.on_image(m, s), qos)
        self.get_logger().info("感觉输入：双相机事件流（不订阅激光）" if self.pure_vision else
                               "感觉输入：双相机事件流（激光雷达降级为安全层）" if self.sensor_dvs
                               else "感觉输入：激光雷达（事件相机只用于可视化）")
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        # RViz PointTool（或任意客户端）点地发来的目标点：与 ros2 param set 等价，
        # 会写回 goal_x/goal_y 参数并激活导航，路径积分记忆随之重置。
        self.create_subscription(PoseStamped, "fly_brain/set_goal", self.on_goal_set, 10)
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        if self.P["command_audit"]:
            from command_audit import AuditPublisher
            self.pub=AuditPublisher(self,self.pub)
        self.pub_guard = self.create_publisher(String, "/fly_brain/rear_guard", 10)
        self.pub_sampling = self.create_publisher(String, "/fly_brain/sampling", 10)
        self.pub_sampling_wait = self.create_publisher(String, "/fly_brain/sampling_wait", 10)
        self.last_sampling_wait = None
        # 供 RViz 观察的神经活动：[EPG 解码朝向, 障碍方位, DNa02 左, DNa02 右, DNp01]
        self.pub_dbg = self.create_publisher(Float32MultiArray, "fly_brain/state", 10)

        # ---- RViz 可视化 ----
        # 轨迹、起点终点、以及神经回路里几个关键向量，都发成标准消息，
        # 这样不用改控制逻辑就能在 RViz 里看到「机器人当前在想什么」。
        self.frame = self.P["viz_frame"]
        self.pub_path = self.create_publisher(Path, "fly_brain/path", 10)
        self.pub_mark = self.create_publisher(MarkerArray, "fly_brain/markers", 10)
        self.pub_navigation_status = self.create_publisher(MarkerArray, "fly_brain/navigation_status", 10)
        self.navigation_status = NavigationStatus()
        self.navigation_motion_text = "v+0.00\nw+0.00"
        self.pub_eye = {side: self.create_publisher(Image, f"fly_brain/dvs_{side}", 5)
                        for side in ("left", "right")}
        self.pub_eye_pair = self.create_publisher(Image, "fly_brain/dvs_pair", 5)
        self.path = Path()
        self.path.header.frame_id = self.frame
        self.start_pos = None          # 本段导航的起点，目标变更时重置
        self.viz_every = max(1, int(round(self.P["rate_hz"] / max(self.P["viz_hz"], 1.0))))
        self.tick = 0

        self.dt = 1.0 / self.P["rate_hz"]
        NetworkTimingAudit(self.dt, self.P["network_time_policy"]).steps(self.net.dt)
        self.create_timer(self.dt/5 if self.sampler else self.dt, self.control)
        self.create_timer(0.2, self.publish_navigation_status)
        self.research_trace = None
        if self.P["research_trace_path"]:
            if self.P["sensor_mode"] != "lidar" or self.pure_vision or self.sampler is not None:
                raise ValueError("Research trace currently requires lidar/latest")
            from research_trace import ControlTrace, RecordingPublisher
            self.research_trace = ControlTrace(self.P["research_trace_path"], self.P)
            self.pub = RecordingPublisher(self.pub)
            if self.learner is not None:
                self.learner.record_events = True

    def _calibrate_steering(self):
        vals = []
        for rel in (-math.pi / 2, math.pi / 2):
            self.net.reset()
            ext = self.io.external_input(0.0, 0.0, None,
                                         heading_drive=self.P["heading_drive"], goal_drive=0.0)
            ext[self.cx.pfl3] += self.P["pfl3_drive"] * self.cx.drive(0.0, rel)
            self.net.step(ext, n=300)
            o = self.io.readout(self.net)
            vals.append(o["dna02_R"] - o["dna02_L"])
        self.net.reset()
        mid = 0.5 * (vals[0] + vals[1])
        span = max(abs(vals[1] - vals[0]) / 2.0, 1e-6)
        return mid, span

    # ---- 回调 ----
    def on_scan(self, msg: LaserScan):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if self.sampler:
            self.sampler.add_scan(stamp,msg)
            if stamp<self.sensor_stamps.get("scan",-float("inf")):return
        self.scan = msg
        self.live_scan = msg
        self.sensor_stamps["scan"] = stamp
        if self.sampler and self.P["sampling_lockstep"]:self.control()

    def on_image(self, msg: Image, side: str):
        self.sensor_stamps[side] = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        a = np.frombuffer(msg.data, dtype=np.uint8)
        if self.img[side] is None:
            self.get_logger().info(f"{side} eye camera ready: {msg.width}x{msg.height} {msg.encoding}")
        self.img[side] = a.reshape(msg.height, msg.width, -1)

    def on_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        heading=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y**2+q.z**2))
        pos=np.array([msg.pose.pose.position.x,msg.pose.pose.position.y])
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        state=(float(pos[0]),float(pos[1]),heading,float(msg.twist.twist.linear.x),float(msg.twist.twist.linear.y),float(msg.twist.twist.angular.z))
        if self.sampler:
            self.sampler.add_odom(stamp,state)
            if stamp<self.sensor_stamps.get("odom",-float("inf")):return
        self.heading=heading;self.pos=pos;self.have_odom=True
        self.sensor_stamps["odom"]=stamp
        self.speed=state[3];self.speed_y=state[4];self.omega_meas=state[5]
        self.live_odom=state
        if self.sampler and self.P["sampling_lockstep"]:self.control()

    def on_goal_set(self, msg: PoseStamped):
        """外部目标设定（RViz SetGoal 工具 / ros2 topic pub / 导航栈式接口）。
        坐标以消息 frame 为准：默认 odom 系与参数坐标约定一致。
        单点设定会清空既有队列（点击即重新指向）。"""
        x, y = float(msg.pose.position.x), float(msg.pose.position.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        self.set_parameters([
            Parameter('goal_x', rclpy.Parameter.Type.DOUBLE, x),
            Parameter('goal_y', rclpy.Parameter.Type.DOUBLE, y),
            Parameter('goal_active', rclpy.Parameter.Type.BOOL, True),
            Parameter('goal_queue', rclpy.Parameter.Type.STRING, "[]"),
        ])
        self.get_logger().info(f"收到外部目标设定 ({x:.2f}, {y:.2f})，队列已清空")

    # ---- 主循环 ----
    def safety_scan(self):
        return self.live_scan if self.sampler else self.scan

    def physical_state(self):
        if self.sampler and self.live_odom is not None:
            x,y,h,vx,vy,w=self.live_odom
            return np.array([x,y]),h,vx,vy,w
        return self.pos,self.heading,self.speed,getattr(self,"speed_y",0.),getattr(self,"omega_meas",0.)

    def sampling_wait(self, now, reason):
        packet=dict(sim_s=now,reason=reason,odom_stamp=self.sensor_stamps.get('odom'),scan_stamp=self.sensor_stamps.get('scan'),last_source_time=self.sampler.last)
        if packet != self.last_sampling_wait:
            self.pub_sampling_wait.publish(String(data=json.dumps(packet)))
            self.last_sampling_wait=packet

    def save_online_weights(self):
        if self.weight_checkpoint is not None and not self.P["online_evaluation"]:
            try:
                if self.weight_checkpoint.save():
                    self.get_logger().info(f"在线权重已保存：{self.weight_checkpoint.path} UTC={self.weight_checkpoint.last_save_utc}")
            except Exception as error:
                self.get_logger().error(f"在线权重保存失败（现有检查点保留）：{error}")

    def write_weight_audit(self, stage):
        state = getattr(self, "weight_state", None)
        folder = self.P["online_audit_dir"]
        if not folder:
            return
        if state is None:
            folder=pathlib.Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
            nets={k:getattr(self,k) for k in ["net","no_visual_net","primary_reference"] if getattr(self,k,None) is not None}
            with (folder/(stage+".npz")).open("xb") as handle:np.savez_compressed(handle,**{k:n.W for k,n in nets.items()})
            with (folder/(stage+".json")).open("x") as handle:json.dump(dict(stage=stage,recurrence_mode=self.P["recurrence_mode"],lif_engine=self.P["lif_engine"],nonzero={k:int(np.count_nonzero(n.W)) for k,n in nets.items()}),handle,indent=2)
            return
        from weight_checkpoint import array_hash
        folder = pathlib.Path(folder).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        initial = self.net.W.copy()
        initial[state.pre, state.post] = state.base
        checkpoint = self.weight_checkpoint
        info = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(),
                    evaluation=bool(self.P["online_evaluation"]), loaded=self.checkpoint_loaded,
                    full_matrix_sha256=array_hash(self.net.W), initial_matrix_sha256=array_hash(initial),
                    primary_reference_sha256=array_hash(self.primary_reference.W) if self.primary_reference is not None else None,
                    primary_reference_learning_attached=getattr(self.primary_reference, "online_learning", None) is not None if self.primary_reference is not None else False,
                    plastic_sha256=array_hash(self.net.W[state.pre, state.post]),
                    base_sha256=array_hash(state.base), diagnostics=state.diagnostics(),
                    trace_nonzero=int(np.count_nonzero(state.trace)),
                    eligibility_nonzero=int(np.count_nonzero(state.eligibility)),
                    previous_none=state.previous is None, pending_none=state.pending is None,
                    reward_memory=state.memory, values=state.values.tolist(), visits=state.visits.tolist(),
                    updates=state.updates, changed_steps=state.changed_steps,
                    pulse_hook_attached=getattr(self.net, "online_learning", None) is not None,
                    csr_synced=not hasattr(self.net, "_csr") or np.array_equal(self.net._csr.toarray(), self.net.W.T),
                    checkpoint_path=str(checkpoint.path) if checkpoint else None,
                    checkpoint_save_count=checkpoint.save_count if checkpoint else 0,
                    last_save_utc=checkpoint.last_save_utc if checkpoint else None)
        # One immutable snapshot per phase, outside the control loop.
        with (folder / (stage + ".npz")).open("xb") as handle:
            np.savez_compressed(handle, W=self.net.W, base=state.base, pre=state.pre, post=state.post)
        with (folder / (stage + ".json")).open("x") as handle:
            json.dump(info, handle, indent=2)

    def destroy_node(self):
        checkpoint = getattr(self, "weight_checkpoint", None)
        try:
            if checkpoint is not None:
                if self.checkpoint_timer is not None:
                    self.checkpoint_timer.cancel()
                self.save_online_weights()
            try:
                self.write_weight_audit("shutdown")
            except Exception as error:
                self.get_logger().error(f"权重审计快照保存失败：{error}")
        finally:
            if checkpoint is not None:
                checkpoint.close()
                self.weight_checkpoint = None
        trace = getattr(self, "research_trace", None)
        if trace is not None:
            trace.close()
            self.research_trace = None
        return super().destroy_node()

    def control(self):
        # Any early return drops delayed credit; restore only after valid control.
        if self.learner is not None:
            if self.learner.previous is None:
                self.learner.clear()
            self._learning_previous = self.learner.previous
            self._learning_pending = self.learner.pending
            self.learner.previous = None
            self.learner.pending = None

        if not self.get_parameter("goal_active").value:
            self.navigation_status.cancel(self.get_clock().now().nanoseconds * 1e-9)
        if self.sampler is None:
            return self._control_body()
        now=self.get_clock().now().nanoseconds*1e-9
        if self.P["sampling_lockstep"]:
            if abs(now-round(now/self.dt)*self.dt)>1e-7:return
            if self.sensor_stamps.get("odom",-float("inf"))<now-.025:
                self.sampling_wait(now,'live_odom');return
            expected_scan=math.floor((now+1e-8)/.2)*.2
            if self.sensor_stamps.get("scan",-float("inf"))<expected_scan-1e-7:
                self.sampling_wait(now,'due_scan');return
        frame=self.sampler.choose(now)
        if frame is None:
            self.sampling_wait(now,'source_frame')
            if self.sampler.fault:
                active=self.get_parameter("goal_active").value and self.get_clock().now().nanoseconds*1e-9>=self.get_parameter("goal_start_sim_s").value+self.P["sampling_delay_s"]
                if not active:self.sampler.last=None;self.sampler.fault=None
                self.pub.publish(Twist())
                self.pub_sampling.publish(String(data=json.dumps(dict(fault=self.sampler.fault))))
            return
        self.sampling_frame={k:v for k,v in frame.items() if k not in ("state","scan")}
        previous=(self.pos,self.heading,self.speed,getattr(self,"speed_y",0.),getattr(self,"omega_meas",0.),self.scan)
        x,y,h,vx,vy,w=frame['state']
        self.pos=np.array([x,y]);self.heading=h;self.speed=vx;self.speed_y=vy;self.omega_meas=w;self.scan=frame['scan']
        try:
            result=self._control_body()
            self.pub_sampling.publish(String(data=json.dumps(dict(fault=None,**self.sampling_frame))))
            return result
        finally:self.pos,self.heading,self.speed,self.speed_y,self.omega_meas,self.scan=previous

    def _control_body(self):
        trace = getattr(self, "research_trace", None)
        if trace is None:
            return self._control_body_impl()
        inputs = trace.input(self)
        count = self.pub.count
        self.research_decision = None
        if self.learner is not None:
            self.learner.credit_event = None
        result = self._control_body_impl()
        trace.output(self, inputs, count)
        return result

    def _control_body_impl(self):
        if not self.have_odom or (not self.pure_vision and self.scan is None):
            return
        # 待命模式（start.sh --no-goal / goal_active=false）：未设定目标前原地不动。
        # 仍按周期发布零速度指令（保持 /cmd_vel 与启动探测正常），并继续刷新
        # 事件编码器的参考帧与激光接近度基线，避免设定目标后第一帧出现陈旧差分。
        if not self.get_parameter("goal_active").value or self.sampling_frame.get("source_time",self.get_clock().now().nanoseconds*1e-9)<self.get_parameter("goal_start_sim_s").value:
            self.progress_watch.reset()
            self.handoff_watch.reset()
            self.scoped_recovery.reset()
            self.mdn_gate.elapsed = 0.0
            self.reverse_decision = ReverseDecision()
            self.near_reverse = NearReverse()
            if self.img["left"] is not None and self.img["right"] is not None:
                self.dvs.update(self.img["left"], self.img["right"],
                                omega=getattr(self, "omega_meas", 0.0), dt=self.dt)
            if not self.pure_vision:
                az_l, rng = self.scan_to_profile(self.scan)
                self.prev_prox = (np.clip(1.0 - np.clip(rng, 0, self.P["lidar_range"])
                                          / self.P["lidar_range"], 0.0, 1.0) ** 2)
            self.net.step(None, n=max(1, int(self.dt / self.net.dt)))   # 让网络回落到基线附近
            if self.primary_reference is not None:
                self.primary_reference.step(None, n=max(1, int(self.dt / self.primary_reference.dt)))
            if self.no_visual_net is not None:
                self.no_visual_net.step(None, n=max(1, int(self.dt / self.no_visual_net.dt)))
            self.reached = False
            self.publish_eye_images()
            self.pub.publish(Twist())
            return
        # 目标点每周期重新读取，支持运行中改参数（ros2 param set /fly_brain goal_x ...）
        physical_pos,physical_heading,physical_vx,physical_vy,physical_omega=self.physical_state()
        safety_scan=self.safety_scan()
        goal = np.array([self.get_parameter("goal_x").value,
                         self.get_parameter("goal_y").value], dtype=float)

        self.navigation_status.begin(goal, self.get_clock().now().nanoseconds * 1e-9)

        # 目标变更时把「当前位置指向目标」的向量写进 hDelta 记忆，这是唯一一次读绝对坐标
        if self.pi_goal is None or not np.allclose(goal, self.pi_goal):
            self.initial_control_state = dict(sampling_frame=dict(self.sampling_frame),sim_s=self.get_clock().now().nanoseconds*1e-9, sensor_stamps=dict(self.sensor_stamps), network_r_sha256=hashlib.sha256(self.net.r.tobytes()).hexdigest(), reference_r_sha256=hashlib.sha256(self.no_visual_net.r.tobytes()).hexdigest() if self.no_visual_net is not None else None)
            self.initial_control_state["image_sha256"]={k:hashlib.sha256(v.tobytes()).hexdigest() if v is not None else None for k,v in self.img.items()}
            self.initial_control_state["dvs_reference_sha256"]={k:hashlib.sha256(getattr(self.dvs,k).last_frame.tobytes()).hexdigest() if getattr(self.dvs,k).last_frame is not None else None for k in ("left","right")}
            self.pi.reset(tuple(goal - self.pos))
            self.lc4_trace = None
            self.turn_side = 0.0
            self.detour_t = 0.0
            self.vision_safety.reset()
            self.mdn_gate.elapsed = 0.0
            self.reverse_decision = ReverseDecision()
            self.near_reverse = NearReverse()
            self.progress_watch.reset()
            self.handoff_watch.reset()
            self.scoped_recovery.reset()
            self.pi_goal = goal.copy()
            self.start_pos = self.pos.copy()
            self.path.poses.clear()
            if self.guide:
                self.route = self.guide.plan(self.pos, goal)
                if not self.route:
                    self.get_logger().error(f"目标 ({goal[0]:.2f}, {goal[1]:.2f}) 在场地外或不可达")
            self.get_logger().info(
                f"目标更新为 ({goal[0]:.2f}, {goal[1]:.2f})，写入路径积分记忆")
        else:
            # 按自身位移更新记忆。位移估计来自轮式里程计，相当于果蝇用步幅与光流
            # 估计自身运动；向量的存储与比较仍在连接组回路（hDelta → PFL3）里完成。
            # pi_mode = "compass" 时改用「罗盘朝向 × 前向速度」，可用来演示积分漂移。
            if self.P["pi_mode"] == "compass":
                self.pi.step(self.speed, self.pi_heading, self.dt)
            else:
                if self.last_pos is not None:
                    self.pi.update(tuple(self.pos - self.last_pos))
        self.last_pos = self.pos.copy()
        if self.guide and not self.route:
            self.pub.publish(Twist())
            return
        if self.pi_goal is not None and np.allclose(goal, self.pi_goal) \
                and self.pi.decode()[1] < self.P["goal_tolerance"]:
            self.navigation_status.arrive(self.get_clock().now().nanoseconds * 1e-9)
            if not self.reached:
                self.get_logger().info(f"到达目标 ({goal[0]:.2f}, {goal[1]:.2f})")
                self.reached = True
            # 目标队列：队列非空时自动推进到下一点。下一周期检测到目标变更，
            # 会把「当前位置→新目标」写进路径积分记忆并继续导航，无需外部再下指令。
            try:
                queue = json.loads(self.get_parameter("goal_queue").value or "[]")
            except (ValueError, TypeError):
                queue = []
            if queue:
                nx, ny = (float(v) for v in queue.pop(0))
                self.set_parameters([
                    Parameter("goal_x", rclpy.Parameter.Type.DOUBLE, nx),
                    Parameter("goal_y", rclpy.Parameter.Type.DOUBLE, ny),
                    Parameter("goal_queue", rclpy.Parameter.Type.STRING, json.dumps(queue)),
                ])
                self.get_logger().info(
                    f"继续前往队列下一个目标 ({nx:.2f}, {ny:.2f})，队列剩余 {len(queue)} 个")
                self.reached = False
                return
            self.pub.publish(Twist())
            return
        self.reached = False

        if self.pure_vision:
            az_l = rng = prox = np.array([], dtype=float)
        else:
            az_l, rng = self.scan_to_profile(self.scan)
            rmax = self.P["lidar_range"]
            prox = np.clip(1.0 - np.clip(rng, 0, rmax) / rmax, 0.0, 1.0) ** 2

        # 两只眼都出图就更新事件编码（视觉模式下这就是神经输入，激光模式下只画给人看）
        if self.img["left"] is not None and self.img["right"] is not None:
            self.dvs_out = self.dvs.update(self.img["left"], self.img["right"],
                                           omega=getattr(self, "omega_meas", 0.0), dt=self.dt)
        if self.sensor_dvs:
            if self.dvs_out is None:
                return                      # 等两只眼都出图
            az, drive_map = self.dvs_out
        else:
            az = az_l
            if self.prev_prox is None or len(self.prev_prox) != len(prox):
                self.prev_prox = prox
            expansion = np.clip((prox - self.prev_prox) / self.dt, 0.0, None)
            self.prev_prox = prox
            drive_map = prox + 2.0 * expansion

        # 目标方向与剩余距离都从路径积分记忆读出，不用当前绝对位置
        pi_bearing, goal_range = self.pi.decode()
        truth = math.atan2(goal[1] - self.pos[1], goal[0] - self.pos[0])
        pi_err = math.degrees((pi_bearing - truth + math.pi) % (2 * math.pi) - math.pi)
        goal_bearing = pi_bearing
        if self.P['primary_turn_mode'] != 'analytic':
            # Shared odometry goal for the isolated readout experiment. The
            # baseline PI still advances, but cannot confound this comparison.
            goal_bearing = truth
        if self.guide:
            self.guide_ticks += 1
            if self.guide_ticks % max(1, int(2 * self.P["rate_hz"])) == 0:
                fresh = self.guide.plan(self.pos, goal)
                if fresh:
                    self.route = fresh
            waypoint = self.guide.waypoint(self.pos, self.route)
            if math.dist(waypoint, goal) > 1e-6:
                goal_bearing = math.atan2(waypoint[1] - self.pos[1],
                                          waypoint[0] - self.pos[0])

        timing = NetworkTimingAudit(self.dt, self.P["network_time_policy"], self.P["network_timing_full_input"])
        if self.P['mechanism_intervention'] == 'N':
            for network in (self.net, self.primary_reference, self.no_visual_net):
                if network is not None:
                    network.reset()
            self.neural_reset_count += 1
        # 第一阶段：朝向+视觉输入；默认 10×5 ms。第二阶段还将推进同样的模型时间。
        ext = self.io.external_input(
            self.heading, goal_bearing, (az, drive_map),
            heading_drive=self.P["heading_drive"], goal_drive=0.0,
            visual_drive=self.P["visual_drive"])
        timing.advance("sense", "main", self.net, ext, ["heading", "visual", "goal_drive=0"])
        if self.primary_reference is not None:
            timing.advance('sense', 'primary_reference', self.primary_reference, ext,
                           ['heading', 'visual', 'goal_drive=0'])
        if self.no_visual_net is not None:
            neutral = self.io.external_input(
                self.heading, goal_bearing, None,
                heading_drive=self.P["heading_drive"], goal_drive=0.0)
            timing.advance("sense", "reference", self.no_visual_net, neutral, ["heading", "no_visual", "goal_drive=0"])
        o = self.io.readout(self.net)

        timing.readout("sense", o, self.net, {"mdn": self.mdn, "pfl3": self.cx.pfl3, "epg": self.io.epg}, reference=self.no_visual_net)
        timing.readouts["sense"]["input_context"] = dict(heading_rad=float(self.heading), goal_bearing_rad=float(goal_bearing), heading_drive=self.P["heading_drive"], visual_drive=self.P["visual_drive"], goal_drive=0.0, sensor_mode=self.P["sensor_mode"])

        dev_all = self.net.r - (self.no_visual_net.r if self.no_visual_net is not None
                                else self.baseline)
        dnp01_dev = float(dev_all[self.io.dnp01].mean())
        mdn_dev = float(dev_all[self.mdn].mean())
        timing.readouts["sense"]["decision_readouts"] = dict(raw_dnp01_deviation=dnp01_dev, raw_mdn_deviation=mdn_dev)

        idx, vaz = self.io.visual["LC4"]
        fsel = np.abs(vaz) < math.radians(110)
        dev = np.clip(dev_all[idx][fsel], 0.0, None)
        if self.sensor_dvs:
            if self.lc4_trace is None or self.lc4_trace.shape != dev.shape:
                self.lc4_trace = np.zeros_like(dev)
            self.lc4_trace = np.maximum(dev, self.lc4_trace * math.exp(-self.dt / 1.5))
            dev = self.lc4_trace
        raw_dnp01_dev, raw_mdn_dev = dnp01_dev, mdn_dev
        dev, dnp01_dev, mdn_dev = select_readout(
            self.ablation_mode, dev, vaz[fsel], az, drive_map, dnp01_dev, mdn_dev,
            missing_sectors=getattr(self, 'visual_missing_sectors', None))
        ob = float("nan")
        rep_world = np.zeros(2)
        if dev.sum() > 1e-6:
            cvec = (dev * np.exp(1j * vaz[fsel])).sum() / dev.sum()
            ob = float(np.angle(cvec))
            # 排斥方向：障碍方位的反向，转到世界坐标系
            rep_world = -np.array([math.cos(ob + self.heading),
                                   math.sin(ob + self.heading)]) * float(np.clip(abs(cvec), 0, 1))

        if self.sensor_dvs:
            front = DVSPair.frontal(az, drive_map)      # 正前方的事件强度
        else:
            front = float(prox[np.abs(az) < math.radians(40)].max(initial=0.0))

        # 第二步：Python 控制层合成目标和排斥向量，再送入 CXSteering。
        # 这不是 RateNetwork 内部的扇形体动力学计算。
        gvec = np.array([math.cos(goal_bearing), math.sin(goal_bearing)])
        escape_drive = float(np.clip(dnp01_dev / 0.5, 0, 1))
        # 激光代理的视觉通路须有前向感觉活动，才把 DNp01 偏差解释成障碍反应。
        # 这样 EPG 朝向变化造成的基线偏差不会在空旷处持续排斥目标。
        if not self.sensor_dvs and not self.guide:
            escape_drive *= front
        wo = self.P["obstacle_weight"] * front ** 2 + 0.8 * escape_drive
        visual_alignment = 1.0
        if not self.guide and not math.isnan(ob):
            # LC4 与 hDelta 方位比较：仅障碍处在目标半视野时参与排斥。
            visual_alignment = max(0.0, math.cos(ob - (goal_bearing - self.heading)))
            wo *= visual_alignment
        if self.guide:
            # The static route already avoids posts; cap noisy DVS repulsion.
            wo = min(wo, 0.35)
        combined = gvec + wo * rep_world
        cancellation_fallback = False
        continuous_tangent_norm = 0.0
        if np.hypot(*combined) < 0.15 and not math.isnan(ob):
            cancellation_fallback = True
            # 排斥与目标几乎抵消：绕行方向取障碍方位的切向，侧别由 DNa02 当前活动决定
            if self.ablation_mode == "direct":
                # 直接感觉对照不得用整网 DNa02 活动打破对称。
                side = self.turn_side or (-1.0 if ob > 0 else 1.0)
            else:
                side = 1.0 if (o["dna02_R"] - o["dna02_L"] - self.steer_mid) < 0 else -1.0
            tangent = ob + self.heading + side * math.pi / 2
            combined = np.array([math.cos(tangent), math.sin(tangent)])
        if not self.guide and not math.isnan(ob):
            # LC4 侧别经中央复合体提供切向驱动，使目标与排斥相抵时仍能绕过障碍。
            side = self.turn_side or (-1.0 if ob > 0 else 1.0)
            tangent = self.heading + ob + side * math.pi / 2
            if self.P['mechanism_intervention'] != 'T':
                combined += 0.65 * front * visual_alignment * np.array(
                    [math.cos(tangent), math.sin(tangent)])
                continuous_tangent_norm = abs(0.65 * front * visual_alignment)
        # 纯视觉模式不读取 /scan；其它模式保留原有的激光安全层。
        safety_az,safety_rng=(az_l,rng) if not self.sampler else self.scan_to_profile(safety_scan)
        near = (float("inf") if self.pure_vision else
                float(np.min(safety_rng[np.abs(safety_az) < math.radians(60)],
                             initial=self.P["lidar_range"])))
        self.last_v = getattr(self, "last_v", 0.0)

        # 局部极小逃脱：障碍正挡在通往目标的方向上时，机器人会在原地前后振荡。
        # 处理办法是把目标方向临时偏转一个角度，绕过去之后再恢复。
        # 果蝇同样会在目标受阻时做绕行，扇形体里存的目标向量可以被暂时重定向。
        moving = abs(self.speed) > 0.03 and \
            (self.pure_vision or not self.sensor_dvs or near > 0.45)
        self.stuck_t = 0.0 if moving else self.stuck_t + self.dt
        corridor_half_width = .19 if self.P["recovery_policy"] in ("scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES) else .17
        recovery_profile = None
        goal_corridor_clear = False
        if self.P["recovery_policy"] in ("scoped_corridor", "scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES) and not self.pure_vision:
            scan_age = self.get_clock().now().nanoseconds * 1e-9 - (safety_scan.header.stamp.sec + safety_scan.header.stamp.nanosec*1e-9)
            recovery_profile = full_profile(safety_scan, scan_age)
            if recovery_profile is not None:
                ra, rr = recovery_profile
                clearance = corridor_distance(ra, rr, goal_bearing-physical_heading, corridor_half_width)
                goal_corridor_clear = clearance is not None and clearance > min(goal_range+.15, 1.0)
        progress_trigger = (self.progress_watch.update(goal_range, self.speed, self.dt,
                            detour_active=self.detour_t > 0 or self.scoped_recovery.active, position=self.pos,
                            required_windows=2 if goal_corridor_clear or self.P["recovery_policy"] in ("scoped_feasible_early", "scoped_feasible_early_exit") else None)
                            if self.P["progress_recovery"] and not self.guide else False)
        handoff_trigger = (self.handoff_watch.update(goal_range, self.speed, self.dt, position=self.pos, recovery_active=self.scoped_recovery.active, detour_active=self.detour_t>0)
                           if self.P["handoff_monitor"] and self.P["progress_recovery"] else False)
        progress_trigger = progress_trigger or handoff_trigger
        scoped_event = False
        target_hold_reason = "inactive"
        held_target_clearance = None
        if self.P["recovery_policy"] in ("scoped_heading", "scoped_corridor", "scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES) and not self.guide:
            if self.scoped_recovery.active:
                goal_sector = np.abs((az_l - (goal_bearing-physical_heading) + math.pi) % (2*math.pi)-math.pi) < math.radians(15)
                goal_clear = bool(np.any(goal_sector) and float(np.min(rng[goal_sector])) > min(goal_range+.15, 1.0))
                if self.P["recovery_policy"] in ("scoped_corridor", "scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES):
                    goal_clear = goal_corridor_clear
                    if recovery_profile is not None:
                        if self.P["recovery_policy"] in FEASIBLE_POLICIES:
                            selection, target_hold_reason, held_target_clearance = feasible_target(*recovery_profile, physical_heading, goal_bearing, self.scoped_recovery.target, self.scoped_recovery.side, self.scoped_recovery.elapsed, self.recovery_target_switch_at)
                        elif self.P["recovery_policy"] in ("scoped_stable", "scoped_stable_align"):
                            selection, target_hold_reason, held_target_clearance = stable_target(
                                *recovery_profile, physical_heading, goal_bearing,
                                self.scoped_recovery.target, self.scoped_recovery.side,
                                self.scoped_recovery.elapsed, self.recovery_target_switch_at, corridor_half_width)
                        else:
                            selection, _ = choose_corridor(*recovery_profile, physical_heading, goal_bearing, self.scoped_recovery.side, corridor_half_width)
                        if selection is not None:
                            if abs((selection[0]-self.scoped_recovery.target+math.pi)%(2*math.pi)-math.pi)>1e-9:
                                self.recovery_target_switch_at = self.scoped_recovery.elapsed
                                if self.P["recovery_policy"] in FEASIBLE_POLICIES and abs((selection[0]-physical_heading+math.pi)%(2*math.pi)-math.pi)>math.radians(5):
                                    self.scoped_recovery.braked=False;self.scoped_recovery.brake_frames=0
                            self.scoped_recovery.target, self.scoped_recovery.side = selection
                if self.P["recovery_policy"] in FEASIBLE_POLICIES:
                    self.scoped_recovery.step_progress(self.dt, physical_pos, goal_clear, goal_range, self.P["recovery_policy"] in ("scoped_feasible_exit", "scoped_feasible_early_exit"))
                else:
                    self.scoped_recovery.step(self.dt, physical_pos, goal_clear)
            elif progress_trigger and not self.pure_vision:
                scan_age = self.get_clock().now().nanoseconds * 1e-9 - (safety_scan.header.stamp.sec + safety_scan.header.stamp.nanosec*1e-9)
                selection, scores = choose_heading(az_l, rng, physical_heading, goal_bearing, self.turn_side)
                if self.P["recovery_policy"] in ("scoped_corridor", "scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES):
                    selection = None
                    if recovery_profile is not None:
                        if self.P["recovery_policy"] in FEASIBLE_POLICIES:
                            selection, target_hold_reason, held_target_clearance = feasible_target(*recovery_profile, physical_heading, goal_bearing, side=self.turn_side)
                        else:
                            selection, _ = choose_corridor(*recovery_profile, physical_heading, goal_bearing, self.turn_side, corridor_half_width)
                if selection is not None and -.10 <= scan_age <= .4:
                    target, side = selection
                    self.scoped_recovery.begin(target, side, physical_pos, scores)
                    self.recovery_target_switch_at = 0.0
                    scoped_event = True
            # Scoped requests never enter the legacy persistent-side branch.
            legacy_progress_trigger = False
        else:
            legacy_progress_trigger = progress_trigger
        detour_event = scoped_event
        detour_reason = ("scoped_handoff_relapse" if handoff_trigger else "scoped_net_progress") if scoped_event else "none"
        if self.guide:
            self.detour_t = 0.0
        elif self.scoped_recovery.active:
            self.stuck_t = 0.0
        elif self.detour_t > 0:
            self.detour_t -= self.dt
            if not self.pure_vision and near > 1.0 and self.stuck_t == 0.0:
                self.detour_t = 0.0
        elif self.stuck_t > self.P["stuck_time"] or legacy_progress_trigger:
            detour_event = True
            detour_reason = "net_progress" if progress_trigger else "stationary"
            if not self.guide:
                # 由 LC4 两侧群体活动决定逃逸侧；保持侧别，避免每次卡住都反转。
                left = float(dev[vaz[fsel] > 0].sum())
                right = float(dev[vaz[fsel] < 0].sum())
                goal_turn = (self.cx.motor(self.heading, goal_bearing)
                             if self.P['primary_turn_mode'] == 'analytic'
                             else getattr(self, 'last_primary_turn', 0.0))
                if abs(goal_turn) > 0.12:
                    # hDelta→PFL3→DNa02 有明确转向意图时，以目标侧别打破持续同侧绕圈。
                    self.turn_side = math.copysign(1.0, goal_turn)
                elif abs(left - right) > 0.01:
                    self.turn_side = -1.0 if left > right else 1.0
                elif self.turn_side == 0.0:
                    self.turn_side = 1.0 if goal_bearing > self.heading else -1.0
                side = self.turn_side
            self.detour = side * math.radians(70.0)      # 往空旷的一侧偏
            self.detour_t = self.P["detour_time"]
            self.stuck_t = 0.0
            self.get_logger().info(f"检测到卡住，临时绕行 {math.degrees(self.detour):+.0f}°")
        if self.detour_t > 0:
            if not self.guide and not math.isnan(ob):
                tangent = self.heading + ob + math.copysign(math.pi / 2, self.detour)
                combined += 1.2 * visual_alignment * np.array(
                    [math.cos(tangent), math.sin(tangent)])
            else:
                combined = np.array([math.cos(goal_bearing + self.detour),
                                     math.sin(goal_bearing + self.detour)])

        if self.scoped_recovery.active:
            combined = np.array([math.cos(self.scoped_recovery.target), math.sin(self.scoped_recovery.target)])
        desired = math.atan2(combined[1], combined[0])

        # 第三步：将合成方向注入 PFL3，再推进默认 50 ms，读取整网 DNa02 作对照。
        ext2 = self.io.external_input(
            self.heading, desired, (az, drive_map),
            heading_drive=self.P["heading_drive"], goal_drive=0.0,
            visual_drive=self.P["visual_drive"])
        ext2[self.cx.pfl3] += self.P["pfl3_drive"] * self.cx.drive(self.heading, desired)
        timing.advance("direction", "main", self.net, ext2, ["heading", "visual", "pfl3_composite_direction"])
        if self.primary_reference is not None:
            paired_ext = self.io.external_input(self.heading, self.heading, (az, drive_map),
                heading_drive=self.P['heading_drive'], goal_drive=0., visual_drive=self.P['visual_drive'])
            paired_ext[self.cx.pfl3] += self.P['pfl3_drive'] * self.cx.drive(self.heading, self.heading)
            timing.advance('direction', 'primary_reference', self.primary_reference, paired_ext,
                           ['heading', 'visual', 'goal_aligned_neural_reference'])
        if self.no_visual_net is not None:
            neutral2 = self.io.external_input(
                self.heading, desired, None,
                heading_drive=self.P["heading_drive"], goal_drive=0.0)
            neutral2[self.cx.pfl3] += self.P["pfl3_drive"] * self.cx.drive(self.heading, desired)
            timing.advance("direction", "reference", self.no_visual_net, neutral2, ["heading", "no_visual", "pfl3_composite_direction"])
        o = self.io.readout(self.net)

        timing.readout("direction", o, self.net, {"mdn": self.mdn, "pfl3": self.cx.pfl3, "epg": self.io.epg}, reference=self.no_visual_net)
        timing.readouts["direction"]["input_context"] = dict(heading_rad=float(self.heading), composite_desired_rad=float(desired), heading_drive=self.P["heading_drive"], visual_drive=self.P["visual_drive"], pfl3_drive=self.P["pfl3_drive"], sensor_mode=self.P["sensor_mode"])

        # 主转向：CXSteering 根据 heading/desired 直接计算 PFL3 模式并校准。
        # 它没有读取 net.r；steer_net 仅为对照值，不能将二者混称为整网输出。
        if self.P['primary_turn_mode'] == 'neural':
            try:
                steer = self.primary_readout.predict(self.net.r, self.net.v_observer if self.primary_readout.feature_mode in ("rates_voltage_ema", "state_ema") else self.net.v, self.net.I_readout, self.net.a, bounded=self.primary_reference is None)
                if self.primary_reference is not None:
                    ref = self.primary_reference
                    neutral = self.primary_readout.predict(ref.r, ref.v_observer, ref.I_readout, ref.a, bounded=False)
                    steer = float(np.clip(steer-neutral, -1., 1.))
            except ValueError as error:
                self.pub.publish(Twist())
                self.last_v = 0.0
                self.get_logger().error('Neural primary refused: ' + str(error))
                return
        elif self.P['primary_turn_mode'] == 'simple':
            steer = float(np.clip(2.0 * math.sin(desired-self.heading), -1., 1.))
        elif self.P['primary_turn_mode'] == 'linear':
            steer = self.primary_readout.predict(self.heading, desired)
        else:
            steer = 2.0 * self.cx.motor(self.heading, desired)
        raw_primary_turn = float(steer)
        if self.P['mechanism_intervention'] == 'C':
            steer = float(np.clip(2.0 * math.sin(desired-self.heading), -1., 1.))
        steer_net = -(o["dna02_R"] - o["dna02_L"] - self.steer_mid) / self.steer_span
        if self.P['primary_turn_mode'] != 'analytic':
            self.last_primary_turn = float(steer)
        from plastic_readout import activity_readout
        if self.P["plastic_readout_mode"]=="goal_current":
            from goal_readout import current_goal_readout
            plastic_readout=current_goal_readout(self.net,self.cx,self.P["plastic_readout_gain"],physical_heading,desired)
        elif self.P["plastic_readout_mode"]=="goal_error":
            from goal_readout import goal_error_readout
            plastic_readout=goal_error_readout(self.net.r,self.cx,self.P["plastic_readout_gain"],physical_heading,desired)
        else:plastic_readout = activity_readout(self.net.r, self.cx, self.P["plastic_readout_gain"])
        combined_steer = steer + plastic_readout["residual"]
        w_raw = float(np.clip(combined_steer, -1.0, 1.0))
        a_lp = self.dt / (0.25 + self.dt)
        self.w_filt = (1 - a_lp) * self.w_filt + a_lp * w_raw
        w = self.w_filt
        cx_filtered_w = w

        r_epg = self.net.r[self.io.epg]
        est = float(np.angle((r_epg * np.exp(1j * self.io.epg_phase)).sum()
                             / max(r_epg.sum(), 1e-9))) if r_epg.sum() > 0 else self.heading
        self.pi_heading = est          # 仅 pi_mode=compass 时用于积分；默认 odom 模式用位移差

        # 前向 120° 内的最近距离，用来判断是否贴住了障碍
        v = self.P["v_max"] * float(np.clip(1.0 - self.P["slow_factor"] * front, 0.0, 1.0))
        visual_reverse = (self.vision_safety.update(front, self.stuck_t, self.last_v, self.dt)
                          if self.pure_vision else False)
        mdn_trigger = self.mdn_gate.update(mdn_dev, self.P["mdn_reverse"], self.dt)
        mdn_raw_trigger = mdn_trigger
        if self.P["mdn_decision_debounce"]:
            mdn_trigger = self.reverse_decision.update(mdn_trigger)
        near_raw_trigger = not self.pure_vision and near < self.P["reverse_dist"]
        near_decision = near_raw_trigger
        if self.P["near_decision_hysteresis"] and not self.pure_vision:
            scan_stamp = safety_scan.header.stamp.sec + safety_scan.header.stamp.nanosec * 1e-9
            near_decision = self.near_reverse.update(near, self.P["reverse_dist"], scan_stamp)
        if visual_reverse or \
                near_decision or \
                mdn_trigger:
            v = -0.7 * self.P["v_max"]      # MDN 驱动的后退：贴住障碍时先退出来
        elif not self.pure_vision and near > 0.6:
            v = max(v, 0.5 * self.P["v_max"])   # 空旷时保持行进速度，避免原地磨蹭

        # 接近目标时减速，避免冲过头后反复绕圈
        dist_goal = goal_range
        if 0 < dist_goal < 0.9:
            v = min(v, self.P["v_max"] * max(0.35, dist_goal / 0.9))

        # 后退时同时转向空旷的一侧，否则会陷入「前进—后退」的死循环。
        # 果蝇的后退行走同样伴随转身，而不是单纯直线倒退。
        if v < 0:
            if self.pure_vision:
                free_side = self.turn_side or (-1.0 if not math.isnan(ob) and ob > 0 else 1.0)
            elif self.sensor_dvs:
                free_side = self.turn_side or \
                    (1.0 if rng[az_l > 0].mean() > rng[az_l < 0].mean() else -1.0)
            else:
                free_side = self.turn_side or (-1.0 if not math.isnan(ob) and ob > 0 else 1.0)
            w = float(np.clip(w + 0.8 * free_side, -1.0, 1.0))
            self.w_filt = w

        if self.guide:
            # Keep the neural steering readout, with heading feedback to stop
            # long arcs around posts. Laser is the close-range safety layer.
            error = (desired - self.heading + math.pi) % (2 * math.pi) - math.pi
            w = float(np.clip(0.35 * w + 0.65 * 2.0 * error, -1.0, 1.0))
            front_range = float(np.min(rng[np.abs(az_l) < math.radians(22)],
                                       initial=self.P["lidar_range"]))
            if front_range < 0.34:
                v = 0.0
                if abs(error) < 0.12:
                    left = float(np.mean(rng[(az_l > 0.2) & (az_l < 1.4)]))
                    right = float(np.mean(rng[(az_l < -0.2) & (az_l > -1.4)]))
                    w = 0.75 if left >= right else -0.75
            else:
                v = min(self.P["v_max"], 0.6 * goal_range)
                v *= max(0.0, min(1.0, (front_range - 0.34) / 0.35))
                v *= max(0.0, math.cos(error))
            self.w_filt = w

        pre_recovery_v, pre_recovery_omega = v, w * self.P["w_max"]
        corridor_override = False
        alignment_override = False
        brake_active=False
        cx_recovery_candidate_omega = cx_filtered_w * self.P["w_max"]
        if self.scoped_recovery.active and self.P["recovery_policy"] in ("scoped_corridor", "scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES):
            corridor_override = True
            # Actual recovery is forward/turn-only: revoke normal reverse-turn bias.
            w = cx_filtered_w
            if self.P["recovery_policy"] in ("scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES):
                alignment_override = True
                w = alignment_omega(physical_heading, self.scoped_recovery.target)
            if recovery_profile is None:
                v, w = 0.0, 0.0
            else:
                ra, rr = recovery_profile
                forward_clearance = corridor_distance(ra, rr, 0.0, corridor_half_width)
                v, rotate_allowed = recovery_velocity(physical_heading, self.scoped_recovery.target,
                                                       forward_clearance, min(rr), self.P["v_max"],
                                                       translation_escape=self.P["recovery_policy"] in ("scoped_translation", "scoped_stable", "scoped_align", "scoped_stable_align", *FEASIBLE_POLICIES))
                if not rotate_allowed:
                    w = 0.0
                if self.P["recovery_policy"] in FEASIBLE_POLICIES:
                    brake_active=self.scoped_recovery.brake(math.hypot(physical_vx,physical_vy), (self.scoped_recovery.target-physical_heading+math.pi)%(2*math.pi)-math.pi)
                    if brake_active:v,w=0.,0.
        if corridor_override:
            self.w_filt = w
        requested_v, requested_omega = v, w * self.P["w_max"]
        guard_info = dict(active=False, reason="disabled")
        if self.P["rear_guard"] and not self.pure_vision:
            stamp = safety_scan.header.stamp.sec + safety_scan.header.stamp.nanosec * 1e-9
            age = self.get_clock().now().nanoseconds * 1e-9 - stamp
            v, guarded_w, guard_info = guard_reverse(safety_scan, v, w * self.P["w_max"], age)
            w = guarded_w / self.P["w_max"]
        guard_info.update(requested_v=float(requested_v), requested_omega=float(requested_omega),
                          guarded_v=float(v), guarded_omega=float(w * self.P["w_max"]))
        guard_info.update(sim_s=self.get_clock().now().nanoseconds * 1e-9,
                          mdn_raw_trigger=bool(mdn_raw_trigger),
                          mdn_decision_debounce=bool(self.P["mdn_decision_debounce"]),
                          near_decision=bool(near_decision),
                          near_decision_hysteresis=bool(self.P["near_decision_hysteresis"]),
                          mdn_trigger=bool(mdn_trigger),
                          near_trigger=bool(not self.pure_vision and near < self.P["reverse_dist"]),
                          visual_trigger=bool(visual_reverse), front_distance=float(near),
                          mdn=float(mdn_dev), raw_mdn=float(raw_mdn_dev),
                          dnp01=float(dnp01_dev), raw_dnp01=float(raw_dnp01_dev),
                          lc4_dev_mean=float(np.mean(dev_all[self.lc4_diag])),
                          lc4_dev_max=float(np.max(dev_all[self.lc4_diag])),
                          lc4_rate_mean=float(np.mean(self.net.r[self.lc4_diag])),
                          goal_range=float(goal_range), desired=float(desired), heading=float(self.heading),
                          speed=float(self.speed), stuck_t=float(self.stuck_t), detour_t=float(self.detour_t),
                          turn_side=float(self.turn_side))
        diag_now=self.get_clock().now().nanoseconds*1e-9
        diag_profile=recovery_profile if recovery_profile is not None else full_profile(safety_scan,diag_now-(safety_scan.header.stamp.sec+safety_scan.header.stamp.nanosec*1e-9)) if safety_scan is not None and not self.pure_vision else None
        diag_min=min(diag_profile[1]) if diag_profile else None
        diag_front=corridor_distance(*diag_profile,0.,.19) if diag_profile else None
        stop_reason=("inactive" if not corridor_override else "invalid_full_scan" if diag_profile is None else "braking" if brake_active else "rotation_forbidden" if diag_min<=.20 and abs((self.scoped_recovery.target-physical_heading+math.pi)%(2*math.pi)-math.pi)>math.radians(5) else "too_close" if diag_min<=.188 else "aligning" if abs((self.scoped_recovery.target-physical_heading+math.pi)%(2*math.pi)-math.pi)>math.radians(5) else "front_blocked" if diag_front is None or diag_front<.30 else "moving")
        guard_info.update(full_min_distance=diag_min,forward_corridor_m=diag_front,rotation_clearance_permitted=diag_min is not None and diag_min>.20,rotation_permitted=diag_min is not None and diag_min>.20 and not brake_active,forward_permitted=diag_profile is not None and recovery_velocity(physical_heading,self.scoped_recovery.target if self.scoped_recovery.active else physical_heading,diag_front,diag_min,self.P["v_max"],translation_escape=True)[0]>0 and not brake_active,measured_planar_speed=math.hypot(physical_vx,physical_vy),measured_omega=physical_omega,brake_active=brake_active,recovery_stop_reason=stop_reason,sensor_ages={k:diag_now-v for k,v in self.sensor_stamps.items()},initial_control_state=self.initial_control_state)
        guard_info.update(sampling_mode=self.P["sampling_mode"],sampling_frame=dict(self.sampling_frame),physical_heading=float(physical_heading),physical_position=physical_pos.tolist())
        guard_info.update(progress_recovery=bool(self.P["progress_recovery"]),
                          progress_trigger=bool(progress_trigger), detour_event=detour_event,
                          detour_reason=detour_reason, **self.progress_watch.status())
        guard_info.update(handoff_monitor=bool(self.P["handoff_monitor"]), handoff_trigger=bool(handoff_trigger), **self.handoff_watch.status())
        guard_info.update(recovery_policy=self.P["recovery_policy"], corridor_override=corridor_override,
                          alignment_override=alignment_override, cx_recovery_candidate_omega=cx_recovery_candidate_omega,
                          target_hold_reason=target_hold_reason, held_target_clearance=held_target_clearance,
                          pre_recovery_v=float(pre_recovery_v),
                          pre_recovery_omega=float(pre_recovery_omega),
                          goal_corridor_clear=goal_corridor_clear, **self.scoped_recovery.status())
        guard_info.update(motion_diagnostics(guard_info,
            float(np.clip(v, -self.P["v_max"], self.P["v_max"])),
            float(np.clip(w*self.P["w_max"], -self.P["w_max"], self.P["w_max"])),
            self.P["recurrence_mode"], self.ablation_mode))
        if self.learner is not None:
            ages = guard_info["sensor_ages"]
            learning_safe = (not self.pure_vision and self.P["sensor_mode"] == "lidar"
                             and diag_min is not None and np.isfinite(diag_min) and diag_min > .5
                             and all(k in ages and 0 <= ages[k] <= .2 for k in ("odom", "scan"))
                             and not guard_info["active"] and not brake_active
                             and not self.scoped_recovery.active and not corridor_override
                             and v > 0 and abs(w * self.P["w_max"]) < .5)
            self.learner.previous = self._learning_previous
            self.learner.pending = self._learning_pending
            learning = self.learner.feedback(diag_now, float(np.linalg.norm(goal - physical_pos)),
                                             goal, learning_safe, math.hypot(physical_vx, physical_vy),
                                             heading=physical_heading, desired=desired)
            v *= learning["scale"]
            guard_info["online_learning"] = learning
            guard_info["final_v"] = float(np.clip(v, -self.P["v_max"], self.P["v_max"]))
        if self.P["online_evaluation"]:
            guard_info["frozen_evaluation"] = dict(loaded=self.checkpoint_loaded,
                weight_updates=0, speed_scale=1.0)
        if getattr(self, "research_trace", None) is not None:
            self.research_decision = {k:guard_info.get(k) for k in (
                "raw_mdn", "raw_dnp01", "mdn", "dnp01", "desired", "front_distance",
                "requested_v", "requested_omega", "guarded_v", "guarded_omega", "final_v", "final_omega",
                "brake_active", "corridor_override", "near_trigger", "mdn_trigger", "recovery_stop_reason")}
            self.research_decision["obstacle_angle"] = float(ob)
            self.research_decision["front_activity"] = float(front)
            self.research_decision["network_steer"] = float(steer_net)
            self.research_decision["cx_steer"] = float(steer)
        guard_info["plastic_readout"] = dict(plastic_readout, analytic_steer=float(steer),
            combined_steer=float(combined_steer), candidate_before_filter=float(w_raw),
            gain=float(self.P["plastic_readout_gain"]))
        if self.P['primary_turn_mode'] != 'analytic':
            guard_info['plastic_readout']['analytic_steer'] = 0.0
            guard_info['primary_turn'] = dict(mode=self.P['primary_turn_mode'],
                signal=float(steer), artifact=self.P['primary_turn_artifact'],
                source='actual_neural_state' if self.P['primary_turn_mode']=='neural' else 'raw_input_baseline',
                feature_mode=getattr(self.primary_readout, 'feature_mode', 'raw_input'),
                rate_sha256=hashlib.sha256(self.net.r.tobytes()).hexdigest(),
                paired_neural_reference=bool(self.P['primary_pair_reference']),
                analytic_primary_used=False)
            if getattr(self, 'research_decision', None) is not None:
                self.research_decision['cx_steer'] = 0.0
                self.research_decision['primary_turn'] = guard_info['primary_turn']
        if getattr(self, "research_trace", None) is not None:
            self.research_decision["plastic_readout_signal"] = plastic_readout["signal"]
            self.research_decision["plastic_readout_residual"] = plastic_readout["residual"]
            self.research_decision["combined_steer"] = float(combined_steer)
        guard_info["network_timing"] = timing.snapshot()
        self.pub_guard.publish(String(
            data=json.dumps(guard_info)))

        cmd = Twist()
        # 允许负值：MDN 驱动的后退需要负线速度
        cmd.linear.x = float(np.clip(v, -self.P["v_max"], self.P["v_max"]))
        cmd.angular.z = float(np.clip(w * self.P["w_max"], -self.P["w_max"], self.P["w_max"]))
        self.pub.publish(cmd)
        self.last_v = cmd.linear.x
        # 实验记录，保留原始活动和实际使用值，以区分通路读出屏蔽与神经元消融。
        self.last_control = dict(
            mechanism=dict(intervention=self.P['mechanism_intervention'],heading=float(self.heading),
                goal_bearing=float(goal_bearing),desired=float(desired),
                raw_neural_turn=raw_primary_turn if self.P['primary_turn_mode']=='neural' else None,
                steer_used=float(steer),continuous_tangent_norm=continuous_tangent_norm,
                cancellation_fallback=cancellation_fallback,turn_side=float(self.turn_side),
                stuck_t=float(self.stuck_t),detour_t=float(self.detour_t),
                temporary_detour_applied=bool(self.detour_t>0),neural_reset_count=self.neural_reset_count),
            raw_dnp01=raw_dnp01_dev, raw_mdn=raw_mdn_dev,
            used_dnp01=dnp01_dev, used_mdn=mdn_dev,
            mdn_trigger=bool(mdn_trigger),
            near_trigger=bool(not self.pure_vision and near < self.P["reverse_dist"]),
            cx_steer=float(steer), network_steer=float(steer_net),
            front=float(front), desired=float(desired),
            model_time_per_tick=sum(c["model_time_s"] for c in timing.calls if c["role"] == "main"))

        # 遥测。布局：
        #   0 解码朝向  1 障碍方位  2 角速度(归一)  3 转向读出  4 网络 DNa02 读出
        #   5 DNp01 偏差  6 MDN 偏差  7 目标剩余距离  8 路径积分方向误差
        #   9 线速度  10 前向接近度  11 DNa02 左  12 DNa02 右  13 合成目标方向(世界系)
        #   14.. 各 EPG 神经元的发放率（罗盘活动包）
        dbg = Float32MultiArray()
        dbg.data = ([float(est), float(ob), float(w), float(steer), float(steer_net),
                     float(dnp01_dev), float(mdn_dev), float(goal_range), float(pi_err),
                     float(v), float(front), float(o["dna02_L"]), float(o["dna02_R"]),
                     float(desired)]
                    + [float(x) for x in self.net.r[self.io.epg]])
        self.pub_dbg.publish(dbg)

        self.tick += 1
        if self.tick % self.viz_every == 0:
            self.publish_viz(goal, goal_bearing, goal_range, desired, rep_world, wo,
                             est, az, drive_map, o, v, w)

    # ---- RViz 可视化 ----
    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _marker(self, mid, mtype, rgba, scale, ns="fly"):
        m = Marker()
        m.header.frame_id = self.frame
        m.header.stamp = self._stamp()
        m.ns = ns
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
        m.scale.x, m.scale.y, m.scale.z = scale
        m.pose.orientation.w = 1.0
        return m

    def _arrow(self, mid, origin, angle, length, rgba, z=0.22, width=0.025):
        """从 origin 沿世界系角度 angle 画一支箭头，长度 length。"""
        m = self._marker(mid, Marker.ARROW, rgba, (width, 2.2 * width, 0.07))
        m.points = [Point(x=float(origin[0]), y=float(origin[1]), z=z),
                    Point(x=float(origin[0] + length * math.cos(angle)),
                          y=float(origin[1] + length * math.sin(angle)), z=z)]
        return m

    def publish_navigation_status(self):
        """Refresh even while waiting or after arrival; never changes control outputs."""
        now = self.get_clock().now().nanoseconds * 1e-9
        status = self.navigation_status
        marker = self._marker(0, Marker.TEXT_VIEW_FACING, (0.9, 0.9, 0.9, 0.95),
                              (0.0, 0.0, 0.09), ns="navigation_status")
        origin = self.pos
        marker.pose.position.x = float(origin[0])
        marker.pose.position.y = float(origin[1])
        marker.pose.position.z = 0.93
        marker.text = (f"NEURON_MODEL: {self.P['neuron_model']}\n"
                       f"NAV: {status.state} {status.elapsed(now):.2f} s (sim)\n"
                       + self.navigation_motion_text)
        self.pub_navigation_status.publish(MarkerArray(markers=[marker]))

    def publish_viz(self, goal, goal_bearing, goal_range, desired, rep_world, wo,
                    est, az, drive_map, o, v, w):
        # 轨迹：走够 2 cm 才记一个点，避免原地抖动把路径塞满
        if not self.path.poses or \
                math.hypot(self.pos[0] - self.path.poses[-1].pose.position.x,
                           self.pos[1] - self.path.poses[-1].pose.position.y) > 0.02:
            ps = PoseStamped()
            ps.header.frame_id = self.frame
            ps.header.stamp = self._stamp()
            ps.pose.position.x, ps.pose.position.y = float(self.pos[0]), float(self.pos[1])
            ps.pose.position.z = 0.02
            ps.pose.orientation.w = 1.0
            self.path.poses.append(ps)
            del self.path.poses[:-4000]
        self.path.header.stamp = self._stamp()
        self.pub_path.publish(self.path)

        arr = MarkerArray()
        tol = self.P["goal_tolerance"]

        # 起点：绿色球 + 文字
        if self.start_pos is not None:
            m = self._marker(0, Marker.SPHERE, (0.20, 0.85, 0.35, 0.95), (0.14, 0.14, 0.14))
            m.pose.position.x, m.pose.position.y, m.pose.position.z = \
                float(self.start_pos[0]), float(self.start_pos[1]), 0.07
            arr.markers.append(m)
            t = self._marker(1, Marker.TEXT_VIEW_FACING, (0.20, 0.85, 0.35, 1.0), (0.0, 0.0, 0.14))
            t.text = "START"
            t.pose.position.x, t.pose.position.y, t.pose.position.z = \
                float(self.start_pos[0]), float(self.start_pos[1]), 0.24
            arr.markers.append(t)

        # 目标：容差圆盘 + 竖杆 + 文字
        g = self._marker(2, Marker.CYLINDER, (1.0, 0.55, 0.12, 0.35), (2 * tol, 2 * tol, 0.01))
        g.pose.position.x, g.pose.position.y, g.pose.position.z = float(goal[0]), float(goal[1]), 0.005
        arr.markers.append(g)
        pole = self._marker(3, Marker.CYLINDER, (1.0, 0.55, 0.12, 0.9), (0.035, 0.035, 0.40))
        pole.pose.position.x, pole.pose.position.y, pole.pose.position.z = \
            float(goal[0]), float(goal[1]), 0.20
        arr.markers.append(pole)
        t = self._marker(4, Marker.TEXT_VIEW_FACING, (1.0, 0.62, 0.2, 1.0), (0.0, 0.0, 0.15))
        t.text = f"GOAL\n{goal_range:.2f}m"
        t.pose.position.x, t.pose.position.y, t.pose.position.z = float(goal[0]), float(goal[1]), 0.50
        arr.markers.append(t)

        # 三支向量：hDelta 读出的目标方向、视觉排斥、两者合成后送进 PFL3 的方向
        arr.markers.append(self._arrow(10, self.pos, goal_bearing,
                                       min(max(goal_range, 0.3), 1.2), (1.0, 0.6, 0.15, 0.95)))
        rep_len = float(np.hypot(*rep_world)) * wo
        if rep_len > 0.02:
            arr.markers.append(self._arrow(11, self.pos, math.atan2(rep_world[1], rep_world[0]),
                                           min(rep_len, 1.0), (0.95, 0.25, 0.25, 0.95), z=0.26))
        arr.markers.append(self._arrow(12, self.pos, desired, 0.9, (0.25, 0.85, 0.9, 0.95), z=0.30,
                                       width=0.032))
        # EPG 罗盘读出的朝向（紫），与车身实际朝向的差就是罗盘误差
        arr.markers.append(self._arrow(13, self.pos, est, 0.55, (0.72, 0.45, 0.95, 0.9), z=0.34,
                                       width=0.02))

        # 感觉驱动剖面：每个方位一根从车身指出去的线段，长度与颜色表示该方向的驱动强度
        prof = self._marker(20, Marker.LINE_LIST, (1.0, 1.0, 1.0, 0.9), (0.012, 0.0, 0.0))
        prof.points, prof.colors = [], []
        for a, d in zip(az, drive_map):
            wa = a + self.heading
            r0, r1 = 0.16, 0.16 + 0.55 * float(d)
            prof.points.append(Point(x=float(self.pos[0] + r0 * math.cos(wa)),
                                     y=float(self.pos[1] + r0 * math.sin(wa)), z=0.16))
            prof.points.append(Point(x=float(self.pos[0] + r1 * math.cos(wa)),
                                     y=float(self.pos[1] + r1 * math.sin(wa)), z=0.16))
            c = ColorRGBA(r=0.25 + 0.75 * float(d), g=0.75 - 0.6 * float(d), b=0.95 - 0.7 * float(d), a=0.95)
            prof.colors += [c, c]
        arr.markers.append(prof)

        # 左右 DNa02 的活动柱：柱高就是转向指令的来源，左右不等就会转弯
        for k, (side, key) in enumerate((("L", "dna02_L"), ("R", "dna02_R"))):
            val = float(o[key])
            h = max(0.02, 0.35 * val / 40.0)
            b = self._marker(30 + k, Marker.CUBE, (0.4, 0.8, 1.0, 0.9) if k == 0 else (1.0, 0.75, 0.3, 0.9),
                             (0.05, 0.05, h))
            off = 0.09 if k == 0 else -0.09
            b.pose.position.x = float(self.pos[0] - off * math.sin(self.heading))
            b.pose.position.y = float(self.pos[1] + off * math.cos(self.heading))
            b.pose.position.z = 0.42 + h / 2
            arr.markers.append(b)
        self.navigation_motion_text = (
            f"v{v:+.2f}\nw{w:+.2f}\nDNa02:L{o['dna02_L']:.1f}|R{o['dna02_R']:.1f}"
            + ("\nDVS PURE" if self.pure_vision else
               "\nDVS" if self.sensor_dvs else "\nLIDAR"))
        # Remove the previous centered block when a subscriber retained it.
        old_text = self._marker(32, Marker.TEXT_VIEW_FACING, (0.9, 0.9, 0.9, 0.95), (0., 0., 0.09))
        old_text.action = Marker.DELETE
        arr.markers.append(old_text)
        self.publish_navigation_status()
        self.pub_mark.publish(arr)

        self.publish_eye_images()

    def publish_eye_images(self):
        # 事件相机画面：ON 红 / OFF 蓝，底图是压暗的原始横带
        if self.img["left"] is not None or self.img["right"] is not None:
            sc = int(self.P["dvs_image_scale"])
            eye_images = {}
            for side, eye in (("left", self.dvs.left), ("right", self.dvs.right)):
                if self.img[side] is None or eye.last_frame is None:
                    continue
                arr_img = eye.event_image(scale=sc)
                eye_images[side] = arr_img
                msg = Image()
                msg.header.stamp = self._stamp()
                msg.header.frame_id = f"eye_{side}_link"
                msg.height, msg.width = arr_img.shape[0], arr_img.shape[1]
                msg.encoding = "rgb8"
                msg.is_bigendian = 0
                msg.step = arr_img.shape[1] * 3
                msg.data = arr_img.tobytes()
                self.pub_eye[side].publish(msg)
            if len(eye_images) == 2:
                left, right = eye_images["left"].copy(), eye_images["right"].copy()
                left[:4, :, :] = (40, 190, 100)
                right[:4, :, :] = (240, 160, 40)
                divider = np.full((left.shape[0], 4, 3), 210, dtype=np.uint8)
                pair = np.concatenate((left, divider, right), axis=1)
                msg = Image()
                msg.header.stamp = self._stamp()
                msg.header.frame_id = "base_link"
                msg.height, msg.width = pair.shape[:2]
                msg.encoding = "rgb8"
                msg.is_bigendian = 0
                msg.step = pair.shape[1] * 3
                msg.data = pair.tobytes()
                self.pub_eye_pair.publish(msg)

    @staticmethod
    def scan_to_profile(msg: LaserScan, fov_deg=270.0, n=61):
        """把 LaserScan 重采样成固定的方位—距离剖面，方位 0 为正前方。"""
        n_beams = len(msg.ranges)
        angles = msg.angle_min + np.arange(n_beams) * msg.angle_increment
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        rng = np.asarray(msg.ranges, dtype=float)
        bad = ~np.isfinite(rng) | (rng <= msg.range_min)
        rng[bad] = msg.range_max
        order = np.argsort(angles)
        az = np.deg2rad(np.linspace(-fov_deg / 2, fov_deg / 2, n))
        return az, np.interp(az, angles[order], rng[order], period=2 * math.pi)


def main():
    rclpy.init()
    node = FlyBrain()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # ros2run and the supervisor can forward the same stop signal twice.
        # Once stopping, finish bounded checkpoint/audit IO without a second
        # KeyboardInterrupt; the runtime's SIGKILL escalation remains available.
        handlers = {sig: signal.signal(sig, signal.SIG_IGN)
                    for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            try:
                if rclpy.ok():
                    node.pub.publish(Twist())
            finally:
                try:
                    node.destroy_node()
                finally:
                    rclpy.try_shutdown()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    main()
