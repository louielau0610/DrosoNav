# 共享实现

三个方向共用身体、感觉、执行和任务组件，参数只在所属代码定义一次。研究职责、结果和计划集中在各方向 README。

[allocation.py](allocation.py) 的 `box_quadratic`（5 行）是共用有界二次分配器，服务于 S/P 足端修正及 Go2-W 轮目标仲裁；旧 `active_disturbance.sp_allocation` 导入路径保持兼容。[experiment.py](experiment.py) 的 `save_json`（6 行）和 `nondominated`（10 行）共用结果序列化与多物理指标帕累托选择，旧方向一入口仍转导出相同函数。求解器及帕累托算法保持原行为，分别由分配最优性/可达性及取舍测试覆盖。

## 动态导航共享组件

新增 [dynamic_continuation.py](go2w/dynamic_continuation.py) 的 `ContinuationParameters`（10 行）与 `ContinuationNavigator`（20 行），供方向二的绕行连续性实验显式选择；旧 `LocalNavigator` 保留。新规划器保存五点世界坐标路线，在预测中执行绕行、退出及前方接入；`pursuit`（92 行）沿弧长选取 0.8 m 前视点，`desired`（107 行）统一预测与实际的速度／转向计算，支持后退及等待位置保持。等待时允许原地朝向路线，使用同一个普通或 PFL 读出。

`crossing_axes`（37 行）只从过去两秒估计位置及相干位移判断运动方向；方向内容保留，三秒无相干运动后停止用它排除等待位置。`stopping_place`（54 行）用矩形足迹的方向支撑范围检查是否停在观测运动的横穿带内。`forecasts`（65 行）保留短时滤波预测，0.6–1.2 s 后逐渐转向两秒历史的二次拟合及一秒衰减加速度；新出现的相干位移可释放静止预测。所有状态来源于已有延迟检测，没有增加环境事件输入。

`candidates`（124 行）生成立即可执行的绕行、等待位置、后退、保留路线和停车策略；仅在已有运动证据时加入延迟出发候选。`plan`（163 行）预测 4.8 s 行驶并接 1.2 s 制动／停留，同时检查预测净空及末端等待位置；只有保留路线仍可行且代价接近最优时才继续采用。可移动物体另有 0.6 m 净空偏好，停车墙仍按原硬净空处理。全部候选不满足条件时记录无解，并比较退出与停留的预测最小净空。`command`（241 行）执行首次动作，在原 0.35 m 接管范围内交回终点控制器；规划接入点距终点 0.20 m，与路径 0.12 m 容差协调。`budget`（256 行）报告峰值候选数、50 步预测、路线及运动历史容量。实验判断统一见[绕行连续性](../channel_competition/README.md#绕行连续性与停止后续轨迹)。

方向二新增 [dynamic_navigation.py](go2w/dynamic_navigation.py) 与 [dynamic_sensing.py](go2w/dynamic_sensing.py)。`DynamicCourse`（11 行）定义目标、停车边界、两个实体移动障碍及地标；`MovingWorld`（48 行）逐物理步更新 mocap 物体并只统计机器人—障碍接触。`scene_xml`（base.py 21 行）仅在障碍声明 `moving=True` 时创建 mocap body。旧静态路线新增一个回归回合，18.08 s 安全完成。

`intersects`（dynamic_sensing.py 7 行）计算几何遮挡；`ObstacleDetections.sample`（27 行）提供 10 Hz、80 ms 延迟、0.025 m 噪声、5 m 范围的机身坐标检测。包包含采集步、身份、相对位置和物体半径，没有环境轨迹。`ObstacleTracks`（48 行）的 `update`（66 行）用采集时的估计位姿变换观测，维护每个物体的位置／速度／加速度和 6×6 协方差；`predict`（59 行）与 `forecasts`（95 行）用当前加速度及白噪声 jerk 协方差预测。轨迹滤波条件于共同估计参考系，不将共同航向偏差每拍重复作为独立检测白噪声。遮挡时状态继续传播，运动记忆与地标映射分开。

`LocalNavigator`（dynamic_navigation.py 83 行）接收只含目标、边界和静态墙的地图视图，以及估计位姿和障碍跟踪器。`route_field`（116 行）生成 0.2 m 网格绕障距离，`plan`（145 行）每 0.1 s 比较 25 个目标／速度候选，预测 1.2 s；`command`（208 行）每 0.02 s 输出动作。候选覆盖直行、左右绕行、减速、三个方向的后退和等待。预测实体净空做可行性过滤，扩展协方差作为代价；无可行候选时选预测最小净空最大的动作并计数。独立验证表明，此处仍可能无法脱离碰撞，下一步需要处理更早的可行性保持。各估计方法共用该实现，参数和失败见[方向二](../channel_competition/README.md#动态局部导航与目标转向读出)。

公共视频 `simulation_video.render`（29 行）支持同步重放 `video_qpos` 与 `video_mocap`；橙色为当时预测轨迹，蓝／红地标射线表示可见／遮挡，叠字区分等待、绕行、后退、靠泊及记录阶段。视频直接来自保存的物理状态。

## 当前平台分工

- 方向一：`common.sp.control.Go2Plant`，纯腿式 S/P、IK 与支撑控制，行为保持不变。
- 方向二及其状态组件：`common.go2w.base.Go2WBase`，恢复 12 路腿位置＋4 路轮速的轮足执行链、轮速反馈及原响应标定。
- `common/go2`：保留纯腿式预训练底座和迁移证据，供明确的腿式检查使用；不作为方向二的默认底座。

运行 `python -m common.go2w.smoke` 可检查方向二轮足接口并加载方向一 S/P 组件。108 项行为测试通过；新增一个已见映射案例的物理复现，18.5 s 安全到达，时间和终点误差与此前轮足记录一致。结果与新视频见[方向二](../channel_competition/README.md#当前底座轮足恢复)。此前禁止启用 Go2-W 的全局平台约定已由用户的新方向分工替代。

## 保留的纯腿式 Go2

`common.go2.base.Go2Base` 是保留的纯腿式预训练底座。方向一的 `common.sp.Go2Plant` 继续提供 S/P／IK 控制；两者复用既有 Go2 网格资源，但不混用动作语义。方向二单独使用下方的 Go2-W 接口。两种身体的代码、资源及历史录像均保留。

| 文件 | 实现入口 | 职责 |
| --- | --- | --- |
| [base.py](go2/base.py) | `scene_xml`（21 行）、`Go2Base`（47 行） | 纯腿式模型、45 维策略观测、12 路位置目标、PD、足端接触评价及环境侧腿电机增益 |
| [navigation.py](go2/navigation.py) | `wrap`（19 行）、`SensorConfig`（24 行）、`Localization`（33 行）、`sensor_reading`（74 行）、`reference`（81 行）、`PathTracker`（125 行）、`TerminalPathTracker`（148 行）、`LocalParameters`（320 行）、`LocalModule`（330 行） | 共享定位、路径／终点跟踪、PI 和机身命令边界；算法延续原实现 |
| [obstacle_navigation.py](go2/obstacle_navigation.py) | `Detour`（12 行）、`require_legged_calibration`（36 行）、`capability_at`（43 行）、`CapabilityNavigator`（54 行） | 绕障地图、腿式标定检查、能力查表和速度／制动约束 |
| [sensory_interface.py](go2/sensory_interface.py) | `ProprioConfig`（15 行）、`Proprioception`（23 行）、`features`（62 行）、`causal_history`（76 行）、`HeadingCues`（88 行） | 12 关节延迟编码器、IMU、过去关节目标和腿式特征；不提供轮速字段 |
| [target_adapter.py](go2/target_adapter.py) | `AdapterLimits`（7 行）、`BoundedTargetAdapter`（13 行） | 仅 12 路腿位置增量，沿用 ±0.04 rad、0.20 rad/s 限制 |
| [landmark_sensing.py](go2/landmark_sensing.py) | `LandmarkBearings`（13 行）、`BearingHistory`（40 行） | 带身份和时间戳的相对地标观测及因果运输 |
| [completion.py](go2/completion.py) | `CompletionParameters`（8 行）、`ObservedCompletion`（19 行） | 只用观测的停车声明 |
| [coordination_task.py](go2/coordination_task.py) | `route`（8 行）、`task_geometry`（56 行）、`rectangle`（76 行）、`polygon_clearance`（81 行）、`Workspace`（100 行）、`WorldEvents`（112 行）、`screening_route`（136 行） | 连续任务、保守包络、环境事件和原筛选路线 |
| [simulation_video.py](go2/simulation_video.py) | `line`（21 行）、`render`（29 行）、`main`（106 行） | 只重放腿式完整 qpos；拒绝误用轮足录像；支持底座动作检查和导航叠字 |
| [smoke.py](go2/smoke.py) | `run`（13 行）、`main`（62 行） | 站立、前进、转向、后退及零命令减速的短物理检查 |

执行链为 `[vx, vy, yaw_rate]` → Go2 专用预训练策略 → **12 路腿关节位置目标** → 腿式有界适配 → PD → MuJoCo。策略 50 Hz、PD 200 Hz、物理 1000 Hz；不创建轮关节或轮电机。关节顺序 FR、FL、RR、RL，每腿 hip／thigh／calf。策略历史保留原始动作，软件已知的实际关节位置／速度目标随延迟感觉包返回。策略内部仍采用明确的仿真 IMU／关节状态假设，不代表真实硬件验收。

`Go2Base.set_drive_efficiency`（91 行）只由环境调用，按固定名义值缩放全部 12 路腿电机力；恢复为 1 时不累乘，不把增益或事件标签传给控制器。它现在代表腿电机权限变化，旧轮增益下的任务难度和能力表不能迁移。`require_legged_calibration` 在物理入口检查 `platform="go2"`；没有标签的旧表、轮足响应库和旧扩展感觉回归模型拒绝用于腿式运行。扩展特征改为腿关节目标跟踪误差，不能将维度相同误认为模型兼容。

资源来自 [rl_sar Go2 配置与策略](https://github.com/fan-ziqi/rl_sar/tree/main/policy/go2/robot_lab) 和 [rl_sar_zoo Go2 模型](https://github.com/fan-ziqi/rl_sar_zoo/tree/main/go2_description/mjcf)，复用 `sp/assets/assets` 的既有 Menagerie 网格及 BSD 许可证；来源记录见 [sources.json](go2/sources.json)。新策略实测 **189,324 个参数、45 维输入、12 维输出**；未重新训练，外部预训练成本未知。Go2-W 使用自己的策略与标定，不与本腿式策略混用。

运行 `python -m common.go2.smoke` 可检查保留的纯腿式底座；前轮 `channel_competition.legged_experiment` 归档停用，避免方向二恢复轮足后误将输出标为腿式。前轮腿式标定、普通成功及映射超时结果仍见[历史诊断](../channel_competition/README.md#腿式底座迁移历史诊断)，不改写为轮足结论。

## Go2-W（方向二启用）

`Go2WBase`（base.py 50 行）及方向二底控通过 Git 恢复到原轮足实现。环境扰动恢复直接缩放四个轮电机的名义力增益，腿电机增益保持不变。方向二恢复读取原轮足响应标定和模型，腿式数据另行保留，不能混用。

| 文件 | 职责 |
| --- | --- |
| [base.py](go2w/base.py) | `Go2WBase`、`scene_xml`：策略、PD、物理场景 |
| [navigation.py](go2w/navigation.py) | `Localization`、路径/终点跟踪器、公共反馈 |
| [obstacle_navigation.py](go2w/obstacle_navigation.py) | `Detour`（12 行）：实体绕障地图、参考路线和包络净空；`capability_at`（36 行）：当前轮增益到实测响应的诊断查表；`CapabilityNavigator`（47 行）：曲率／制动约束速度规划，复用终点跟踪 |
| [sensory_interface.py](go2w/sensory_interface.py) | `Proprioception`、因果历史与特征；`HeadingCues`（91 行）提供两路有时间戳的模拟地标航向 |
| [landmark_sensing.py](go2w/landmark_sensing.py) | `LandmarkBearings`（13 行）：身份／相对方位观测；`BearingHistory`（40 行）：因果陀螺时间运输，不提供已经解算的航向 |
| [completion.py](go2w/completion.py) | `CompletionParameters`（8 行）、`ObservedCompletion.update`（26 行）：位置／航向余量、完整平面速度及连续停车判断 |
| [simulation_video.py](go2w/simulation_video.py) | `render`（29 行）：离线重放完整 qpos，双视角 H.264 视频与评价叠字；不重新执行策略 |
| [target_adapter.py](go2w/target_adapter.py) | `BoundedTargetAdapter`：腿/轮目标增量与变化率限制 |
| [geometry.py](go2w/geometry.py) | 轮顺序及机身/轮通道工程投影 |
| [coordination_task.py](go2w/coordination_task.py) | `route`、`Workspace`、`WorldEvents`：连续参考、实体边界与评价专用扰动；旧网格已移除 |
| [smoke.py](go2w/smoke.py) | 资源加载与短时物理检查 |

链路为机身命令 → 策略 → 12 腿位置/4 轮速目标 → 有界适配 → PD → 物理。策略 50 Hz、PD 200 Hz、物理 1000 Hz；默认腿增量 ±0.04 rad、轮增量 ±3 rad/s。实际新动作权限需验证，策略历史保留原始动作。

`Go2WBase.step`（154 行）增加可选 `step_observer`，每个 1 ms 物理步后调用。融合导航实验用它记录障碍物真实接触，评价数据不返回控制器；未传入时原执行流程不变。障碍导航器按已知路线曲率与前进／左右转／制动／延迟响应限制速度，不是新的风险 MPC，也无概率安全保证。该导航器统一采用 0.8 秒观测停车保持，以配合本任务 0.6 秒真实稳定评价；没有修改其他实验的默认停车协议。

局部感觉来自有显式延迟/噪声的编码器、IMU 和过去目标。定位代表外部定位系统假设；世界真值和未来事件仅供评价与事件施加。

`HeadingCues.sample`（102 行）在采集时施加声明的偏移/噪声/可见性，再按 25 Hz、40 ms 延迟输出。无效观测的数值清零且带可见标记；不返回真实方差或故障标签。它是抽象观测模型，不包含图像、真实地标提取或硬件验证。方向二的新状态实验只替换提供给跟踪器的航向和角速度，位置定位仍可用；公共预训练策略内部的理想 IMU/关节状态接口保持显式。

后续普通联合／分离估计实验复用同一底座、感觉、导航及接触评价，没有改变这些公共接口。新增估计器联合处理已有位置历史、两路航向、陀螺和已执行命令，输出位姿／速度；明确不读取 `Localization` 包中的额外理想航向。身体评分只可通过同一个 `CapabilityNavigator` 改变速度／制动，未增加轮腿权限；实现和固定验证见[主方向二](../channel_competition/README.md)。

新的 `LandmarkBearings.sample` 在环境侧从声明的世界地标坐标和机身姿态生成相对方位；25 Hz、40 ms 延迟、0.015 rad 噪声，向算法只返回采集时间及可见身份／方位列表。当前为解析式全向检测，遮挡由声明的空间可见区域模拟，没有图像处理。新鲜空帧表示本次没有地标，未收到帧则暂时保持上一次观测；超过 0.12 s 过期。`BearingHistory` 用过去测得的陀螺对负方位相位做运输，缓存 20 拍，不添加未知世界方位。调用方的身份不能携带故障或环境状态标签。

映射实验仅取公共定位的 XY 和由 XY 历史差分的世界速度，丢弃定位包自带的航向／身体速度；航向必须来自映射估计器。共同初始方向为零，之后没有真值校正。有限距离地标会产生真实几何视差，首版网络没有自动补偿该效应。所有方法沿用原导航器、PI、策略及动作边界；新接口没有修改旧 `HeadingCues` 的历史实验行为。

最新映射修订把同一观测 XY／速度传入 `RegisteredHeading.update`（`transient_persistent/registered_mapping.py` 205 行），缓存采集时刻的位置，联合估计参考方位与逆深度后预测视差；没有给算法新增地标距离或坐标。原方法的调用路径保持原样。补正上述初始化描述：零是算法的共同启动先验，站立准备后实际航向可能偏离约 0.04 rad，并非已收到精确绝对方向。没有将该逐回合真值输入算法或重新对齐物理状态；新联合方法的协方差覆盖不足已如实记录。观测接口本身未增加硬件能力声明。

后续可靠性版本通过 `mapping_experiment.navigate(job, options=None)`（166 行）的可选配置接入普通运动方向约束和 `ObservedCompletion`；旧调用不启用这些变化。新约束读取相同的已测 XY、陀螺和上一拍命令，适用于持续向前且缓慢转向的片段，不把运动方向无条件等同于机身航向。新停车声明要求位置余量 8 mm、航向误差加两倍局部标准差小于 0.1 rad、平面速度小于 0.025 m/s、角速度小于 0.05 rad/s，保持 1 s。额外的 0.12 s 有符号速度滤波避免差分噪声反复重置停车计时。真实评价仍为原 0.6 s 及原位姿／速度阈值；局部协方差不是安全概率保证。结果和未适用条件见主方向二。

`LandmarkBearings.sample`（19 行）增加可选 `offsets`，由环境在采集时施加身份特异的检测方位偏移，再进入原延迟队列；输出字段不含偏移、事件、原因或真值，默认行为不变。`mapping_experiment.cue_offsets`（155 行）仅供环境与评价。`recall_diagnostics=True` 时记录评价偏移，以及本拍实际使用的不可变记忆编号；未读取为 −1，不用残留的“上次活动编号”冒充当前调用。后处理按包的采集时刻对齐变化，不能按送达时的环境状态贴标签。

配置 `record_video=True` 时每两拍记录一次完整 qpos；`python -m common.go2w.simulation_video <episode.npz> --output <clip.mp4>` 以 25 fps 渲染总览和跟随视角，末尾增加 1 s 明示静止画面。旁车 JSON 记录输入轨迹、渲染时间和未重跑物理。新记录可显示线索偏移与本拍实际读取的记忆；超时但真实已经停稳时明确标注“已到达、完成未确认”，不暗示未抵达。解析地标没有变成相机观测，路线与误差文字只是离线显示。依赖已列入 requirements；视频输出拒绝覆盖已有文件。

[sources.json](go2w/sources.json) 与 `vendor` 保存已有 [rl_sar](https://github.com/fan-ziqi/rl_sar) / [rl_sar_zoo](https://github.com/fan-ziqi/rl_sar_zoo) 资源来源、许可证和适配参考。实际 TorchScript 策略为 57→512→256→128→16，共 195,984 个参数；外部训练回合、样本与算力成本未知，本研究冻结复用，不能把未知记为零。各阶段新增成本、模型容量和复现审计见[主方向二](../channel_competition/README.md)。

## S/P 组件

[policy.py](sp/policy.py) 定义 `InterfacePolicy`；[control.py](sp/control.py) 定义 `Go2Plant`、IK、公共支撑和 `ReferencePolicy`。主要权限是足端前后步幅/偏置；步频、抬脚和相位由公共步态提供，PD 使用正确的 `dqref-dq`。

[Go2Plant.low_level](sp/control.py#L153) 接受可选 `feedback`：先生成当前名义关节位置/速度参考，再由反馈模块给出有界 S/P 活动修正，最后重新求 IK 与正确参考 PD。名义/实际关节与足端目标分别记录在 `reference_trace`。逐腿任务提供已知动作意图与计划相位，共同姿态控制的仿真信息假设保持显式。

[sensory.py](sp/sensory.py#L11) 的 `SensingParameters`、`forward_kinematics`（21 行）、`foot_kinematics`（30 行）、`SharedSensing`（38 行）提供共享 IMU 与接触/速度估计。IMU 100 Hz、20 ms 延迟，采用比力与角速度；编码器接口仍由任务传入。接触来自足端相对高度，速度融合运动学与加速度，并使用模型足端半径补偿滚动；接口不接受接触真值、外力或机身速度。局部平地假设、噪声、估计误差与输入消融见方向一 README。`make_model`（31 行）添加被动 IMU 传感器，不新增控制权限。

它是方向一启用的纯腿式 Go2 S/P 仿真组件，与方向二的 Go2-W 导航策略分别维护。旧训练检查点已移除，随机初始化不能冒称已训练策略。公共 PD 使用当前理想仿真关节状态；观察和支撑包含仿真接触、姿态及动力学信息。附加模块的延迟编码器测试不代表整个执行链均采用该传感接口。模型来源和许可证见 [provenance.json](sp/assets/provenance.json) 与 `assets/LICENSE`。

安装与测试见[项目入口](../README.md)。新日志进入所属方向 `results/`，不在共享目录堆积批次或源码快照。
