# 共享实现

三个方向共用身体、感觉、执行和任务组件，参数只在所属代码定义一次。研究职责、结果和计划集中在各方向 README。

[allocation.py](allocation.py) 的 `box_quadratic`（5 行）是共用有界二次分配器，服务于 S/P 足端修正及 Go2-W 轮目标仲裁；旧 `active_disturbance.sp_allocation` 导入路径保持兼容。[experiment.py](experiment.py) 的 `save_json`（6 行）和 `nondominated`（10 行）共用结果序列化与多物理指标帕累托选择，旧方向一入口仍转导出相同函数。求解器及帕累托算法保持原行为，分别由分配最优性/可达性及取舍测试覆盖。

## 动态导航共享组件

2026-11-13 评审修复统一在[方向二记录](../channel_competition/README.md#评审后行为链条修复)。这些是普通和生物启发方法共享的控制、规划与观测接口修复；PFL 与映射后端未改动，真实到达及观测完成标准保留。

[completion.py](go2w/completion.py#L8) 的 `CompletionParameters` 统一位置门槛：真实位置限值 5 cm，`position_acceptance_m`（19 行）给出观测接受范围 4.2 cm，`position_control_m`（23 行）将控制目标收进 3.4 cm。`ObservedCompletion.update`（35 行）保持原航向置信界、速度及连续 1 s 判定，另记录阻塞位：1 导航阶段、2 位置、4 朝向、8 航向置信度、16 平移速度、32 转速、64 连续保持时间；`confirmation_only` 区分仅剩确认与仍需动作。置信界不是经过校准的安全概率；本轮固定验证有两次观测声明未通过真实朝向要求，详见方向二结果。

[navigation.py](go2w/navigation.py#L148) 的 `TerminalPathTracker` 与声明器共用上述参数。`_plan_reverse`（183 行）按横向残差和转速／速度计算必要接近长度；`_plan_forward`（211 行）的末端切向与目标朝向一致，短曲线切向随距离缩放；`_choose_approach`（234 行）选择保持、直接前进或倒车。`command`（248 行）允许已对齐、低速前进的姿态直接接入曲线；保持横向进入门槛为 2.55 cm，达到 3.4 cm 横向残差后必须继续修正。倒车接近点按前后进度和朝向交接，剩余横向误差交给前进曲线，不把中间路点误当作精确停车目标。曲率限制名义速度，转速仍限于 0.45 rad/s。公共 PI `LocalModule`（352 行）保留原公式，实验同时记录两层积分，没有盲目清零。

[dynamic_navigation.py](go2w/dynamic_navigation.py#L84) 的 `LocalNavigator` 继续提供原短时域规划。共享 `margins`（101 行）使用原任务矩形足迹及航向余量：对静态矩形用分离轴距离下界，对跟踪物体用圆到定向矩形距离，保留 0.12 m 规划余量。`terminal_ready`（126 行）同时检查位置、朝向和速度；正常前进交接与停稳后的姿态恢复分开。`terminal_command`（140 行）以独立控制器副本预览当前停靠状态机和一次控制承诺后的制动轨迹；净空不通过就回到局部规划，接管不再永久锁定。`route_field`（188 行）在连续目标取整到禁行格时连接最近自由邻格，修复 8.5 m 场景整图不可达；原目标格可用时行为不变。`plan`（225 行）、`command`（288 行）和 `budget`（301 行）承担候选比较、动作输出与开销记录。

[dynamic_continuation.py](go2w/dynamic_continuation.py#L22) 的 `ContinuationNavigator` 保存五点世界坐标路线和绝对出发时刻。`pursuit`（105 行）沿弧长前视，接近目标时缩短前视；`desired`（121 行）用于预测与实际执行，末段按距离减速。`candidates`（143 行）保留绕行、等待位置、后退和已有路线，加入前方接回候选及目标后方对齐点；已脱离障碍的判断考虑机器人尾部与物体半径。等待／延迟路线不获得保持优先权，风险解除后可立即重新比较出发。

`crossing_axes`（43 行）从过去位置估计运动方向；`stopping_place`（61 行）检查有限时间内可达的运动段及足迹投影，不再使用无限条带。`forecasts`（78 行）保留历史拟合与衰减加速度。`plan`（258 行）每 0.1 s 比较候选：近期 1.2 s 及备用动作检查净空，4.8 s 行驶＋1.2 s 制动的远期预测用于路线、风险和效率代价；加入累计等待与到目标的时间代价。`continuations`（195 行）在一次动作承诺后比较制动和两种短距离滚动退出，并检查停下时的速度与位置；`remaining_reserve`（220 行）用新观测复核并执行已有备用动作，不能每次把制动重新推迟。`emergency`（236 行）在全部路线不可行时比较立即制动及直行退出，未通过扩展净空的动作明确记为未认证恢复，不冒称安全保证。`command`（380 行）执行动作，`budget`（397 行）记录容量和预测开销。

[dynamic_sensing.py](go2w/dynamic_sensing.py#L48) 的 `ObstacleTracks.update`（67 行）保持采集时刻的坐标变换与位置／速度／加速度滤波。`forecasts`（96 行）只使用最后检测后 1.2 s 内的运动预测，重新检测过期目标时重建运动状态。有效期与近期规划时域匹配，避免丢失目标后把恒加速度及协方差无限外推到全场；这不提供长期遮挡区域的安全保证。检测仍为原 10 Hz、80 ms 延迟、5 m 范围接口，不读取事件计划或物体未来位置。

`DynamicCourse`（dynamic_navigation.py 12 行）、`MovingWorld`（49 行）保留实体运动、遮挡及评价真值。`dynamic_experiment.navigate`（../channel_competition/dynamic_experiment.py 54 行）保存实际生效路径、备用路径、最终位置／朝向误差、停靠子状态、完成阻塞和积分；进入目标区域、真实精确停稳和宣布完成分别报告。`simulation_video.render`（go2w/simulation_video.py 29 行）只重放 qpos／mocap，显示目标误差圆、最终朝向、机体参考点及当前路径；历史录像没有终端路径时隐藏缓存线并明确说明。地标红蓝射线始终表示遮挡／可见，航向估计误差与目标朝向误差分开标注。

针对性验收：`python -m unittest tests.test_dynamic_repair tests.test_navigation tests.test_navigation_reliability tests.test_fusion -v`，最终 30 项通过。完整退出／投影不确定性两种后续变体在物理回归中退化，已撤回；当前保留短备用动作及其失败边界。物理回归、固定验证与录像统一由 `python -m channel_competition.repair_experiment` 管理；整体动态安全验收未通过，具体结果与边界见方向二 README。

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
| [completion.py](go2w/completion.py) | `CompletionParameters`（8 行）、`ObservedCompletion.update`（35 行）：位置／航向余量、完整平面速度及连续停车判断 |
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
