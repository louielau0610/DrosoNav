# 共享实现

三个方向共用身体、感觉、执行和任务组件，参数只在所属代码定义一次。研究职责、结果和计划集中在各方向 README。

[allocation.py](allocation.py) 的 `box_quadratic`（5 行）是共用有界二次分配器，服务于 S/P 足端修正及 Go2-W 轮目标仲裁；旧 `active_disturbance.sp_allocation` 导入路径保持兼容。[experiment.py](experiment.py) 的 `save_json`（6 行）和 `nondominated`（10 行）共用结果序列化与多物理指标帕累托选择，旧方向一入口仍转导出相同函数。求解器及帕累托算法保持原行为，分别由分配最优性/可达性及取舍测试覆盖。

## Go2-W

| 文件 | 职责 |
| --- | --- |
| [base.py](go2w/base.py) | `Go2WBase`、`scene_xml`：策略、PD、物理场景 |
| [navigation.py](go2w/navigation.py) | `Localization`、路径/终点跟踪器、公共反馈 |
| [obstacle_navigation.py](go2w/obstacle_navigation.py) | `Detour`（12 行）：实体绕障地图、参考路线和包络净空；`capability_at`（36 行）：当前轮增益到实测响应的诊断查表；`CapabilityNavigator`（47 行）：曲率／制动约束速度规划，复用终点跟踪 |
| [sensory_interface.py](go2w/sensory_interface.py) | `Proprioception`、因果历史与特征；`HeadingCues`（91 行）提供两路有时间戳的模拟地标航向 |
| [landmark_sensing.py](go2w/landmark_sensing.py) | `LandmarkBearings`（13 行）：身份／相对方位观测；`BearingHistory`（40 行）：因果陀螺时间运输，不提供已经解算的航向 |
| [target_adapter.py](go2w/target_adapter.py) | `BoundedTargetAdapter`：腿/轮目标增量与变化率限制 |
| [geometry.py](go2w/geometry.py) | 轮顺序及机身/轮通道工程投影 |
| [coordination_task.py](go2w/coordination_task.py) | `route`、`Workspace`、`WorldEvents`：连续参考、实体边界与评价专用扰动；旧网格已移除 |
| [smoke.py](go2w/smoke.py) | 资源加载与短时物理检查 |

链路为机身命令 → 策略 → 12 腿位置/4 轮速目标 → 有界适配 → PD → 物理。策略 50 Hz、PD 200 Hz、物理 1000 Hz；默认腿增量 ±0.04 rad、轮增量 ±3 rad/s。实际新动作权限需验证，策略历史保留原始动作。

`Go2WBase.step`（151 行）增加可选 `step_observer`，每个 1 ms 物理步后调用。融合导航实验用它记录障碍物真实接触，评价数据不返回控制器；未传入时原执行流程不变。障碍导航器按已知路线曲率与前进／左右转／制动／延迟响应限制速度，不是新的风险 MPC，也无概率安全保证。该导航器统一采用 0.8 秒观测停车保持，以配合本任务 0.6 秒真实稳定评价；没有修改其他实验的默认停车协议。

局部感觉来自有显式延迟/噪声的编码器、IMU 和过去目标。定位代表外部定位系统假设；世界真值和未来事件仅供评价与事件施加。

`HeadingCues.sample`（102 行）在采集时施加声明的偏移/噪声/可见性，再按 25 Hz、40 ms 延迟输出。无效观测的数值清零且带可见标记；不返回真实方差或故障标签。它是抽象观测模型，不包含图像、真实地标提取或硬件验证。方向二的新状态实验只替换提供给跟踪器的航向和角速度，位置定位仍可用；公共预训练策略内部的理想 IMU/关节状态接口保持显式。

后续普通联合／分离估计实验复用同一底座、感觉、导航及接触评价，没有改变这些公共接口。新增估计器联合处理已有位置历史、两路航向、陀螺和已执行命令，输出位姿／速度；明确不读取 `Localization` 包中的额外理想航向。身体评分只可通过同一个 `CapabilityNavigator` 改变速度／制动，未增加轮腿权限；实现和固定验证见[主方向二](../channel_competition/README.md)。

新的 `LandmarkBearings.sample` 在环境侧从声明的世界地标坐标和机身姿态生成相对方位；25 Hz、40 ms 延迟、0.015 rad 噪声，向算法只返回采集时间及可见身份／方位列表。当前为解析式全向检测，遮挡由声明的空间可见区域模拟，没有图像处理。新鲜空帧表示本次没有地标，未收到帧则暂时保持上一次观测；超过 0.12 s 过期。`BearingHistory` 用过去测得的陀螺对负方位相位做运输，缓存 20 拍，不添加未知世界方位。调用方的身份不能携带故障或环境状态标签。

映射实验仅取公共定位的 XY 和由 XY 历史差分的世界速度，丢弃定位包自带的航向／身体速度；航向必须来自映射估计器。共同初始方向为零，之后没有真值校正。有限距离地标会产生真实几何视差，首版网络没有自动补偿该效应。所有方法沿用原导航器、PI、策略及动作边界；新接口没有修改旧 `HeadingCues` 的历史实验行为。

最新映射修订把同一观测 XY／速度传入 `RegisteredHeading.update`（`transient_persistent/registered_mapping.py` 187 行），缓存采集时刻的位置，联合估计参考方位与逆深度后预测视差；没有给算法新增地标距离或坐标。原方法的调用路径保持原样。补正上述初始化描述：零是算法的共同启动先验，站立准备后实际航向可能偏离约 0.04 rad，并非已收到精确绝对方向。没有将该逐回合真值输入算法或重新对齐物理状态；新联合方法的协方差覆盖不足已如实记录。观测接口本身未增加硬件能力声明。

[sources.json](go2w/sources.json) 与 `vendor` 保存已有 [rl_sar](https://github.com/fan-ziqi/rl_sar) / [rl_sar_zoo](https://github.com/fan-ziqi/rl_sar_zoo) 资源来源、许可证和适配参考。实际 TorchScript 策略为 57→512→256→128→16，共 195,984 个参数；外部训练回合、样本与算力成本未知，本研究冻结复用，不能把未知记为零。各阶段新增成本、模型容量和复现审计见[主方向二](../channel_competition/README.md)。

## S/P 组件

[policy.py](sp/policy.py) 定义 `InterfacePolicy`；[control.py](sp/control.py) 定义 `Go2Plant`、IK、公共支撑和 `ReferencePolicy`。主要权限是足端前后步幅/偏置；步频、抬脚和相位由公共步态提供，PD 使用正确的 `dqref-dq`。

[Go2Plant.low_level](sp/control.py#L153) 接受可选 `feedback`：先生成当前名义关节位置/速度参考，再由反馈模块给出有界 S/P 活动修正，最后重新求 IK 与正确参考 PD。名义/实际关节与足端目标分别记录在 `reference_trace`。逐腿任务提供已知动作意图与计划相位，共同姿态控制的仿真信息假设保持显式。

[sensory.py](sp/sensory.py#L11) 的 `SensingParameters`、`forward_kinematics`（21 行）、`foot_kinematics`（30 行）、`SharedSensing`（38 行）提供共享 IMU 与接触/速度估计。IMU 100 Hz、20 ms 延迟，采用比力与角速度；编码器接口仍由任务传入。接触来自足端相对高度，速度融合运动学与加速度，并使用模型足端半径补偿滚动；接口不接受接触真值、外力或机身速度。局部平地假设、噪声、估计误差与输入消融见方向一 README。`make_model`（31 行）添加被动 IMU 传感器，不新增控制权限。

它仍是独立 Go2 仿真组件，尚未整合进 Go2-W。旧训练检查点已移除，随机初始化不能冒称已训练策略。公共 PD 使用当前理想仿真关节状态；观察和支撑包含仿真接触、姿态及动力学信息。附加模块的延迟编码器测试不代表整个执行链均采用该传感接口。模型来源和许可证见 [provenance.json](sp/assets/provenance.json) 与 `assets/LICENSE`。

安装与测试见[项目入口](../README.md)。新日志进入所属方向 `results/`，不在共享目录堆积批次或源码快照。
