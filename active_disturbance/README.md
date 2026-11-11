# 方向一：主动动作与外扰混杂

研究逐腿感觉反馈能否同时改善主动动作与扰动恢复。已完成 S/P 调速、逐腿职责、共享感觉与联合标定三轮闭环实验。**最新结果：普通逐腿调度与动态门均能改善局部跟踪，但动态门没有建立在相同稳定性约束下的额外优势；本轮未进入生物结构消融。**

## 当前结果：共享感觉与帕累托比较

用户要求依次完成：解释局部改善为何伤害整机 → 共享 IMU/接触估计 → 联合优化 → 有效收益后才验证生物结构。前三步已完成；第四步的继续条件尚未满足。数据与复现配置集中在 [sp_coordination_results.json](sp_coordination_results.json)，图见[机制诊断](sp_coordination_mechanism.png)和[帕累托前沿](sp_coordination_pareto.png)。

### 1. 保持控制结构的诊断

复跑上一轮两组 B 任务，仅增加逐腿接触力、请求/实际修正和关节力矩记录；4 条代表性机身轨迹与旧日志逐点一致。比较每条腿的位移、接触、修正、机身速度与俯仰：

- 未发现 S/P 输出方向反转。配对接触状态差异最多占事件窗口的 1.67%，主要是一个 10 ms 采样点，未见大范围接触时序重排。
- 固定反馈约 24%–26% 的 S/P 通道增量触及限幅，只有约 39%–42% 的请求目标位移进入 IK；动态门分别约 11%–15% 和 70%–73%。这衡量的是目标修正，真实足端位移另外记录。
- 在同一活动范围和增量约束下，理论可达目标比例分别约 40%–43% 和 74%–77%。因此多数损失来自请求超过当前权限；先做无约束投影再逐通道裁剪还损失约 1–4 个百分点，但没有反向输出。
- 扰动后各腿的水平支撑力都发生变化，包括未直接受扰的腿。局部纠偏改变了支撑受力，并伴随机身速度与俯仰偏差。

这些被动记录支持“局部纠偏、限幅与全身受力协调耦合”，没有将其夸大为唯一因果机制。后续联合选参倾向于取消附加位置补偿，也支持上一轮局部目标选参偏强的解释；公共 PD 的位置反馈始终保留。

### 2. 共享感觉及信息作用

新增接口只接受编码器与 IMU 数值，不读取仿真接触、外力、摩擦、身体速度或事件标签。IMU 为 MuJoCo 加速度计比力/陀螺仪，100 Hz 采样、20 ms 延迟，加速度噪声标准差 0.08 m/s²、角速度 0.008 rad/s；编码器沿用 10 ms 延迟、0.001 rad 和 0.01 rad/s 噪声及因果外推。数值是共享工程设定。

接触置信度来自编码器正运动学、估计姿态和足端相对高度，假设局部平地；身体速度融合腿运动学与经估计重力补偿的加速度。球形足端半径 0.022 m 来自模型，加入滚动修正后开发运行的前向速度偏差从约 −0.027 降至 −0.015 m/s。新条件中接触精确率 99.89%、召回率 98.45%，误判率 1.33%；速度偏差约 −0.0139 m/s，前向 RMSE 0.0194 m/s。真值只用于这些评价。

所有方法使用相同的附加全身读出：
`shift = (1 − support_blend × contact_est) × local_shift + body_gain × contact_est × (estimated_vx − command_vx)`。
它经原有 S/P 投影和 ±0.15 增量限幅执行。输入对照分别为支路不启用、仅编码器运动学、IMU＋计划接触、IMU＋估计接触；固定局部参数与全身增益比较。因此测量的是共同反馈支路及其输入的作用，不把“拿到新信息”直接当作收益。

例如开发条件下，固定反馈的机身扰动积分从 0.009297 降至 0.008431 m，而普通调度从 0.006204 升至 0.007251 m：新增信息没有对所有控制器自动产生收益。完整输入对照在同一结果 JSON。

### 3. 联合标定与新条件验证

基础 S/P 比较 3 个全身增益；固定反馈、预测补偿、普通逐腿调度、动态门各比较 18 组参数，共 75 个候选。共同搜索局部读出增益、全身增益及支撑期局部修正比例，允许额外位置或运动增益为零。预测模型复用上轮 123 系数的指令响应 FIR，本轮未重新辨识。

保留三个物理指标的非支配解，不使用加权总分：

| 指标 | 定义 |
| --- | --- |
| 主动腿跟踪 RMSE | C10、C11 中动作腿前后误差均值，评价动作开始至结束后一个步态周期 |
| 机身扰动积分 | C01−C00、C11−C10 的水平机身速度差范数时间积分，单位 m，不是行走距离 |
| 最大倾角 | 所有对应回合中 roll/pitch 范数的最大值 |

主动响应配对误差、速度跟踪、接触时序与修正代价另外报告。当前主动腿指标与上一轮“所有条件、任务腿平均误差”不同，不能直接混用其数值。

开发后固定 12 个帕累托代表点：最小跟踪误差、最小机身扰动积分、基础控制稳定性约束内的最佳跟踪，去除重复点。换用 RR/RL、FL/FR 两组任务，改变速度、动作幅度、扰动相位/方向/附着，使用新种子 31、32、33，共 288 回合；未根据这些结果重新调参。

以下列出代表点，完整前沿保存在 JSON 和图中。共同倾角上限取同组基础 S/P 的最大值 **0.071160 rad**；图同时保留无此约束的投影，避免隐藏倾角取舍。

| 方法与代表点 | 主动腿 RMSE（mm） | 机身扰动积分（m） | 最大倾角（rad） |
| --- | ---: | ---: | ---: |
| 基础 S/P，附加全身增益 0 | 12.247 | 0.006341 | 0.071160 |
| 基础 S/P＋共享全身反馈 | 12.285 | 0.005370 | 0.070543 |
| 固定反馈 c12 | 9.600 | 0.007865 | 0.066257 |
| 预测补偿 c00 | 11.052 | 0.008670 | 0.078157 |
| 普通逐腿调度 c14 | 9.440 | 0.006796 | 0.071125 |
| 动态逐腿门 c14 | 9.503 | 0.006865 | 0.070610 |

动态 c14 的主动腿误差在 6 个任务/种子组合中均高于普通调度 c14，差约 0.033–0.090 mm；机身扰动积分在其中 4 个组合更高。动态门有很小的最大倾角取舍，但在共同倾角上限内，普通调度具有更好的跟踪—恢复折中。开发集里相对基础控制的联合改善未完整迁移到新条件；共享全身反馈单独降低了机身扰动，却没有同步改善动作跟踪。

固定反馈 c06 与 c12 只差附加位置增益（0.6 与 0，运动增益同为 0.04、全身增益同为 0）。取消该位置项后，新条件主动腿误差从 9.888 降至 9.600 mm、机身扰动积分从 0.009204 降至 0.007865 m、最大倾角从 0.081751 降至 0.066257 rad。这是附加位置补偿标定问题的直接对照证据，未改变公共 PD。

**继续条件未满足：未建立动态门在相同稳定性约束下的有效跟踪优势，也未建立模型复杂度或标定成本优势。本轮不启动动态状态、逐腿门或感觉通道的结构消融。** 仍需解决的是联合控制收益的迁移，而不是据此扩大生物网络。

共 **749 回合、3969.70 模拟秒**，包含诊断、感觉接口初版、滚动修正探针、共享标定和验证；45 项测试通过，无跌倒。本轮没有神经训练或新的预测模型训练。零运动增益时不同方法等价的重复位置反馈试验也按实际运行计入成本，不声称本轮标定效率优势。此前预测器的 4 个干净回合、21.2 模拟秒作为既有成本单列，不重复计费。

## 实现入口与边界

| 文件与入口 | 职责 |
| --- | --- |
| [common/sp/control.py](../common/sp/control.py#L153) | `Go2Plant.low_level`：正确参考、S/P 修正、IK 与公共 PD/支撑；记录名义/实际足端与关节目标 |
| [common/sp/sensory.py](../common/sp/sensory.py#L11) | `SensingParameters`；`forward_kinematics`（21）、`foot_kinematics`（30）、`SharedSensing`（38）：带延迟噪声的 IMU 与编码器接触/速度估计 |
| [sp_feedback.py](sp_feedback.py#L22) | `EncoderStream`、`project_shift`（39）、`SelectiveFeedback`（46）：共用编码器、限幅投影及首轮反馈 |
| [sp_role_feedback.py](sp_role_feedback.py#L10) | `RoleParameters`、`CoordinationParameters`（20）、`CommandPredictor`（26）、`RoleFeedback`（67）：角色门、预测对照与共享全身读出 |
| [sp_roles.py](sp_roles.py#L20) | `RoleTask`；`event_schedule`（37）、`action_command`（50）、`apply_toe_force`（63）、`contact_forces`（71）：任务与评价侧世界事件 |
| [运行与指标](sp_roles.py#L106) | `run_episode`（106）、`episode_metrics`（85）、`paired_metrics`（206）、`summarize`（239）、`fit_predictor`（255）、`main`（272） |
| [sp_coordination.py](sp_coordination.py#L11) | `diagnose`、`plot_diagnosis`（58）、`nondominated`（83）、`tradeoffs`（90）、`plot_tradeoffs`（117）、`main`（147）：逐腿诊断与帕累托分析 |
| [sp_role_analyze.py](sp_role_analyze.py#L14) | 上一轮局部目标选参与时序图；本轮联合比较使用 `sp_coordination` |

S/P 主要修正足端前后位移，抬脚高度与步态相位由公共执行链提供；本轮没有新增关节力矩权限。A 为同腿主动调整＋足端力，B 为另一支撑腿的足端力＋短暂低附着，四条件均保留。C 连续复杂任务尚未实现。

公共 PD 仍使用理想的当前仿真关节状态，公共参考与姿态支撑使用已声明的仿真身体状态/动力学信息；新增延迟感觉用于附加反馈，未声称整个执行链均已部署。当前是独立 Go2 S/P 仿真，尚未整合至 Go2-W。

[evidence](evidence) 保存 MaleCNS 的 chief 输入/感觉输出结构线索。[Dallmann 等](https://doi.org/10.1038/s41586-025-09554-2)提供行为与腿相关的感觉调节依据，但这里的相位规则、四状态门、参数与机器人读出是工程实现。门控 `dqref-dq` 不等于精确分离主动运动和外扰；“位置增益为零”仅指附加分支，公共位置反馈仍在。

## 历次结果

- [首轮调速结果](sp_results.json)：152 回合。基础 S/P 平均主动增速 0.06503 m/s，参考 0.06667 m/s；动态门没有建立机身任务收益。实现为 [sp_experiment.py](sp_experiment.py#L40) 与 [sp_analyze.py](sp_analyze.py#L94)。
- [逐腿 A/B 结果](sp_role_results.json)：504 回合。局部误差下降而机身扰动积分增大，形成当前研究问题；保留预测器与可重用参数。[时序图](sp_role_results.png)。
- 当前联合研究用 [sp_coordination_results.json](sp_coordination_results.json) 与两张诊断/前沿图；原始回合均在 `results/`，不再生成平行交接文档。

## 运行

Windows 现有环境使用 `.venv-go2/Scripts/python.exe`。输出目录须未占用；重跑已查看的条件属于复现。

```bash
python -m active_disturbance.sp_roles --out active_disturbance/results/my_coord --config active_disturbance/sp_coordination_results.json --scenarios B --seeds 31 32 33
python -m active_disturbance.sp_coordination active_disturbance/results/my_coord --out active_disturbance/results/my_coord/analysis --pareto
python -m active_disturbance.sp_coordination active_disturbance/results/coord_diagnosis_01 active_disturbance/results/coord_diagnosis_02 --out active_disturbance/results/my_diagnosis
python -m unittest discover -s tests -q
```

复现配置通过相邻的 `sp_role_results.json` 读取已有预测模型，避免重复保存系数。默认复现第一组新任务；将 `task` 替换为 `validation_tasks[1]` 可复现第二组。绘图依赖 `python -m pip install -e ".[analysis]"`。
